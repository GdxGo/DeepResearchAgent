"""Adapt a remote knowledge service without opening its DB or reading its files."""

import asyncio

from deep_research_agent.knowledge.schemas import (
    PAGE_SIZE,
    DocumentKey,
    EvidenceRequest,
    EvidenceResponse,
    SearchRequest,
    SearchResponse,
)
from deep_research_agent.snapshots import Page, SnapshotStore, digest

from .client import KnowledgeClient, ToolFailure


def check_scope(result, expected):
    if any(getattr(result, k) != v for k, v in expected.items()):
        raise ToolFailure("Mismatched evidence identity")


class MCPKnowledgeBackend:
    name = "mcp_stdio"

    def __init__(self, client: KnowledgeClient, store: SnapshotStore):
        self.client = client
        self.name = getattr(client, "backend", "mcp_stdio")
        self.store = store

    async def pin(self, collection: str) -> str:
        stats = await self.client.call("get_index_stats", collection=collection)
        check_scope(stats, dict(collection=collection))
        return stats.index_version

    async def get_evidence(self, request: EvidenceRequest) -> EvidenceResponse:
        args = request.model_dump()
        evidence = await self.client.call("get_evidence", **args)
        check_scope(evidence, args)
        if len(evidence.text) != request.end - request.start:
            raise ToolFailure("Truncated evidence")
        return evidence

    async def _snapshot(self, key: DocumentKey) -> Page:
        try:
            return await asyncio.to_thread(self.store.load, key.snapshot_id)
        except (OSError, ValueError):
            pass
        # Page.version covers block boundaries and truncation metadata as well as text.
        args = key.model_dump()
        parts = []
        offset = 0
        total = None
        while True:
            page = await self.client.call(
                "get_document", **args, format="snapshot_json", offset=offset, limit=PAGE_SIZE
            )
            check_scope(page, args)
            end = offset + len(page.text)
            if (
                page.offset != offset
                or end > page.total
                or not page.text
                or page.total > 16_000_000
                or (total is not None and total != page.total)
                or page.next_offset != (end if end < page.total else None)
            ):
                raise ToolFailure("Invalid snapshot pagination")
            parts.append(page.text)
            total = page.total
            offset = end
            if end == total:
                break
        snapshot = Page.model_validate_json("".join(parts))
        if snapshot.version != key.snapshot_id:
            raise ToolFailure("Snapshot hash mismatch")
        await asyncio.to_thread(self.store.save, snapshot)
        return snapshot

    async def search(self, request: SearchRequest) -> SearchResponse:
        async with asyncio.timeout(self.client.timeout):
            version = request.index_version or await self.pin(request.collection)
            args = request.model_dump()
            args["index_version"] = version
            result = await self.client.call("search_knowledge", **args)
            scope = dict(collection=request.collection, index_version=version)
            check_scope(result, scope)
            if (
                (result.strategy != request.retrieval and not result.details.get("fallback"))
                or len(result.hits) > request.top_k
                or result.details.get("index_version") != version
                or result.strategy not in (request.retrieval, "bm25")
            ):
                raise ToolFailure("Unexpected search result")
            sources = {(str(s.url), s.snapshot_id): s for s in result.sources}
            pages = {}
            for hit in result.hits:
                span = hit.span
                identity = (hit.url, span.snapshot_id)
                src = sources.get(identity)
                if src is None or src.fetch_status != "knowledge" or digest(hit.url) != span.doc_id:
                    raise ToolFailure("Incorrect search provenance")
                if identity not in pages:
                    key = DocumentKey(**scope, doc_id=span.doc_id, snapshot_id=span.snapshot_id)
                    pages[identity] = await self._snapshot(key)
                text = pages[identity].text
                if not (
                    0 <= span.start < span.end <= len(text)
                    and text[span.start : span.end] == span.text
                ):
                    raise ToolFailure("Incorrect evidence offsets")
                src.content = text[:512]
            if set(pages) != set(sources):
                raise ToolFailure("Unexpected sources")
            return result

    async def close(self):
        await self.client.close()
