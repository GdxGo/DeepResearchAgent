"""In-process adapter and the scoped read operations used by the MCP server."""

import asyncio

from sqlalchemy import select
from sqlalchemy.orm import Session

from deep_research_agent.config import Settings
from deep_research_agent.snapshots import SnapshotStore, digest

from .database import engine
from .embeddings import E5
from .hybrid import KnowledgeReader
from .repository import resolve_index, stats
from .schemas import (
    Collections,
    DocumentPage,
    DocumentRequest,
    Empty,
    EvidenceRequest,
    EvidenceResponse,
    IndexRequest,
    IndexStats,
    SearchRequest,
    SearchResponse,
    Versions,
    VersionsRequest,
)
from .tables import Document, Member, Release, Version


class DirectKnowledgeBackend:
    name = "direct"

    def __init__(
        self, reader: KnowledgeReader, store: SnapshotStore, allowed: frozenset[str] | None = None
    ):
        self.reader = reader
        self.store = store
        self.allowed = allowed

    @classmethod
    def from_settings(cls, settings: Settings, *, scoped=False):
        allowed = None
        if scoped:
            allowed = frozenset(c.strip() for c in settings.mcp_collections.split(",") if c.strip())
        reader = KnowledgeReader(
            engine(settings),
            E5(settings.kb_model_dir),
            timeout=settings.kb_timeout_seconds,
            workers=settings.kb_workers,
            cache_size=settings.kb_query_cache,
        )
        return cls(reader, SnapshotStore(settings.snapshot_directory), allowed)

    def check(self, collection):
        if self.allowed is not None and collection not in self.allowed:
            raise PermissionError("Collection unavailable")

    async def pin(self, collection: str) -> str:
        self.check(collection)
        return await self.reader.bounded(self.reader.pin, collection)

    async def search(self, request: SearchRequest) -> SearchResponse:
        self.check(request.collection)
        version = request.index_version or await self.pin(request.collection)
        result = await self.reader.bounded(
            self.reader.for_graph,
            request.collection,
            version,
            [request.query, *request.additional_queries],
            request.retrieval,
            self.store,
            request.top_k,
        )
        return SearchResponse(
            collection=request.collection,
            index_version=version,
            hits=result.hits,
            sources=result.sources,
            details=result.details,
            strategy=result.strategy,
        )

    def _read(self, request):
        with Session(self.reader.db) as session:
            if isinstance(request, Empty):
                stmt = select(Release.collection).where(Release.active.is_(True))
                if self.allowed is not None:
                    stmt = stmt.where(Release.collection.in_(self.allowed))
                return Collections(
                    collections=list(session.scalars(stmt.order_by(Release.collection)))
                )
            self.check(request.collection)
            if isinstance(request, VersionsRequest):
                stmt = (
                    select(Release)
                    .where(Release.collection == request.collection)
                    .order_by(Release.created_at.desc(), Release.index_version)
                    .offset(request.offset)
                    .limit(request.limit + 1)
                )
                rows = list(session.scalars(stmt))
                return Versions(
                    collection=request.collection,
                    versions=[
                        dict(
                            index_version=r.index_version,
                            active=r.active,
                            created_at=r.created_at.isoformat(),
                        )
                        for r in rows[: request.limit]
                    ],
                    next_offset=request.offset + request.limit
                    if len(rows) > request.limit
                    else None,
                )
            release = resolve_index(session, request.collection, request.index_version)
            if isinstance(request, IndexRequest):
                return IndexStats(**stats(session, release))
            # Authorize the exact membership tuple before opening a content-addressed file.
            stmt = (
                select(Member.title, Document.url, Version.content_hash)
                .select_from(Member)
                .join(Version, Member.version_id == Version.version_id)
                .join(Document, Document.doc_id == Member.doc_id)
                .where(
                    Member.index_version == release.index_version,
                    Member.doc_id == request.doc_id,
                    Version.snapshot_id == request.snapshot_id,
                )
            )
            row = session.execute(stmt).one_or_none()
            if row is None:
                raise LookupError("Document unavailable")
        title, url, content_hash = row
        page = self.store.load(request.snapshot_id)
        if digest(page.text) != content_hash:
            raise ValueError("Snapshot integrity failure")
        if isinstance(request, EvidenceRequest):
            if request.end > len(page.text):
                raise ValueError("Evidence outside document")
            return EvidenceResponse(
                **request.model_dump(), text=page.text[request.start : request.end]
            )
        value = page.text if request.format == "text" else page.model_dump_json()
        if request.offset > len(value):
            raise ValueError("Offset outside document")
        end = min(len(value), request.offset + request.limit)
        return DocumentPage(
            **request.model_dump(exclude={"limit", "format"}),
            title=title,
            url=url,
            total=len(value),
            text=value[request.offset : end],
            next_offset=end if end < len(value) else None,
        )

    async def list_collections(self, request: Empty) -> Collections:
        return await self.reader.bounded(self._read, request)

    async def list_versions(self, request: VersionsRequest) -> Versions:
        return await self.reader.bounded(self._read, request)

    async def get_index_stats(self, request: IndexRequest) -> IndexStats:
        return await self.reader.bounded(self._read, request)

    async def get_document(self, request: DocumentRequest) -> DocumentPage:
        return await self.reader.bounded(self._read, request)

    async def get_evidence(self, request: EvidenceRequest) -> EvidenceResponse:
        return await self.reader.bounded(self._read, request)

    async def close(self) -> None:
        await asyncio.to_thread(self.reader.db.dispose)
