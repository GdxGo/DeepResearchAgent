"""Budget evidence and capture exactly which ranges entered each model call."""

import asyncio
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from itertools import zip_longest
from time import perf_counter

from deep_research_agent.chunking import Document, chunk_document, count_tokens
from deep_research_agent.knowledge.reranker import PairModel
from deep_research_agent.models import EvidencePack, EvidenceSpan, RetrievalStrategy, SourceRecord
from deep_research_agent.retrieval import Ranking, rank, terms
from deep_research_agent.semantic import policies, prioritize, safe_range
from deep_research_agent.snapshots import Page, SnapshotStore, digest


@dataclass
class RankingCache:
    """Only the last ranking for a run. Never shared between runs or checkpointed."""

    key: tuple | None = None
    ranking: Ranking | None = None


_active_cache: ContextVar[RankingCache | None] = ContextVar("ranking_cache", default=None)


@contextmanager
def retrieval_scope():
    token = _active_cache.set(RankingCache())
    try:
        yield
    finally:
        _active_cache.reset(token)


@dataclass
class EvidenceRequest:
    strategy: RetrievalStrategy = "prefix"
    queries: list[str] = field(default_factory=list)
    store: SnapshotStore | None = None
    prefix_limit: int = 16_000
    knowledge_spans: list[EvidenceSpan] = field(default_factory=list)
    audit: EvidencePack | None = None
    rendered: str = ""
    reranker: PairModel | None = None
    cache: RankingCache | None = field(default_factory=_active_cache.get)
    worker_batch: "WorkerBatch | None" = None
    prefix_reused: bool = False
    worker_recovery: bool = False
    strict_citations: bool = False
    draft: str = ""


class WorkerBatch:
    """A single round's immutable source list. Never checkpoint or share across rounds."""

    def __init__(self, sources):
        self.sources = sources
        self.lock = asyncio.Lock()
        self.entries = {}

    async def render(self, sources, question, request, *, limit, per_source):
        async def build():
            return await asyncio.to_thread(
                build_context, sources, question, request, limit=limit, per_source=per_source
            )

        # Ranked windows can vary by assignment, even on identical page snapshots.
        if sources is not self.sources or request.strategy != "prefix":
            return await build()
        key = (limit, per_source, request.prefix_limit, id(request.store))
        async with self.lock:
            if key in self.entries:
                digest, audit = self.entries[key]
                request.rendered = digest
                request.audit = audit.model_copy(deep=True)
                request.audit.timings_ms = {}
                request.prefix_reused = True
                return digest
            digest = await build()
            if not request.audit.warnings:
                self.entries[key] = (digest, request.audit.model_copy(deep=True))
            return digest


def resolve(source: SourceRecord, store: SnapshotStore | None, warnings: list[str]) -> Document:
    doc_id = digest(str(source.url))
    if source.snapshot_id:
        try:
            if not store:
                raise ValueError("Snapshot store unavailable")
            page = store.load(source.snapshot_id)
            return Document(source.id, doc_id, page, source.snapshot_id)
        except (OSError, ValueError) as exc:
            warnings.append(
                f"{source.id}: snapshot unavailable ({type(exc).__name__}), "
                "using saved preview or snippet"
            )
    body = bool(source.content.strip())
    text = source.content if body else source.snippet
    return Document(
        source.id,
        doc_id,
        Page(text=text),
        source.snapshot_id if body and source.snapshot_id else digest(text),
        not body,
    )


def _header(source: SourceRecord, doc: Document):
    label = "Snippet" if doc.snippet else "Content"
    return (
        f"[{source.id}] {source.title}\nURL: {source.url}\n"
        f"Published: {source.published_at or 'unknown'}\n{label}: "
    )


def _clip(span: EvidenceSpan, n: int) -> EvidenceSpan:
    text = span.text[:n]
    return span.model_copy(
        update={"text": text, "end": span.start + len(text), "token_count": count_tokens(text)}
    )


def _prefix(docs, headers, audit, per_source, prefix_limit):
    available = audit.character_limit - sum(map(len, headers.values())) - 2 * (len(docs) - 1)
    allocation = min(per_source, prefix_limit, max(0, available) // max(1, len(docs)))
    sections = []
    for doc in docs:
        text = doc.page.text[:prefix_limit]
        if text:
            span = doc.span(0, len(text), "prefix-v1")
            if len(audit.top5) < 5:
                audit.top5.append(span.model_copy(update={"text": ""}))
            _, end = safe_range(doc.page.text, 0, min(allocation, len(text)))
            text = text[:end]
            if text:
                audit.spans.append(_clip(span, end))
        sections.append(headers[doc.source_id] + text)
    return "\n\n".join(sections)[: audit.character_limit]


def _fit(span, room, keywords):
    """Keep the matching sentence when the best chunk exceeds its allocation."""
    if len(span.text) <= room:
        return span
    lower = span.text.lower()
    positions = [lower.find(t) for t in sorted(keywords) if t in lower]
    if not positions:
        return _clip(span, room)
    # Prefer the densest matching window with a deterministic leftmost tie-break.
    starts = {0, len(span.text) - room}
    for pos in positions:
        starts.add(max(0, min(len(span.text) - room, pos - room // 3)))
    offset = max(sorted(starts), key=lambda a: sum(a <= p < a + room for p in positions))
    return _clip(
        span.model_copy(update={"start": span.start + offset, "text": span.text[offset:]}), room
    )


def _pack(ranking, headers, audit, per_source, keywords, pages):
    sections = {}
    used = {}
    seen = set()
    ranges = {}
    remaining = audit.character_limit
    for chunk in ranking.ordered:
        span = chunk.span
        sid = span.source_id
        if span.text.strip() in seen:
            continue
        # Never concatenate disjoint excerpts without a separator.
        prior = ranges.setdefault(sid, [])
        start, end = span.start, span.end
        for left, right in prior:
            if left <= start < right:
                start = right
            if left < end <= right:
                end = left
            if start < left and right < end:
                end = left
        if end <= start:
            continue
        content = span.text[start - span.start : end - span.start]
        if not content.strip():
            continue
        prefix = ("\n\n" if sections else "") + headers[sid] if sid not in sections else "\n…\n"
        room = min(remaining - len(prefix), per_source - used.get(sid, 0))
        header = chunk.header
        repeat = header is not None and not any(
            a <= header.start and b >= header.end for a, b in prior
        )
        if repeat:
            room -= len(header.text) + 1
        if room <= 0:
            continue
        clipped = _fit(span.model_copy(update={"text": content, "start": start}), room, keywords)
        a, b = safe_range(pages[sid], clipped.start, clipped.end)
        if (a, b) != (clipped.start, clipped.end):
            clipped = _clip(clipped.model_copy(update={"start": a, "text": pages[sid][a:b]}), b - a)
        if not clipped.text.strip():
            continue
        piece = clipped.text
        if repeat:
            audit.spans.append(header)
            prior.append((header.start, header.end))
            piece = header.text + "\n" + piece
        sections[sid] = sections.get(sid, "") + prefix + piece
        remaining -= len(prefix) + len(piece)
        used[sid] = used.get(sid, 0) + len(piece)
        audit.spans.append(clipped)
        prior.append((clipped.start, clipped.end))
        seen.add(span.text.strip())
        if remaining <= 0:
            break
    return "".join(sections.values())


def restore_spans(spans, docs, warnings):
    from deep_research_agent.chunking import Chunk

    by_id = {d.source_id: d for d in docs}
    selected = []
    for span in spans:
        doc = by_id.get(span.source_id)
        if (
            doc is None
            or doc.version != span.snapshot_id
            or doc.doc_id != span.doc_id
            or not 0 <= span.start < span.end <= len(doc.page.text)
        ):
            warnings.append(f"{span.source_id}: pinned evidence unavailable")
            continue
        selected.append(
            Chunk(span.model_copy(update={"text": doc.page.text[span.start : span.end]}))
        )
    return selected


def build_context(
    sources: list[SourceRecord],
    question: str,
    request: EvidenceRequest,
    *,
    limit: int,
    per_source: int,
    size: int = 384,
    overlap: int = 64,
    structural: bool = True,
) -> str:
    audit = EvidencePack(strategy=request.strategy, character_limit=max(0, limit))
    request.audit = audit
    start = perf_counter()
    docs = [resolve(s, request.store, audit.warnings) for s in sources]
    headers = {s.id: _header(s, d) for s, d in zip(sources, docs, strict=True)}
    loaded = perf_counter()
    if request.strategy in ("bm25", "dense", "hybrid"):
        # Rehydrate the exact coordinates selected by the pinned release, without
        # copying a document into each LangGraph checkpoint or reranking it as BM25.
        pages = {doc.source_id: doc.page.text for doc in docs}
        local = restore_spans(request.knowledge_spans, docs, audit.warnings)
        known = {c.span.source_id for c in local}
        docs = [doc for doc in docs if doc.source_id not in known]
        if not local:
            audit.strategy = "bm25"
        key = (
            question,
            tuple(request.queries),
            size,
            overlap,
            structural,
            tuple((d.source_id, d.doc_id, d.version, d.snippet) for d in docs),
        )
        # Resolve and validate snapshots even on hits. A damaged file must not
        # resurrect the previous full text from an in-memory ranking.
        cache = None if audit.warnings else request.cache
        if cache and cache.key == key and cache.ranking is not None:
            ranking = cache.ranking
            audit.cache_hit = True
            audit.timings_ms.update(chunking=0, retrieval=0)
        else:
            chunks = [
                c for doc in docs for c in chunk_document(doc, size, overlap, structural=structural)
            ]
            split = perf_counter()
            ranking = rank(chunks, question, request.queries)
            ranked = perf_counter()
            audit.timings_ms.update(
                chunking=(split - loaded) * 1000, retrieval=(ranked - split) * 1000
            )
            if cache:
                cache.key, cache.ranking = key, ranking
        if local:
            ranking = Ranking(
                [c for pair in zip_longest(local, ranking.ordered) for c in pair if c is not None]
            )
        # Rerank across pinned knowledge and web hits, without mutating cached order.
        head = ranking.ordered[:20]
        if request.reranker and head:
            begin = perf_counter()
            try:
                scores = request.reranker.predict(
                    [(question, c.span.text) for c in head], nli=False
                )
                pairs = zip(head, scores, strict=True)
                head = [c for c, _ in sorted(pairs, key=lambda pair: -pair[1])]
                audit.reranked = len(head)
            except Exception as exc:
                audit.warnings.append(f"Local reranker unavailable ({type(exc).__name__})")
            audit.timings_ms["rerank"] = (perf_counter() - begin) * 1000
        ranking = Ranking(prioritize(question, head) + ranking.ordered[20:])
        audit.top5 = [c.span.model_copy(update={"text": ""}) for c in ranking.ordered[:5]]
        rendered = _pack(
            ranking,
            headers,
            audit,
            per_source,
            set(terms(question + " " + " ".join(request.queries))),
            pages,
        )
        visible_terms = {term for span in audit.spans for term in terms(span.text)}
        audit.uncovered = [q for q in request.queries if not visible_terms.intersection(terms(q))]
        if not audit.spans and docs:
            audit.warnings.append("No usable BM25 hits, falling back to prefix")
            audit.strategy = "prefix"
    if audit.strategy == "prefix":
        rendered = _prefix(docs, headers, audit, per_source, request.prefix_limit)
    signs = {}
    for span in audit.spans:
        for rule in policies(span.text):
            signs.setdefault(rule.key, set()).add(rule.allowed)
    audit.policy_conflicts = [
        f"{scope}{action}" for (scope, action), values in signs.items() if len(values) > 1
    ]
    if audit.policy_conflicts:
        audit.warnings.append("Opposing policy statements visible; verify applicability")
    assert len(rendered) <= audit.character_limit
    request.rendered = rendered
    audit.timings_ms.update(load=(loaded - start) * 1000, total=(perf_counter() - start) * 1000)
    return rendered
