"""Version-pinned dual retrieval. All blocking work runs outside the event loop."""

import asyncio
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from threading import Lock
from time import perf_counter

from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from deep_research_agent.chunking import Chunk
from deep_research_agent.models import SourceRecord
from deep_research_agent.retrieval import BM25Index
from deep_research_agent.snapshots import digest

from .dense import Hit, _dense_query, as_hit, lexical_corpus
from .embeddings import query_vector
from .fusion import fuse, interleave
from .repository import resolve_index


@dataclass
class SearchResult:
    hits: list[Hit]
    strategy: str
    details: dict
    sources: list[SourceRecord] = field(default_factory=list)


class LexicalIndex:
    def __init__(self, hits):
        self.by_id = {h.span.chunk_id: h for h in hits}
        self.index = BM25Index([Chunk(h.span) for h in hits])

    def search(self, q, limit=20):
        chunks = self.index.rank(q, []).ordered
        return [
            replace(self.by_id[c.span.chunk_id], lexical_rank=i)
            for i, c in enumerate(chunks[:limit], 1)
        ]


class KnowledgeReader:
    """Per-service caches. A cancelled await cannot create unbounded worker threads."""

    def __init__(self, db, encoder, *, timeout=30, workers=2, cache_size=128):
        self.db = db
        self.encoder = encoder
        self.timeout = timeout
        self.slots = asyncio.Semaphore(workers)
        self.cache_size = cache_size
        self._lexical = {}
        self._vectors = OrderedDict()
        self._index_lock = Lock()
        self._encoder_lock = Lock()

    async def bounded(self, fn, *args):
        async with asyncio.timeout(self.timeout):
            await self.slots.acquire()
            try:
                future = asyncio.get_running_loop().run_in_executor(None, fn, *args)
            except BaseException:
                self.slots.release()
                raise

            def done(f):
                self.slots.release()
                if not f.cancelled():
                    f.exception()

            future.add_done_callback(done)
            return await asyncio.shield(future)

    def _session(self):
        return Session(self.db)

    def _resolve(self, session, collection, version):
        session.execute(
            text("select set_config('statement_timeout',:timeout,true)"),
            {"timeout": str(max(1, int(self.timeout * 1000)))},
        )
        return resolve_index(session, collection, version)

    def pin(self, collection):
        with self._session() as s:
            return self._resolve(s, collection, None).index_version

    def _lex(self, s, release):
        with self._index_lock:
            if release.index_version not in self._lexical:
                idx = LexicalIndex(lexical_corpus(s, release))
                if len(self._lexical) >= 2:
                    self._lexical.pop(next(iter(self._lexical)))
                self._lexical[release.index_version] = idx
            return self._lexical[release.index_version]

    def _vector(self, q):
        key = (self.encoder.encoder_id, digest(q))
        with self._encoder_lock:
            if key in self._vectors:
                self._vectors.move_to_end(key)
                return self._vectors[key], True
            vec = query_vector(self.encoder, q)
            if self.cache_size:
                self._vectors[key] = vec
                if len(self._vectors) > self.cache_size:
                    self._vectors.popitem(last=False)
            return vec, False

    def for_graph(self, collection, version, queries, strategy, store, limit=10):
        result = self.search(collection, version, queries, strategy, limit)
        pages = {}
        usable = []
        sources = {}
        for h in result.hits:
            key = h.span.snapshot_id
            if key not in pages:
                try:
                    pages[key] = store.load(key) if store else None
                except (OSError, ValueError):
                    pages[key] = None
            page = pages[key]
            if page is None or page.text[h.span.start : h.span.end] != h.span.text:
                result.details["fallback"] = "SnapshotUnavailable"
                continue
            usable.append(h)
            sources[h.url] = SourceRecord(
                title=h.title,
                url=h.url,
                snapshot_id=key,
                content=page.text[:512],
                fetch_status="knowledge",
                body_characters=len(page.text),
                truncated_by=page.truncated_by,
                missing_from=len(page.text) if page.truncated_by else None,
            )
        result.details["usable_hits"] = len(usable)
        if result.hits and not usable:
            result.details["actual"] = "unavailable"
        result.hits = usable
        result.sources = list(sources.values())
        return result

    def search(self, collection, version, queries, strategy, limit=10):
        if not version or strategy not in ("bm25", "dense", "hybrid"):
            raise ValueError("Require a pinned version and a knowledge retrieval strategy")
        if not 1 <= limit <= 100:
            raise ValueError("Knowledge candidate limit must be 1..100")
        depth = max(20, limit)
        queries = list(dict.fromkeys(q.strip() for q in queries if q.strip()))
        if not queries:
            raise ValueError("At least one query is required")
        details = {
            "index_version": version,
            "queries": queries,
            "requested": strategy,
            "encoded": 0,
            "cache_hits": 0,
            "timings_ms": {},
        }
        times = details["timings_ms"]
        started = perf_counter()
        with self._session() as s:
            release = self._resolve(s, collection, version)
            times["resolve"] = (perf_counter() - started) * 1000

            def lexical():
                start = perf_counter()
                idx = self._lex(s, release)
                lists = [idx.search(q, depth) for q in queries]
                times["bm25"] = (perf_counter() - start) * 1000
                return lists

            left = lexical() if strategy != "dense" else []
            right = []
            if strategy != "bm25":
                try:
                    for q in queries:
                        t = perf_counter()
                        vec, cached = self._vector(q)
                        times["encode"] = times.get("encode", 0) + (perf_counter() - t) * 1000
                        details["cache_hits" if cached else "encoded"] += 1
                        t = perf_counter()
                        stmt = _dense_query(release, self.encoder.encoder_id, vec, depth)
                        right.append(
                            [
                                replace(as_hit(*row), dense_rank=i)
                                for i, row in enumerate(s.execute(stmt), 1)
                            ]
                        )
                        times["vector_sql"] = (
                            times.get("vector_sql", 0) + (perf_counter() - t) * 1000
                        )
                except (SQLAlchemyError, ValueError, ImportError, RuntimeError, OSError) as exc:
                    details["fallback"] = type(exc).__name__
                    strategy = "bm25"
                    if not left:
                        s.rollback()
                        release = self._resolve(s, collection, version)
                        left = lexical()
            t = perf_counter()
            if strategy == "hybrid":
                lists = [fuse(a, b, limit=limit) for a, b in zip(left, right, strict=True)]
            else:
                lists = left if strategy == "bm25" else right
            hits = list(interleave(lists))[:limit]
            times["merge"] = (perf_counter() - t) * 1000
            times["total"] = (perf_counter() - started) * 1000
            details["actual"] = strategy
            details["ranks"] = [
                dict(
                    chunk_id=h.span.chunk_id,
                    bm25=h.lexical_rank,
                    dense=h.dense_rank,
                    rrf=h.rrf_score,
                    query_index=next(i for i, batch in enumerate(lists) if h in batch),
                )
                for h in hits
            ]
            return SearchResult(hits, strategy, details)
