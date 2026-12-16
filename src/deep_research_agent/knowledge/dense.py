"""Exact, index-scoped cosine neighbors and the same-corpus BM25 control."""

from dataclasses import dataclass

from deep_research_agent.chunking import Chunk
from deep_research_agent.models import EvidenceSpan
from deep_research_agent.retrieval import rank

from .embeddings import query_vector
from .repository import corpus_query, find_index, with_embeddings
from .tables import Embedding, Passage


@dataclass(frozen=True)
class Hit:
    title: str
    url: str
    span: EvidenceSpan
    similarity: float | None = None
    lexical_rank: int | None = None
    dense_rank: int | None = None
    rrf_score: float | None = None


def as_hit(passage, doc_id, snapshot_id, rule, title, url, distance=None):
    span = EvidenceSpan(
        source_id=doc_id,
        doc_id=doc_id,
        snapshot_id=snapshot_id,
        chunk_id=passage.chunk_id,
        heading_path=passage.heading_path,
        start=passage.start_offset,
        end=passage.end_offset,
        token_count=passage.token_count,
        chunker_version=rule,
        text=passage.content,
    )
    return Hit(title, url, span, None if distance is None else 1 - float(distance))


def _dense_query(release, encoder_id, vector, k):
    if encoder_id != release.encoder_id:
        raise ValueError("This index requires a different encoder revision")
    if not 1 <= k <= 100:
        raise ValueError("k must be 1..100")
    distance = Embedding.embedding.cosine_distance(vector)
    return (
        with_embeddings(corpus_query(release), release)
        .add_columns(distance.label("distance"))
        .order_by(distance, Passage.chunk_id)
        .limit(k)
    )


def dense_search(session, release, encoder, query, k=5):
    stmt = _dense_query(release, encoder.encoder_id, query_vector(encoder, query), k)
    return [as_hit(*row) for row in session.execute(stmt)]


async def async_dense_search(session, collection, version, encoder, query, k=5):
    import asyncio

    release = await session.scalar(find_index(collection, version))
    if not release:
        raise ValueError("No matching knowledge index")
    vector = await asyncio.to_thread(query_vector, encoder, query)
    stmt = _dense_query(release, encoder.encoder_id, vector, k)
    return [as_hit(*row) for row in await session.execute(stmt)]


def lexical_corpus(session, release):
    return [
        as_hit(*row) for row in session.execute(corpus_query(release).order_by(Passage.chunk_id))
    ]


def bm25_search(corpus, query, k=5):
    if not 1 <= k <= 100 or not query.strip():
        raise ValueError("Supply a query and k in 1..100")
    by_id = {hit.span.chunk_id: hit for hit in corpus}
    ranking = rank([Chunk(hit.span) for hit in corpus], query, [])
    return [by_id[c.span.chunk_id] for c in ranking.ordered[:k]]
