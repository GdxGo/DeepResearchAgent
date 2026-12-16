"""Reciprocal-rank fusion over *chunk* IDs, never page IDs or raw cosine scores."""

from dataclasses import replace
from itertools import zip_longest

from .dense import Hit


def interleave(lists):
    """Give each subquery a first choice, retaining stable order on ties."""
    seen = set()
    for group in zip_longest(*lists):
        for h in group:
            if h is not None and h.span.chunk_id not in seen:
                seen.add(h.span.chunk_id)
                yield h


def fuse(lexical: list[Hit], dense: list[Hit], *, k: int = 60, limit: int = 10) -> list[Hit]:
    if k <= 0 or limit <= 0:
        raise ValueError("Positive k and limit required")
    merged = {}
    for rank_name, hits in (("lexical_rank", lexical), ("dense_rank", dense)):
        for pos, hit in enumerate(interleave([hits]), 1):
            key = hit.span.chunk_id
            prev = merged.get(key)
            if prev is None:
                prev = replace(hit, lexical_rank=None, dense_rank=None, rrf_score=0.0)
            elif (hit.span.doc_id, hit.span.snapshot_id) != (
                prev.span.doc_id,
                prev.span.snapshot_id,
            ):
                raise ValueError("Conflicting snapshot identities for one chunk")
            merged[key] = replace(
                prev,
                **{rank_name: pos},
                similarity=hit.similarity if rank_name == "dense_rank" else prev.similarity,
                rrf_score=prev.rrf_score + 1 / (k + pos),
            )
    return sorted(
        merged.values(),
        key=lambda h: (
            -h.rrf_score,
            h.lexical_rank or 10**9,
            h.dense_rank or 10**9,
            h.span.chunk_id,
        ),
    )[:limit]
