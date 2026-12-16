from threading import Event

import pytest

from deep_research_agent.config import Settings
from deep_research_agent.graph import DeepResearchGraph
from deep_research_agent.knowledge.database import engine
from deep_research_agent.knowledge.dense import Hit
from deep_research_agent.knowledge.fusion import fuse, interleave
from deep_research_agent.knowledge.hybrid import KnowledgeReader
from deep_research_agent.models import EvidenceSpan, ResearchRequest
from deep_research_agent.replay import ReplayModel, ReplayProvider, load_cases
from deep_research_agent.service import ResearchService
from deep_research_agent.snapshots import SnapshotStore


def hit(key, version="v1"):
    span = EvidenceSpan(
        source_id="S1",
        doc_id="doc",
        snapshot_id=version,
        chunk_id=key,
        start=0,
        end=1,
        token_count=1,
        chunker_version="v1",
    )
    return Hit("paper", "https://example.org/", span)


def test_rrf_uses_distinct_chunk_ranks_and_stable_ties():
    a, b, c = map(hit, "abc")
    merged = fuse([a, a, b], [c, b])
    assert [x.span.chunk_id for x in merged] == ["b", "a", "c"]
    assert merged[0].rrf_score == pytest.approx(2 / 62)
    assert merged[1].rrf_score == merged[2].rrf_score == 1 / 61
    assert merged[1].dense_rank is merged[2].lexical_rank is None
    assert [*interleave([[a, b], [c, b]])] == [a, c, b]
    assert fuse([], []) == []
    assert len(fuse([], [b, c], limit=1)) == 1
    with pytest.raises(ValueError):
        fuse([a], [hit("a", "v2")])


async def test_timeout_keeps_worker_slot_until_completion():
    reader = KnowledgeReader(None, None, timeout=0.1, workers=1)
    release = Event()
    started = Event()

    def blocking():
        started.set()
        release.wait(3)

    try:
        with pytest.raises(TimeoutError):
            await reader.bounded(blocking)
        assert started.is_set()
        with pytest.raises(TimeoutError):
            await reader.bounded(lambda: True)
    finally:
        release.set()
    reader.timeout = 2
    assert await reader.bounded(lambda: True)


@pytest.mark.parametrize("offline", [False, True])
async def test_closed_postgres_port_degrades_or_abstains(tmp_path, offline):
    case = next(c for c in load_cases() if c["id"] == "tail-02")
    provider = ReplayProvider(case)
    db = engine(Settings(kb_password="never-log-this", kb_host="127.0.0.1", kb_port=1))
    graph = DeepResearchGraph(
        model=ReplayModel(case["queries"]),
        search_provider=provider,
        page_fetcher=provider,
        snapshot_store=SnapshotStore(tmp_path / "pages"),
        knowledge=KnowledgeReader(db, None, timeout=4),
    )
    service = ResearchService(graph, run_directory=tmp_path / "runs")
    try:
        report = await service.run(
            ResearchRequest(question=case["question"], retrieval="hybrid", knowledge_only=offline)
        )
        assert report.index_version is None and report.metrics.knowledge_fallbacks == 1
        assert "never-log-this" not in report.model_dump_json()
        if offline:
            assert not report.sources and not report.citation_assessment.valid
            assert "无法作答" in report.answer_markdown
            assert report.metrics.model_calls <= 1
        else:
            assert report.sources and report.metrics.pages_fetched == 1
            assert any(t.evidence and t.evidence.strategy == "bm25" for t in report.trace)
    finally:
        await service.close()


def test_frozen_dataset_has_disjoint_documents_and_reproducible_labels():
    from collections import Counter

    from deep_research_agent.knowledge.dataset import corpus

    docs = set()
    snapshots = set()
    counts = Counter()
    for split, n in [("dev", 40), ("holdout", 20)]:
        pages, cases = corpus(split)
        assert len(cases) == n
        by_id = {p.doc_id: p.page for p in pages}
        assert len(by_id) == len(pages)
        assert docs.isdisjoint(by_id)
        docs.update(by_id)
        assert snapshots.isdisjoint(p.page.version for p in pages)
        snapshots.update(p.page.version for p in pages)
        for case in cases:
            counts[case["category"]] += 1
            gold = case["gold_evidence"]
            assert (not gold) == (case["category"] == "missing")
            if case["category"] == "long":
                assert len(gold) == 2 and gold[-1]["start"] > 16000
            for g in gold:
                p = by_id[g["doc_id"]]
                assert p.version == g["snapshot_id"]
                assert p.text[g["start"] : g["end"]] == g["quote"]
    assert len(counts) == 6 and set(counts.values()) == {10}
