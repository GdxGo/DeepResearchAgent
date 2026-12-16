"""Opt-in integration checks against migrated PostgreSQL, with isolated test schemas."""

import os
from uuid import uuid4

import numpy as np
import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session
from sqlalchemy.schema import CreateSchema, DropSchema

from deep_research_agent.config import Settings
from deep_research_agent.knowledge.database import engine
from deep_research_agent.knowledge.dense import bm25_search, dense_search, lexical_corpus
from deep_research_agent.knowledge.indexing import publish
from deep_research_agent.knowledge.repository import InputPage, resolve_index, stats
from deep_research_agent.knowledge.tables import Base, Embedding, Passage, Release
from deep_research_agent.snapshots import SnapshotStore, normalize

pytestmark = pytest.mark.skipif(os.getenv("DRA_TEST_KB") != "1", reason="requires local pgvector")


@pytest.fixture
def db():
    root = engine(Settings())
    schema = "test_" + uuid4().hex
    with root.begin() as conn:
        conn.execute(CreateSchema(schema))
    try:
        isolated = root.execution_options(schema_translate_map={None: schema})
        Base.metadata.create_all(isolated)
        yield isolated
    finally:
        with root.begin() as conn:
            conn.execute(DropSchema(schema, cascade=True))
        root.dispose()


class Stub:
    encoder_id = "test-v1"

    def __init__(self):
        self.calls = []

    def length(self, text):
        return len(text)

    def encode(self, texts):
        self.calls.append(texts)
        array = np.zeros((len(texts), 384))
        for i, text in enumerate(texts):
            array[i, 0 if "猫" in text else 1] = 1
        return array


def page(name, value):
    return InputPage("https://example.com/" + name, name, normalize(value))


def test_merge_reimport_cache_version_pin_and_scope(db, tmp_path):
    store = SnapshotStore(tmp_path)
    model = Stub()
    items = [page("a", "小猫"), page("b", "小狗"), page("empty", "")]
    first = publish(db, items, store, model, batch_size=1)
    assert first["documents"] == 3 and first["with_body"] == first["chunks"] == 2
    assert len(model.calls) == 2 and first["encoded"] == 2
    repeated = publish(db, list(reversed(items)), store, model)
    assert repeated["new_vectors"] == repeated["encoded"] == 0
    assert repeated["index_version"] == first["index_version"]
    with Session(db) as session:
        before = resolve_index(session, "default")
        changed = publish(db, [page("a", "小狗")], store, model)
        assert changed["encoded"] == 0 and changed["new_vectors"] == 1
        assert changed["index_version"] != first["index_version"]
        assert dense_search(session, before, model, "猫", 1)[0].span.text == "小猫"
        active = resolve_index(session, "default")
        assert active.index_version == changed["index_version"]
        hits = dense_search(session, active, model, "猫")
        assert all(hit.span.text == "小狗" for hit in hits)
        assert len(hits) == 2
        assert session.scalar(select(func.count()).select_from(Passage)) == 3
        assert session.scalar(select(func.count()).select_from(Embedding)) == 3
        old = resolve_index(session, "default", first["index_version"])
        assert bm25_search(lexical_corpus(session, old), "小猫")[0].span.text == "小猫"
        assert stats(session, old)["documents"] == 3
        with pytest.raises(ValueError, match="No matching"):
            resolve_index(session, "another", old.index_version)


def test_failed_encoding_is_atomic_and_models_are_isolated(db, tmp_path):
    store = SnapshotStore(tmp_path)
    model = Stub()
    item = page("a", "小猫")
    prior = publish(db, [item], store, model)

    class Bad(Stub):
        def encode(self, texts):
            return np.zeros((len(texts), 384))

    with pytest.raises(ValueError, match="norm"):
        publish(db, [page("a", "小狗")], store, Bad())
    with Session(db) as session:
        assert resolve_index(session, "default").index_version == prior["index_version"]
        assert session.scalar(select(func.count()).select_from(Release)) == 1
        assert session.scalar(select(func.count()).select_from(Passage)) == 1
    model.encoder_id = "test-v2"
    result = publish(db, [item], store, model)
    assert result["encoded"] == 1
    with Session(db) as session:
        active = resolve_index(session, "default")
        with pytest.raises(ValueError, match="encoder"):
            dense_search(session, active, Stub(), "猫")
        assert stats(session, active)["embeddings"] == 1
        assert dense_search(session, active, model, "猫")[0].similarity == pytest.approx(1)


def test_duplicate_urls_and_replace(db, tmp_path):
    store = SnapshotStore(tmp_path)
    a = page("a", "小猫")
    b = page("b", "小狗")
    with pytest.raises(ValueError, match="Conflicting"):
        publish(db, [a, page("a", "小狗")], store, Stub())
    first = publish(db, [a, a, b], store, Stub())
    assert first["documents"] == 2
    assert publish(db, [a], store, Stub(), replace=True)["documents"] == 1
    assert publish(db, [b, a], store, Stub())["index_version"] == first["index_version"]


def test_async_dense_path_uses_pinned_version(db, tmp_path):
    import asyncio

    from sqlalchemy.ext.asyncio import AsyncSession

    from deep_research_agent.knowledge.database import async_engine
    from deep_research_agent.knowledge.dense import async_dense_search

    model = Stub()
    info = publish(db, [page("a", "小猫")], SnapshotStore(tmp_path), model)
    publish(db, [page("a", "小狗")], SnapshotStore(tmp_path), model)

    async def run():
        root = async_engine(Settings())
        isolated = root.execution_options(
            schema_translate_map=db.get_execution_options()["schema_translate_map"]
        )
        try:
            async with AsyncSession(isolated) as session:
                hits = await async_dense_search(
                    session, "default", info["index_version"], model, "猫"
                )
                assert hits[0].span.text == "小猫"
        finally:
            await root.dispose()

    with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
        runner.run(run())


def test_failed_fetch_does_not_replace_a_valid_document(db, tmp_path):
    store = SnapshotStore(tmp_path)
    original = publish(db, [page("a", "示例正文")], store, Stub())
    missed = InputPage("https://example.com/a", "a", normalize(""), "timeout")
    result = publish(db, [missed], store, Stub())
    assert result["index_version"] == original["index_version"]
    assert result["kept_previous"] == 1 and result["encoded"] == 0


def test_hybrid_cache_encoder_outage_and_snapshot_loss(db, tmp_path):
    from deep_research_agent.knowledge.hybrid import KnowledgeReader

    store = SnapshotStore(tmp_path / "pages")
    model = Stub()
    version = publish(
        db, [page("a", "小猫喜欢在沙发上午睡。"), page("b", "小狗喜欢叼球。")], store, model
    )["index_version"]
    reader = KnowledgeReader(db, model)
    for i in range(2):
        result = reader.search("default", version, ["猫", "猫"], "hybrid")
        assert result.hits[0].title == "a" and result.hits[0].rrf_score
        assert result.details["cache_hits"] == i and result.details["encoded"] == 1 - i
    assert not reader.for_graph(
        "default", version, ["猫"], "hybrid", SnapshotStore(tmp_path / "empty")
    ).hits

    class Broken(Stub):
        def encode(self, texts):
            raise RuntimeError("never-log-this")

    for strategy in ("dense", "hybrid"):
        result = KnowledgeReader(db, Broken()).search("default", version, ["小猫"], strategy)
        assert result.hits[0].title == "a" and result.strategy == "bm25"
        assert result.details["fallback"] == "RuntimeError" and "never-log-this" not in str(
            result.details
        )


async def test_cancel_resume_uses_pinned_release_and_next_run_sees_update(db, tmp_path):
    import asyncio

    import aiosqlite
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    from deep_research_agent.graph import DeepResearchGraph
    from deep_research_agent.jobs import ResearchJobManager
    from deep_research_agent.knowledge.hybrid import KnowledgeReader
    from deep_research_agent.models import ResearchReport, ResearchRequest
    from deep_research_agent.replay import ReplayModel
    from deep_research_agent.service import ResearchService, checkpoint_serializer

    store = SnapshotStore(tmp_path / "pages")
    model = Stub()

    def publish_rule(hour):
        return publish(
            db, [page("a", f"小猫的自动喂食时间为每天{hour}点。")], store, model, collection="test"
        )["index_version"]

    v1 = publish_rule(8)
    entered = asyncio.Event()

    class Paused(ReplayModel):
        async def create_plan(self, *args, **kwargs):
            entered.set()
            await asyncio.Event().wait()

    def manager(llm):
        con = aiosqlite.connect(tmp_path / "checkpoints.sqlite")
        graph = DeepResearchGraph(
            model=llm,
            search_provider=None,
            page_fetcher=None,
            snapshot_store=store,
            knowledge=KnowledgeReader(db, model),
            checkpointer=AsyncSqliteSaver(con, serde=checkpoint_serializer()),
        )
        service = ResearchService(graph, run_directory=tmp_path / "runs", checkpoint_connection=con)
        return ResearchJobManager(service, job_directory=tmp_path / "jobs")

    query = "小猫的自动喂食时间是几点？"
    request = ResearchRequest(
        question=query, knowledge_only=True, retrieval="hybrid", collection="test"
    )
    first = manager(Paused([query]))
    try:
        job = await first.submit(request)
        await asyncio.wait_for(entered.wait(), timeout=5)
        assert (await first.cancel(job.run_id)).completed_steps[-1] == "bind_index"
    finally:
        await first.close()
    v2 = publish_rule(9)
    assert v1 != v2
    second = manager(ReplayModel([query]))
    try:
        for resume, version, hour in [(True, v1, 8), (False, v2, 9)]:
            queued = await second.resume(job.run_id) if resume else await second.submit(request)
            finished = await second.wait(queued.run_id)
            assert finished.status == "completed", finished
            report = ResearchReport.model_validate_json(
                (tmp_path / "runs" / f"{queued.run_id}.json").read_bytes()
            )
            assert report.index_version == version
            assert report.metrics.knowledge_sources == 1 and report.metrics.pages_fetched == 0
            assert report.metrics.knowledge_queries == 1 and not report.metrics.knowledge_fallbacks
            assert f"每天{hour}点" in report.answer_markdown
            assert report.claim_evidence[0].evidence[0].snapshot_id == report.sources[0].snapshot_id
            assert all(t.evidence.strategy == "hybrid" for t in report.trace if t.evidence)
    finally:
        await second.close()


async def test_local_budget_and_zero_support_abstention(db, tmp_path):
    from deep_research_agent.graph import DeepResearchGraph
    from deep_research_agent.knowledge.hybrid import KnowledgeReader
    from deep_research_agent.model_gateway import ModelCallResult
    from deep_research_agent.models import GapAnalysis, ResearchRequest, TokenUsage
    from deep_research_agent.replay import ReplayModel
    from deep_research_agent.service import ResearchService

    class NoSupport(ReplayModel):
        async def analyze_gaps(self, *args, **kwargs):
            analysis = GapAnalysis(
                enough_evidence=False, coverage_score=0, follow_up_queries=["门店周末"]
            )
            return ModelCallResult(analysis, TokenUsage(), "offline")

    store = SnapshotStore(tmp_path / "pages")
    model = Stub()
    publish(db, [page("a", "青灯门店只公布了工作日的营业安排。")], store, model)
    reader = KnowledgeReader(db, model)
    service = ResearchService(
        DeepResearchGraph(
            model=NoSupport(["青灯营业", "青灯门店"]),
            search_provider=None,
            page_fetcher=None,
            snapshot_store=store,
            knowledge=reader,
        ),
        run_directory=tmp_path / "runs",
    )
    try:
        report = await service.run(
            ResearchRequest(
                question="青灯门店周末几点关门？",
                knowledge_only=True,
                collection="default",
                retrieval="hybrid",
                max_search_queries=1,
            )
        )
        assert report.metrics.knowledge_queries == 1 and report.metrics.search_queries == 0
        assert report.metrics.knowledge_sources == 1
        assert report.iterations == 1 and report.metrics.model_calls == 2
        assert report.writing_sequence is None and report.trace[-1].operation == "abstain"
        assert not report.citation_assessment.valid and "无法作答" in report.answer_markdown
    finally:
        await service.close()


async def test_local_and_web_share_source_cap_and_do_not_refetch(db, tmp_path):
    from deep_research_agent.graph import DeepResearchGraph
    from deep_research_agent.knowledge.hybrid import KnowledgeReader
    from deep_research_agent.models import ResearchRequest
    from deep_research_agent.replay import ReplayModel, ReplayProvider, load_cases
    from deep_research_agent.service import ResearchService

    case = next(c for c in load_cases() if c["id"] == "tail-02")
    store = SnapshotStore(tmp_path / "pages")
    model = Stub()
    publish(
        db, [page("a", "MCS 27 测试结果需要检查。"), page("b", "MCS 27 版本待复核。")], store, model
    )
    web = ReplayProvider(case)
    service = ResearchService(
        DeepResearchGraph(
            model=ReplayModel(case["queries"]),
            search_provider=web,
            page_fetcher=web,
            snapshot_store=store,
            knowledge=KnowledgeReader(db, model),
        ),
        run_directory=tmp_path / "runs",
    )
    try:
        report = await service.run(
            ResearchRequest(
                question=case["question"],
                collection="default",
                retrieval="hybrid",
                max_total_sources=2,
            )
        )
        assert (
            report.metrics.knowledge_sources
            == report.metrics.pages_fetched
            == report.metrics.search_queries
            == 1
        )
        assert report.sources[0].fetch_status == "knowledge" and len(report.sources) == 2
        assert report.metrics.knowledge_fallbacks == 0
        writing = next(t.evidence for t in report.trace if t.sequence == report.writing_sequence)
        assert {s.source_id for s in writing.spans} == {"S1", "S2"}
        assert all(s.text == store.load(s.snapshot_id).text[s.start : s.end] for s in writing.spans)
    finally:
        await service.close()
