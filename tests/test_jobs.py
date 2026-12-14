import asyncio
import json
from datetime import UTC, datetime

import aiosqlite
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from deep_research_agent.graph import DeepResearchGraph
from deep_research_agent.jobs import ResearchJobManager
from deep_research_agent.models import ResearchJob, ResearchRequest
from deep_research_agent.service import ResearchService, checkpoint_serializer
from tests.fakes import FakePageFetcher, FakeResearchModel, FakeSearchProvider


class CountingResearchModel(FakeResearchModel):
    def __init__(self) -> None:
        super().__init__()
        self.plan_calls = 0

    async def create_plan(self, question):
        self.plan_calls += 1
        return await super().create_plan(question)


class BlockingSearchProvider(FakeSearchProvider):
    def __init__(self) -> None:
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    async def search(self, query: str, *, max_results: int):
        self.entered.set()
        await self.release.wait()
        return await super().search(query, max_results=max_results)


def _checkpointed_manager(tmp_path, *, model=None, search=None):
    connection = aiosqlite.connect(tmp_path / "checkpoints.sqlite")
    graph = DeepResearchGraph(
        model=model or FakeResearchModel(),
        search_provider=search or FakeSearchProvider(),
        page_fetcher=FakePageFetcher(),
        checkpointer=AsyncSqliteSaver(connection, serde=checkpoint_serializer()),
    )
    service = ResearchService(
        graph,
        run_directory=tmp_path / "runs",
        checkpoint_connection=connection,
    )
    return ResearchJobManager(service, job_directory=tmp_path / "jobs")


async def test_background_job_persists_progress_and_report(tmp_path):
    manager = _checkpointed_manager(tmp_path)
    try:
        submitted = await manager.submit(
            ResearchRequest(question="Explain durable background research execution")
        )
        completed = await manager.wait(submitted.run_id)

        assert completed.status == "completed"
        assert completed.report_available is True
        assert completed.completed_steps == ["plan", "research", "analyze", "synthesize", "verify"]
        assert (tmp_path / "jobs" / f"{submitted.run_id}.json").exists()
        assert (tmp_path / "runs" / f"{submitted.run_id}.json").exists()
    finally:
        await manager.close()


async def test_cancelled_job_resumes_from_last_completed_node(tmp_path):
    model = CountingResearchModel()
    search = BlockingSearchProvider()
    manager = _checkpointed_manager(tmp_path, model=model, search=search)
    try:
        submitted = await manager.submit(
            ResearchRequest(question="Explain cancellation and checkpoint recovery")
        )
        await asyncio.wait_for(search.entered.wait(), timeout=2)

        cancelled = await manager.cancel(submitted.run_id)
        assert cancelled.status == "cancelled"
        assert cancelled.resumable is True
        assert cancelled.completed_steps == ["plan"]

        search.release.set()
        resumed = await manager.resume(submitted.run_id)
        assert resumed.status in {"queued", "running"}
        completed = await manager.wait(submitted.run_id)

        assert completed.status == "completed"
        assert completed.report_available is True
        assert model.plan_calls == 1
    finally:
        await manager.close()


async def test_stale_running_job_is_recovered_as_interrupted(tmp_path):
    job_directory = tmp_path / "jobs"
    job_directory.mkdir()
    stale = ResearchJob(
        run_id="stale123",
        request=ResearchRequest(question="Recover an interrupted research process"),
        status="running",
        started_at=datetime.now(UTC),
    )
    (job_directory / "stale123.json").write_text(
        json.dumps(stale.model_dump(mode="json")),
        encoding="utf-8",
    )
    manager = _checkpointed_manager(tmp_path)
    try:
        recovered = await manager.get("stale123")
        assert recovered.status == "interrupted"
        assert recovered.resumable is True
    finally:
        await manager.close()


async def test_cancelled_job_can_resume_after_service_restart(tmp_path):
    search = BlockingSearchProvider()
    first_manager = _checkpointed_manager(tmp_path, search=search)
    submitted = await first_manager.submit(
        ResearchRequest(question="Resume durable research after a process restart")
    )
    await asyncio.wait_for(search.entered.wait(), timeout=2)
    cancelled = await first_manager.cancel(submitted.run_id)
    assert cancelled.status == "cancelled"
    await first_manager.close()

    second_manager = _checkpointed_manager(tmp_path)
    try:
        queued = await second_manager.resume(submitted.run_id)
        assert queued.status in {"queued", "running"}
        completed = await second_manager.wait(submitted.run_id)
        assert completed.status == "completed"
        assert completed.report_available is True
    finally:
        await second_manager.close()


async def test_restart_pins_body_and_writing_context(tmp_path):
    from deep_research_agent.models import ResearchReport
    from deep_research_agent.replay import ReplayModel, ReplayProvider, load_cases
    from deep_research_agent.snapshots import SnapshotStore, normalize

    case = next(c for c in load_cases() if c["id"] == "tail-02")
    store = SnapshotStore(tmp_path / "pages")
    provider = ReplayProvider(case)

    def manager(model):
        con = aiosqlite.connect(tmp_path / "checkpoints.sqlite")
        graph = DeepResearchGraph(
            model=model,
            search_provider=provider,
            page_fetcher=provider,
            snapshot_store=store,
            checkpointer=AsyncSqliteSaver(con, serde=checkpoint_serializer()),
        )
        service = ResearchService(graph, run_directory=tmp_path / "runs", checkpoint_connection=con)
        return ResearchJobManager(service, job_directory=tmp_path / "jobs")

    entered = asyncio.Event()

    class Paused(ReplayModel):
        async def verify_citations(self, *args, **kwargs):
            entered.set()
            await asyncio.Event().wait()

    first = manager(Paused(case["queries"]))
    try:
        job = await first.submit(ResearchRequest(question=case["question"], retrieval="bm25"))
        await asyncio.wait_for(entered.wait(), timeout=5)
        cancelled = await first.cancel(job.run_id)
        assert cancelled.completed_steps[-1] == "synthesize"
    finally:
        await first.close()
    original = case["documents"][0]["snapshot_id"]
    provider.docs[case["documents"][0]["url"]]["page"] = normalize("entirely different version")
    second = manager(ReplayModel(case["queries"]))
    try:
        await second.resume(job.run_id)
        finished = await second.wait(job.run_id)
        assert finished.status == "completed"
        report = ResearchReport.model_validate_json(
            (tmp_path / "runs" / f"{job.run_id}.json").read_bytes()
        )
        assert report.sources[0].snapshot_id == original
        assert len(report.sources[0].content) <= 512
        assert report.claim_evidence[0].evidence[0].snapshot_id == original
        assert report.metrics.pages_fetched == 1
        assert report.metrics.model_calls == 4
        assert all(e.evidence.spans[0].snapshot_id == original for e in report.trace if e.evidence)
    finally:
        await second.close()
