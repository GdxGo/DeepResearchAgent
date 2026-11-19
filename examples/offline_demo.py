"""Run the real job API and evidence inspector with deterministic offline fixtures."""

import argparse
import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory

import aiosqlite
import httpx
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from deep_research_agent import api
from deep_research_agent.graph import DeepResearchGraph
from deep_research_agent.jobs import ResearchJobManager
from deep_research_agent.models import SourceRecord
from deep_research_agent.service import ResearchService, checkpoint_serializer
from tests.fakes import FakeResearchModel

_CLAIM = "SQLite checkpoints preserve the completed stages of this demo workflow."
_QUESTION = "How do checkpoints help resume a background research job?"


class DemoModel(FakeResearchModel):
    def __init__(self) -> None:
        super().__init__()
        self.plan_calls = 0

    async def create_plan(self, question):
        self.plan_calls += 1
        return await super().create_plan(question)

    async def write_report(self, question, plan, sources, gap_analysis):
        return self._result(f"# Offline demonstration\n\n{_CLAIM} [S1]")


class DemoSource:
    def __init__(self) -> None:
        self.search_started = asyncio.Event()
        self.allow_search = asyncio.Event()

    async def search(self, query, *, max_results):
        self.search_started.set()
        await self.allow_search.wait()
        return [
            SourceRecord(
                title="Offline checkpoint fixture",
                url="https://example.com/offline-checkpoint-fixture",
                snippet=_CLAIM,
                relevance_score=1,
            )
        ]

    async def fetch_text(self, url):
        return _CLAIM


async def run_demo() -> str:
    model = DemoModel()
    source = DemoSource()
    with TemporaryDirectory(prefix="dra-demo-") as temp:
        data = Path(temp)
        conn = aiosqlite.connect(data / "checkpoints.sqlite")
        graph = DeepResearchGraph(
            model=model,
            search_provider=source,
            page_fetcher=source,
            checkpointer=AsyncSqliteSaver(conn, serde=checkpoint_serializer()),
        )
        service = ResearchService(graph, run_directory=data / "runs", checkpoint_connection=conn)
        manager = ResearchJobManager(service, job_directory=data / "jobs")
        api._service = service
        api._job_manager = manager

        async with (
            api.app.router.lifespan_context(api.app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=api.app), base_url="http://offline.test"
            ) as client,
        ):
            created = await client.post("/jobs", json={"question": _QUESTION, "max_iterations": 1})
            run_id = created.raise_for_status().json()["run_id"]
            job_path = f"/jobs/{run_id}"
            await asyncio.wait_for(source.search_started.wait(), timeout=5)
            running = (await client.get(job_path)).raise_for_status().json()
            assert running["completed_steps"] == ["plan"]
            print(f"Running {run_id}. Completed steps: {running['completed_steps']}")

            cancelled = (await client.post(f"{job_path}/cancel")).raise_for_status().json()
            assert cancelled["status"] == "cancelled" and cancelled["resumable"]
            event = (await client.get(f"{job_path}/events")).raise_for_status()
            assert "event: progress" in event.text and '"status": "cancelled"' in event.text
            print("Cancelled. Saved planning step and received the cancelled SSE state.")

            source.allow_search.set()
            (await client.post(f"{job_path}/resume")).raise_for_status()
            completed = await asyncio.wait_for(manager.wait(run_id), timeout=10)
            assert completed.status == "completed" and model.plan_calls == 1
            print(f"Resumed and completed. Planning calls: {model.plan_calls}")

            report_path = f"/runs/{run_id}"
            evidence = (await client.get(f"{report_path}/evidence")).raise_for_status().json()
            assert evidence["claims"][0]["status"] == "linked"
            return (await client.get(f"{report_path}/inspect")).raise_for_status().text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/evaluations/offline-demo"))
    output_dir = parser.parse_args().output_dir
    html = asyncio.run(run_demo())
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / "offline-inspector.html"
    target.write_text(html, encoding="utf-8")
    print(f"Evidence inspector: {target.resolve()}")
