"""Run inside the Compose API container. No model, web or DB credentials needed."""

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory

from deep_research_agent.config import Settings
from deep_research_agent.graph import DeepResearchGraph
from deep_research_agent.models import ResearchRequest
from deep_research_agent.replay import ReplayModel
from deep_research_agent.service import ResearchService, knowledge_resources


async def demo(root):
    settings = Settings(mcp_cache_dir=root / "cache")
    assert settings.kb_backend == "mcp_http" and not settings.kb_password.get_secret_value()
    backend, store = knowledge_resources(settings)
    graph = DeepResearchGraph(
        model=ReplayModel(["MCS 27 门限"]),
        search_provider=None,
        page_fetcher=None,
        knowledge=backend,
        snapshot_store=store,
    )
    service = ResearchService(graph, run_directory=root / "runs")
    try:
        report = await service.run(
            ResearchRequest(
                question="测试链路的 MCS 27 在何种条件下可用？",
                retrieval="hybrid",
                knowledge_only=True,
                collection="default",
            )
        )
        calls = [c for event in report.trace for c in event.retrieval_details.get("mcp_calls", [])]
        assert report.index_version and not report.metrics.knowledge_fallbacks, report.errors
        assert report.metrics.search_queries == report.metrics.mcp_failures == 0
        assert report.metrics.mcp_calls == len(calls)
        assert all(c["transport"] == "http" for c in calls)
        assert {"get_index_stats", "search_knowledge", "get_document"} <= {c["tool"] for c in calls}
        assert "MCS 27 仅在信噪比达到 24 dB 时可用。" in report.answer_markdown
        print(report.answer_markdown)
        print("HTTP", [c["tool"] for c in calls], report.metrics.mcp_duration_ms, "ms")
    finally:
        await service.close()


if __name__ == "__main__":
    with TemporaryDirectory() as temp:
        asyncio.run(demo(Path(temp)))
