"""Exercise a real MCP subprocess and a graph with no DB engine, web or generative API."""

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from deep_research_agent.config import Settings
from deep_research_agent.graph import DeepResearchGraph
from deep_research_agent.inspection import render_evidence_inspector
from deep_research_agent.knowledge.backend import record_calls
from deep_research_agent.models import ResearchRequest
from deep_research_agent.replay import ReplayModel, load_cases
from deep_research_agent.service import ResearchService, knowledge_resources

OUTPUT = Path("data/evaluations/mcp")


async def demo(cache):
    settings = Settings(
        _env_file=None,
        kb_backend="mcp_stdio",
        kb_password="",
        mcp_cache_dir=cache,
        mcp_collections="default",
        openai_api_key="",
        tavily_api_key="",
    )
    backend, store = knowledge_resources(settings)
    case = next(c for c in load_cases() if c["id"] == "tail-02")
    graph = DeepResearchGraph(
        model=ReplayModel(case["queries"]),
        search_provider=None,
        page_fetcher=None,
        knowledge=backend,
        snapshot_store=store,
    )
    service = ResearchService(graph, run_directory=OUTPUT / "runs")
    try:
        report = await service.run(
            ResearchRequest(
                question=case["question"],
                retrieval="hybrid",
                knowledge_only=True,
                collection="default",
            )
        )
        assert report.index_version and not report.metrics.knowledge_fallbacks, report.errors
        assert report.metrics.search_queries == report.metrics.pages_fetched == 0
        assert case["gold_evidence"][0]["quote"] in report.answer_markdown
        assert report.claim_evidence[0].evidence[0].origin == "writing"
        trace = [c for e in report.trace for c in e.retrieval_details.get("mcp_calls", [])]
        assert {"get_index_stats", "search_knowledge", "get_document"} <= {c["tool"] for c in trace}
        print(report.answer_markdown, report.index_version, flush=True)
        print("MCP", [t["tool"] for t in trace], flush=True)
        ref = None
        with record_calls() as checks:
            for _ in range(100):
                response = await backend.client.call(
                    "search_knowledge",
                    query="MCS 27 门限",
                    collection="default",
                    index_version=report.index_version,
                    retrieval="hybrid",
                    top_k=3,
                )
                assert response.strategy == "hybrid" and not response.details.get("fallback")
                assert response.index_version == report.index_version
                ids = [h.span.chunk_id for h in response.hits]
                assert ids and (ref is None or ref == ids)
                ref = ids
        assert len(checks) == 100 and all(c["status"] == "success" for c in checks)
        return report, dict(
            index_version=report.index_version,
            trace=trace,
            consecutive=len(checks),
            web_queries=report.metrics.search_queries,
            stable_top3=ref,
        )
    finally:
        await service.close()


if __name__ == "__main__":
    with TemporaryDirectory() as d:
        report, proof = asyncio.run(demo(Path(d)))
    (OUTPUT / "agent.json").write_text(json.dumps(proof, indent=2), encoding="utf8")
    (OUTPUT / "inspector.html").write_text(render_evidence_inspector(report), encoding="utf8")
    print("100 consecutive calls OK", (OUTPUT / "inspector.html").resolve())
