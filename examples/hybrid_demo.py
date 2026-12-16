"""Exercise the real graph, PostgreSQL and E5 twice without web or LLM calls."""

import argparse
import asyncio
from pathlib import Path

from deep_research_agent.config import Settings
from deep_research_agent.graph import DeepResearchGraph
from deep_research_agent.inspection import render_evidence_inspector
from deep_research_agent.knowledge.database import engine
from deep_research_agent.knowledge.embeddings import E5
from deep_research_agent.knowledge.hybrid import KnowledgeReader
from deep_research_agent.models import ResearchRequest
from deep_research_agent.replay import ReplayModel, load_cases
from deep_research_agent.service import ResearchService
from deep_research_agent.snapshots import SnapshotStore


async def demo(collection):
    settings = Settings()
    output = Path("data/evaluations/hybrid")
    case = next(c for c in load_cases() if c["id"] == "tail-02")
    reader = KnowledgeReader(
        engine(settings),
        E5(settings.kb_model_dir),
        timeout=settings.kb_timeout_seconds,
        workers=settings.kb_workers,
    )
    graph = DeepResearchGraph(
        model=ReplayModel(case["queries"]),
        search_provider=None,
        page_fetcher=None,
        snapshot_store=SnapshotStore(settings.snapshot_directory),
        knowledge=reader,
    )
    service = ResearchService(graph, run_directory=output / "runs")
    try:
        for i in range(2):
            report = await service.run(
                ResearchRequest(
                    question=case["question"],
                    retrieval="hybrid",
                    knowledge_only=True,
                    collection=collection,
                )
            )
            assert report.index_version and not report.metrics.knowledge_fallbacks, report.errors
            assert not report.metrics.search_queries and not report.metrics.pages_fetched
            event = next(e for e in report.trace if e.operation == "knowledge_search")
            assert event.retrieval_details["cache_hits"] == i * report.metrics.knowledge_queries
            assert case["gold_evidence"][0]["quote"] in report.answer_markdown
            assert (
                report.claim_evidence and report.claim_evidence[0].evidence[0].origin == "writing"
            )
            print(report.run_id, report.index_version, report.answer_markdown)
            print(
                "E5 cache hits",
                event.retrieval_details["cache_hits"],
                "web queries",
                report.metrics.search_queries,
            )
        path = output / "hybrid-inspector.html"
        path.write_text(render_evidence_inspector(report), encoding="utf8")
        print(path.resolve())
    finally:
        await service.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", default="default")
    asyncio.run(demo(parser.parse_args().collection))
