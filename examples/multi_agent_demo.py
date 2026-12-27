"""Offline comparison of the real workflow on a synthetic release policy."""

import asyncio
from pathlib import Path

from deep_research_agent.graph import DeepResearchGraph
from deep_research_agent.models import GapAnalysis, ResearchPlan, ResearchRequest, SourceRecord
from deep_research_agent.service import ResearchService
from tests.fakes import FakeResearchModel

QUESTION = "What changed for Atlas v2 in retention, exports and recovery?"
TOPICS = ["retention", "exports", "recovery"]
PAGES = {
    "retention": "Atlas v2 retains snapshots for 30 days.",
    "exports": "Atlas v2 exports CSV files.",
    "recovery": "For recovery limits see the recovery manual.",
    "manual": "Atlas v2 supports recovery within 48 hours.",
}
REQUIRED = {"retention": "30 days", "exports": "CSV", "recovery": "48 hours"}


class Corpus:
    async def search(self, query, *, max_results):
        page = "manual" if query == "Atlas recovery manual" else query
        return [SourceRecord(title=page, url=f"https://example.org/{page}", snippet=PAGES[page])]

    async def fetch_text(self, url):
        return PAGES[url.rsplit("/", 1)[-1]]


class OfflineModel(FakeResearchModel):
    async def create_plan(self, question):
        return self._result(ResearchPlan(objective=question, subquestions=TOPICS))

    async def analyze_gaps(self, question, plan, sources, iteration):
        corpus = " ".join(s.content for s in sources)
        missing = [t for t in plan.subquestions if REQUIRED[t] not in corpus]
        return self._result(
            GapAnalysis(
                enough_evidence=not missing,
                coverage_score=1 - len(missing) / len(plan.subquestions),
                missing_topics=missing,
                follow_up_queries=["Atlas recovery manual"] if "recovery" in missing else [],
            )
        )

    async def write_report(self, question, plan, sources, gap_analysis):
        rows = [
            f"{s.content} [{s.id}]"
            for s in sources
            if any(v in s.content for v in REQUIRED.values())
        ]
        return self._result("\n\n".join(rows))


async def main():
    corpus = Corpus()
    service = ResearchService(
        DeepResearchGraph(model=OfflineModel(), search_provider=corpus, page_fetcher=corpus),
        run_directory=Path("data/evaluations/team-demo"),
    )
    print("Synthetic fixture. Counts measure orchestration only. No external services.")
    for profile in ("full", "multi_agent"):
        report = await service.run(ResearchRequest(question=QUESTION, profile=profile))
        print(
            f"\n{profile} | model calls={report.metrics.model_calls} | "
            f"searches={report.metrics.search_queries} | rounds={report.iterations}"
        )
        for event in report.trace:
            info = event.retrieval_details
            if event.operation == "worker_review":
                action = "done" if info["review"]["enough_evidence"] else "needs evidence"
                print(
                    f"  Round {info['round']} / {info['worker_id']} / "
                    f"{', '.join(info['topics'])} / {action}"
                )
            if event.operation == "team_merge":
                print(f"  Supervisor proposes: {info['proposed']}")
        assert not report.errors, report.errors
        assert all(value in report.answer_markdown for value in REQUIRED.values())
        print(f"  Trace: data/evaluations/team-demo/{report.run_id}.json")
    print("\n" + report.answer_markdown)


if __name__ == "__main__":
    asyncio.run(main())
