"""Scripted offline demo: a late counterexample reopens a submitted finding."""

import asyncio
from pathlib import Path

from deep_research_agent.graph import DeepResearchGraph
from deep_research_agent.models import ResearchPlan, ResearchRequest, SharedAction, SourceRecord
from deep_research_agent.service import ResearchService
from tests.fakes import FakeResearchModel

QUESTION = "Compare Atlas v2 snapshot retention with the recovery window."
PAGES = {
    "retention": "Atlas v2 retains snapshots for 30 days.",
    "recovery": "Atlas v2 supports recovery within 48 hours.",
    "appendix": "Atlas v2 retains snapshots for 14 days.",
}


class Sources:
    async def search(self, query, *, max_results):
        return [SourceRecord(title=query, url=f"https://example.org/{query}", snippet=PAGES[query])]

    async def fetch_text(self, url):
        return PAGES[url.rsplit("/", 1)[-1]]


class DemoModel(FakeResearchModel):
    async def create_plan(self, question):
        return self._result(
            ResearchPlan(objective=question, subquestions=["retention", "recovery"])
        )

    async def decide_action(self, question, task, sources):
        board = task["shared"]
        if task["round"] == 1:
            action = SharedAction(action="web_search", query=task["topics"][0])
        elif task["worker"] == "W1":
            if board["conflicts"]:
                assert board["inbox"][0]["sender"] == "W2"
                action = SharedAction(
                    action="finish",
                    note="Conflicting durations. No verdict.",
                    source_ids=["S1", "S3"],
                )
            else:
                action = SharedAction(action="finish", note="30 days", source_ids=["S1"])
        elif task["round"] == 2:
            action = SharedAction(
                action="web_search",
                query="appendix",
                message=dict(
                    target="W1",
                    text="Cross-check the appendix before concluding.",
                    source_ids=["S1"],
                ),
            )
        else:
            action = SharedAction(action="finish", note="48 hours", source_ids=["S2"])
        return self._result(action)

    async def write_report(self, question, plan, sources, gap_analysis, **options):
        assert "Potentially conflicting" in str(plan.completion_criteria)
        return self._result(
            "Atlas v2 retention is unresolved: 30 days [S1] vs 14 days [S3]. "
            "Recovery is supported within 48 hours [S2]."
        )


async def main():
    directory = Path("data/evaluations/shared-demo")
    corpus = Sources()
    service = ResearchService(
        DeepResearchGraph(model=DemoModel(), search_provider=corpus, page_fetcher=corpus),
        run_directory=directory,
    )
    report = await service.run(ResearchRequest(question=QUESTION, profile="shared_team"))
    assert not report.errors, report.errors
    for e in report.trace:
        if e.operation == "team_sync":
            print(e.retrieval_details)
    board = report.team_memory
    assert len(board["conflicts"]) == 1 and board["messages"][0]["delivered"] == ["W1"]
    assert board["findings"]["W1"]["round"] == 3
    print(report.answer_markdown)
    print("Trace:", directory / (report.run_id + ".json"))


if __name__ == "__main__":
    asyncio.run(main())
