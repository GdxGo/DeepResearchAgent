"""Pair adaptive routing with the unmodified shared team on a fixed offline corpus."""

import asyncio
from pathlib import Path

from deep_research_agent.graph import DeepResearchGraph
from deep_research_agent.models import ResearchPlan, ResearchRequest, SharedAction, SourceRecord
from deep_research_agent.service import ResearchService
from tests.fakes import FakeResearchModel

PAGES = {
    "retention": "Atlas v2 retention is 30 days.",
    "exports": "Atlas v2 exports CSV.",
    "recovery": "See the Atlas handbook.",
    "handbook": "Atlas v2 recovery takes 48 hours.",
}
FACTS = {"retention": "30 days", "exports": "CSV", "recovery": "48 hours"}
CASES = {
    "single": ("What is the Atlas retention period?", ["retention"]),
    "parallel": ("Compare Atlas retention and exports.", ["retention", "exports"]),
    "gap": ("Compare Atlas retention and recovery.", ["retention", "recovery"]),
}


class Corpus:
    async def search(self, query, *, max_results):
        if query not in PAGES:
            return []
        return [SourceRecord(title=query, url=f"https://example.org/{query}", snippet=PAGES[query])]

    async def fetch_text(self, url):
        return PAGES[url.rsplit("/", 1)[-1]]


class FixtureModel(FakeResearchModel):
    def __init__(self, topics):
        super().__init__()
        self.topics = topics

    async def create_plan(self, question):
        return self._result(ResearchPlan(objective=question, subquestions=self.topics))

    async def decide_action(self, question, task, sources):
        # Identical logic in both arms. Search for the first missing fact, then finish.
        refs = []
        for topic in task["topics"]:
            source = next((s for s in sources if FACTS[topic] in s.content), None)
            if source:
                refs.append(source.id)
                continue
            query = (
                "handbook"
                if topic == "recovery" and any(s.title == "recovery" for s in sources)
                else topic
            )
            if "web_search" not in task["available"]:
                return self._result(SharedAction(action="abstain", note="No supporting source"))
            return self._result(SharedAction(action="web_search", query=query))
        return self._result(
            SharedAction(
                action="finish", note="Located " + ", ".join(task["topics"]), source_ids=refs
            )
        )

    async def write_report(self, question, plan, sources, gap_analysis, **options):
        return self._result(
            "\n\n".join(
                f"{s.content} [{s.id}]"
                for s in sources
                if any(FACTS[topic] in s.content for topic in self.topics)
            )
        )


async def example(directory, case, profile, **options):
    question, topics = CASES[case]
    corpus = Corpus()
    graph = DeepResearchGraph(
        model=FixtureModel(topics), search_provider=corpus, page_fetcher=corpus
    )
    return await ResearchService(graph, run_directory=directory).run(
        ResearchRequest(question=question, profile=profile, **options)
    )


async def main():
    directory = Path("data/evaluations/adaptive-demo")
    print("Offline fixture | model calls | searches | facts | adaptive routes")
    for case, (_, topics) in CASES.items():
        for profile in ("shared_team", "adaptive"):
            report = await example(directory, case, profile)
            found = sum(FACTS[q] in report.answer_markdown for q in topics)
            assert found == len(topics) and report.citation_assessment.valid and not report.errors
            print(
                case,
                profile,
                report.metrics.model_calls,
                report.metrics.search_queries,
                f"{found}/{len(topics)}",
                report.metrics.supervision.get("routes", []),
            )
    print("JSON traces:", directory)


if __name__ == "__main__":
    asyncio.run(main())
