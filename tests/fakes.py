"""Deterministic collaborators used by orchestration tests."""

from deep_research_agent.models import (
    CitationAssessment,
    GapAnalysis,
    ResearchPlan,
    SourceRecord,
)


class FakeResearchModel:
    def __init__(self, *, require_second_round: bool = False) -> None:
        self.require_second_round = require_second_round

    async def create_plan(self, question: str) -> ResearchPlan:
        return ResearchPlan(
            objective=question,
            subquestions=["official architecture", "evaluation approach"],
            source_preferences=["official documentation"],
            completion_criteria=["two supported dimensions"],
        )

    async def analyze_gaps(self, question, plan, sources, iteration) -> GapAnalysis:
        needs_more = self.require_second_round and iteration == 1
        return GapAnalysis(
            enough_evidence=not needs_more,
            coverage_score=0.5 if needs_more else 1.0,
            missing_topics=["reliability"] if needs_more else [],
            follow_up_queries=["official reliability docs"] if needs_more else [],
            reasoning="Deterministic test decision",
        )

    async def write_report(self, question, plan, sources, gap_analysis) -> str:
        return f"# Result\n\n{question} is supported by collected evidence [S1]."

    async def verify_citations(self, question, report, sources) -> CitationAssessment:
        return CitationAssessment(valid=True, issues=[])


class FakeSearchProvider:
    async def search(self, query: str, *, max_results: int) -> list[SourceRecord]:
        slug = query.replace(" ", "-")
        return [
            SourceRecord(
                title=f"Official source for {query}",
                url=f"https://example.com/{slug}",
                snippet="Evidence snippet",
                relevance_score=1.0,
            )
        ]


class FakePageFetcher:
    async def fetch_text(self, url: str) -> str:
        return f"Trusted test fixture content from {url}"
