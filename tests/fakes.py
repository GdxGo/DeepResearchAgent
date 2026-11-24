"""Deterministic collaborators used by orchestration tests."""

import httpx

from deep_research_agent.model_gateway import ModelCallResult
from deep_research_agent.models import (
    CitationAssessment,
    GapAnalysis,
    ResearchPlan,
    SourceRecord,
    TokenUsage,
)


class FakeResearchModel:
    def __init__(
        self,
        *,
        require_second_round: bool = False,
        fail_operation: str | None = None,
        evidence_context_characters: int = 0,
        output_token_limit: int = 0,
        output_tokens: int = 5,
        verification_valid: bool = True,
    ) -> None:
        self.require_second_round = require_second_round
        self.fail_operation = fail_operation
        self.evidence_context_characters = evidence_context_characters
        self.output_token_limit = output_token_limit
        self.output_tokens = output_tokens
        self.verification_valid = verification_valid

    def _result(self, output):
        return ModelCallResult(
            output=output,
            usage=TokenUsage(input_tokens=10, output_tokens=self.output_tokens),
            model="fake-model",
            evidence_context_characters=self.evidence_context_characters,
            output_token_limit=self.output_token_limit,
        )

    def _maybe_fail(self, operation: str) -> None:
        if self.fail_operation == operation:
            raise RuntimeError(f"Injected {operation} failure")

    async def create_plan(self, question: str) -> ModelCallResult[ResearchPlan]:
        self._maybe_fail("create_plan")
        return self._result(
            ResearchPlan(
                objective=question,
                subquestions=["official architecture", "evaluation approach"],
                source_preferences=["official documentation"],
                completion_criteria=["two supported dimensions"],
            )
        )

    async def analyze_gaps(
        self, question, plan, sources, iteration
    ) -> ModelCallResult[GapAnalysis]:
        self._maybe_fail("analyze_gaps")
        needs_more = self.require_second_round and iteration == 1
        return self._result(
            GapAnalysis(
                enough_evidence=not needs_more,
                coverage_score=0.5 if needs_more else 1.0,
                missing_topics=["reliability"] if needs_more else [],
                follow_up_queries=["official reliability docs"] if needs_more else [],
                reasoning="Deterministic test decision",
            )
        )

    async def write_report(self, question, plan, sources, gap_analysis) -> ModelCallResult[str]:
        self._maybe_fail("write_report")
        return self._result(f"# Result\n\n{question} is supported by collected evidence [S1].")

    async def verify_citations(
        self, question, report, sources
    ) -> ModelCallResult[CitationAssessment]:
        self._maybe_fail("verify_citations")
        return self._result(CitationAssessment(valid=self.verification_valid, issues=[]))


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


class FlakySearchProvider(FakeSearchProvider):
    def __init__(self) -> None:
        self.calls = 0

    async def search(self, query: str, *, max_results: int) -> list[SourceRecord]:
        self.calls += 1
        if self.calls == 1:
            request = httpx.Request("POST", "https://api.example.com/search")
            raise httpx.ConnectError("temporary connection failure", request=request)
        return await super().search(query, max_results=max_results)


class FakePageFetcher:
    async def fetch_text(self, url: str) -> str:
        return f"Trusted test fixture content from {url}"


class FailingPageFetcher:
    def __init__(self) -> None:
        self.calls = 0

    async def fetch_text(self, url: str) -> str:
        self.calls += 1
        raise ValueError("unsupported response")
