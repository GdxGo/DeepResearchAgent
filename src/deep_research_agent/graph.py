"""Stateful research loop implemented as a LangGraph state machine."""

import asyncio
import re
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from deep_research_agent.fetcher import SafePageFetcher
from deep_research_agent.model_gateway import ResearchModel
from deep_research_agent.models import (
    CitationAssessment,
    CitationIssue,
    GapAnalysis,
    ResearchPlan,
    SourceRecord,
)
from deep_research_agent.search import SearchProvider


class ResearchState(TypedDict):
    """Serializable state carried through every graph node."""

    question: str
    max_iterations: int
    max_results_per_query: int
    iteration: int
    plan: ResearchPlan | None
    pending_queries: list[str]
    sources: list[SourceRecord]
    gap_analysis: GapAnalysis | None
    report_markdown: str
    citation_assessment: CitationAssessment | None
    errors: list[str]


class DeepResearchGraph:
    """Plan, collect evidence, analyze gaps, write, and verify citations."""

    def __init__(
        self,
        *,
        model: ResearchModel,
        search_provider: SearchProvider,
        page_fetcher: SafePageFetcher,
        fetch_concurrency: int = 4,
    ) -> None:
        self._model = model
        self._search = search_provider
        self._fetcher = page_fetcher
        self._fetch_concurrency = fetch_concurrency
        self.compiled = self._build()

    def _build(self):
        builder = StateGraph(ResearchState)
        builder.add_node("plan", self._plan)
        builder.add_node("research", self._research)
        builder.add_node("analyze", self._analyze)
        builder.add_node("synthesize", self._synthesize)
        builder.add_node("verify", self._verify)

        builder.add_edge(START, "plan")
        builder.add_edge("plan", "research")
        builder.add_edge("research", "analyze")
        builder.add_conditional_edges(
            "analyze",
            self._route_after_analysis,
            {"research": "research", "synthesize": "synthesize"},
        )
        builder.add_edge("synthesize", "verify")
        builder.add_conditional_edges(
            "verify",
            self._route_after_verification,
            {"research": "research", "end": END},
        )
        return builder.compile()

    async def _plan(self, state: ResearchState) -> dict[str, object]:
        plan = await self._model.create_plan(state["question"])
        return {"plan": plan, "pending_queries": plan.subquestions}

    async def _research(self, state: ResearchState) -> dict[str, object]:
        queries = state["pending_queries"] or [state["question"]]
        search_results = await asyncio.gather(
            *(self._safe_search(query, state["max_results_per_query"]) for query in queries)
        )

        discovered: list[SourceRecord] = []
        errors = list(state["errors"])
        for records, search_error in search_results:
            discovered.extend(records)
            if search_error:
                errors.append(search_error)

        merged = _deduplicate_sources([*state["sources"], *discovered])
        existing_urls = {str(source.url) for source in state["sources"]}
        new_sources = [source for source in merged if str(source.url) not in existing_urls]
        fetch_errors = await self._enrich_sources(new_sources)
        errors.extend(fetch_errors)

        merged = _deduplicate_sources([*state["sources"], *new_sources])
        for index, source in enumerate(merged, start=1):
            source.id = f"S{index}"

        return {
            "sources": merged,
            "iteration": state["iteration"] + 1,
            "pending_queries": [],
            "errors": errors,
        }

    async def _analyze(self, state: ResearchState) -> dict[str, object]:
        plan = _require_plan(state)
        analysis = await self._model.analyze_gaps(
            state["question"], plan, state["sources"], state["iteration"]
        )
        return {
            "gap_analysis": analysis,
            "pending_queries": analysis.follow_up_queries,
        }

    async def _synthesize(self, state: ResearchState) -> dict[str, object]:
        plan = _require_plan(state)
        gap_analysis = _require_gap_analysis(state)
        report = await self._model.write_report(
            state["question"], plan, state["sources"], gap_analysis
        )
        return {"report_markdown": report}

    async def _verify(self, state: ResearchState) -> dict[str, object]:
        known_ids = {source.id for source in state["sources"]}
        cited_ids = set(re.findall(r"\[(S\d+)\]", state["report_markdown"]))
        structural_issues = [
            CitationIssue(
                claim="Unknown citation in generated report",
                citation_id=citation_id,
                reason="The citation ID does not match a collected source.",
                severity="high",
            )
            for citation_id in sorted(cited_ids - known_ids)
        ]
        if not cited_ids:
            structural_issues.append(
                CitationIssue(
                    claim="Report contains no inline citations",
                    reason="At least one factual claim should cite collected evidence.",
                    severity="high",
                )
            )

        semantic = await self._model.verify_citations(
            state["question"], state["report_markdown"], state["sources"]
        )
        issues = [*structural_issues, *semantic.issues]
        assessment = CitationAssessment(
            valid=not any(issue.severity == "high" for issue in issues),
            issues=issues,
        )
        follow_ups = [
            f"{state['question']} authoritative evidence for {issue.claim}"
            for issue in issues
            if issue.severity == "high"
        ][:4]
        return {"citation_assessment": assessment, "pending_queries": follow_ups}

    def _route_after_analysis(self, state: ResearchState) -> str:
        analysis = _require_gap_analysis(state)
        can_continue = state["iteration"] < state["max_iterations"]
        if not analysis.enough_evidence and analysis.follow_up_queries and can_continue:
            return "research"
        return "synthesize"

    def _route_after_verification(self, state: ResearchState) -> str:
        assessment = state["citation_assessment"]
        can_continue = state["iteration"] < state["max_iterations"]
        if assessment and not assessment.valid and state["pending_queries"] and can_continue:
            return "research"
        return "end"

    async def _safe_search(
        self, query: str, max_results: int
    ) -> tuple[list[SourceRecord], str | None]:
        try:
            return await self._search.search(query, max_results=max_results), None
        except Exception as exc:  # A failed query should not abort the complete research run.
            return [], f"Search failed for {query!r}: {type(exc).__name__}: {exc}"

    async def _enrich_sources(self, sources: list[SourceRecord]) -> list[str]:
        semaphore = asyncio.Semaphore(self._fetch_concurrency)

        async def enrich(source: SourceRecord) -> str | None:
            async with semaphore:
                try:
                    source.content = await self._fetcher.fetch_text(str(source.url))
                    return None
                except Exception as exc:  # Snippets remain usable when page retrieval fails.
                    return f"Fetch failed for {source.url}: {type(exc).__name__}: {exc}"

        results = await asyncio.gather(*(enrich(source) for source in sources))
        return [error for error in results if error]


def _deduplicate_sources(sources: list[SourceRecord]) -> list[SourceRecord]:
    by_url: dict[str, SourceRecord] = {}
    for source in sources:
        normalized = str(source.url).rstrip("/").lower()
        current = by_url.get(normalized)
        if current is None or len(source.content) > len(current.content):
            by_url[normalized] = source
    return list(by_url.values())


def _require_plan(state: ResearchState) -> ResearchPlan:
    if state["plan"] is None:
        raise RuntimeError("Research plan is unavailable")
    return state["plan"]


def _require_gap_analysis(state: ResearchState) -> GapAnalysis:
    if state["gap_analysis"] is None:
        raise RuntimeError("Gap analysis is unavailable")
    return state["gap_analysis"]
