"""Application service and dependency assembly."""

import asyncio
import json
from pathlib import Path
from uuid import uuid4

from deep_research_agent.config import Settings
from deep_research_agent.fetcher import SafePageFetcher
from deep_research_agent.graph import DeepResearchGraph, ResearchState
from deep_research_agent.model_gateway import OpenAICompatibleResearchModel
from deep_research_agent.models import ResearchReport, ResearchRequest
from deep_research_agent.search import TavilySearchProvider


class ConfigurationError(RuntimeError):
    """Raised when credentials required for a real research run are missing."""


class ResearchService:
    """Run research graphs and persist their externally useful result."""

    def __init__(self, graph: DeepResearchGraph, *, run_directory: Path) -> None:
        self._graph = graph
        self._run_directory = run_directory

    async def run(self, request: ResearchRequest) -> ResearchReport:
        run_id = uuid4().hex
        initial_state: ResearchState = {
            "question": request.question,
            "max_iterations": request.max_iterations,
            "max_results_per_query": request.max_results_per_query,
            "iteration": 0,
            "plan": None,
            "pending_queries": [],
            "sources": [],
            "gap_analysis": None,
            "report_markdown": "",
            "citation_assessment": None,
            "errors": [],
        }
        state = await self._graph.compiled.ainvoke(initial_state)
        report = ResearchReport(
            run_id=run_id,
            question=request.question,
            answer_markdown=state["report_markdown"],
            plan=state["plan"],
            sources=state["sources"],
            iterations=state["iteration"],
            gap_analysis=state["gap_analysis"],
            citation_assessment=state["citation_assessment"],
            errors=state["errors"],
        )
        await asyncio.to_thread(self._persist, report)
        return report

    async def load(self, run_id: str) -> ResearchReport | None:
        if not run_id.isalnum():
            return None
        path = self._run_directory / f"{run_id}.json"
        if not path.exists():
            return None
        raw = await asyncio.to_thread(path.read_text, encoding="utf-8")
        return ResearchReport.model_validate_json(raw)

    def _persist(self, report: ResearchReport) -> None:
        self._run_directory.mkdir(parents=True, exist_ok=True)
        path = self._run_directory / f"{report.run_id}.json"
        temporary_path = path.with_suffix(".tmp")
        temporary_path.write_text(
            json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary_path.replace(path)


def create_service(settings: Settings | None = None) -> ResearchService:
    """Build production dependencies from settings."""

    settings = settings or Settings()
    if not settings.is_configured:
        raise ConfigurationError(
            "Set DRA_OPENAI_API_KEY and DRA_TAVILY_API_KEY in .env before running research."
        )

    model = OpenAICompatibleResearchModel(
        api_key=settings.openai_api_key,
        model=settings.openai_model,
        base_url=settings.openai_base_url,
    )
    search = TavilySearchProvider(
        api_key=settings.tavily_api_key,
        timeout_seconds=settings.request_timeout_seconds,
    )
    fetcher = SafePageFetcher(
        timeout_seconds=settings.request_timeout_seconds,
        max_characters=settings.max_page_characters,
    )
    graph = DeepResearchGraph(model=model, search_provider=search, page_fetcher=fetcher)
    return ResearchService(graph, run_directory=settings.run_directory)
