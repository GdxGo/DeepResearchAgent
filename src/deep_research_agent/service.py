"""Application service and dependency assembly."""

import asyncio
import json
from collections import Counter
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import aiosqlite
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from deep_research_agent.config import Settings
from deep_research_agent.context import retrieval_scope
from deep_research_agent.evidence import build_claim_evidence, link_writing
from deep_research_agent.fetcher import SafePageFetcher
from deep_research_agent.graph import DeepResearchGraph, ResearchState
from deep_research_agent.knowledge.direct import DirectKnowledgeBackend
from deep_research_agent.knowledge.reranker import PairModel
from deep_research_agent.model_gateway import (
    ModelStageLimits,
    OpenAICompatibleResearchModel,
)
from deep_research_agent.models import (
    CLAIM_EVIDENCE_METHOD,
    CitationAssessment,
    CitationIssue,
    EvidencePack,
    EvidenceSpan,
    GapAnalysis,
    ResearchPlan,
    ResearchReport,
    ResearchRequest,
    RunMetrics,
    SourceRecord,
    TokenUsage,
    TraceEvent,
)
from deep_research_agent.search import TavilySearchProvider
from deep_research_agent.snapshots import SnapshotStore


class ConfigurationError(RuntimeError):
    """Raised when credentials required for a real research run are missing."""


def checkpoint_serializer() -> JsonPlusSerializer:
    """Create the local-checkpoint serializer with an explicit project allowlist."""

    return JsonPlusSerializer(
        pickle_fallback=True,
        allowed_msgpack_modules=[
            CitationAssessment,
            CitationIssue,
            EvidencePack,
            EvidenceSpan,
            GapAnalysis,
            ResearchPlan,
            SourceRecord,
            TokenUsage,
            TraceEvent,
        ],
    )


class ResearchService:
    """Run research graphs and persist their externally useful result."""

    def __init__(
        self,
        graph: DeepResearchGraph,
        *,
        run_directory: Path,
        search_credits_per_query: int = 2,
        input_cost_per_million_tokens_usd: float = 0.0,
        output_cost_per_million_tokens_usd: float = 0.0,
        checkpoint_connection: aiosqlite.Connection | None = None,
    ) -> None:
        self._graph = graph
        self._run_directory = run_directory
        self._search_credits_per_query = search_credits_per_query
        self._input_cost_per_million_tokens_usd = input_cost_per_million_tokens_usd
        self._output_cost_per_million_tokens_usd = output_cost_per_million_tokens_usd
        self._checkpoint_connection = checkpoint_connection

    @property
    def supports_resume(self) -> bool:
        return self._checkpoint_connection is not None

    async def run(
        self,
        request: ResearchRequest,
        *,
        run_id: str | None = None,
        resume: bool = False,
        progress_callback: Callable[[str], Awaitable[None]] | None = None,
    ) -> ResearchReport:
        if (
            not request.knowledge_only
            and isinstance(self._graph, DeepResearchGraph)
            and self._graph.web_disabled
        ):
            raise ConfigurationError("Configure DRA_TAVILY_API_KEY or enable knowledge_only.")
        run_id = run_id or uuid4().hex
        started_at = datetime.now(UTC)
        config = {"configurable": {"thread_id": run_id}}
        initial_state: ResearchState = {
            "run_id": run_id,
            "started_at": started_at,
            "question": request.question,
            "profile": request.profile,
            "retrieval": request.retrieval,
            "collection": request.collection
            or (
                self._graph.default_collection
                if request.knowledge_only or request.retrieval in ("dense", "hybrid")
                else None
            ),
            "knowledge_only": request.knowledge_only,
            "index_version": None,
            "knowledge_spans": [],
            "max_iterations": request.max_iterations,
            "max_results_per_query": request.max_results_per_query,
            "max_search_queries": request.max_search_queries,
            "max_total_sources": request.max_total_sources,
            "max_model_calls": request.max_model_calls,
            "max_workers": request.max_workers,
            "soft_token_budget": request.soft_token_budget,
            "economy": request.economy,
            "worker_recovery": request.worker_recovery,
            "answer_repair": request.answer_repair,
            "max_reference_hops": request.max_reference_hops,
            "max_elapsed_seconds": request.max_elapsed_seconds,
            "iteration": 0,
            "plan": None,
            "pending_queries": [],
            "sources": [],
            "gap_analysis": None,
            "report_markdown": "",
            "citation_assessment": None,
            "errors": [],
            "model_calls_used": 0,
            "search_queries_used": 0,
            "pages_fetched": 0,
            "token_usage": TokenUsage(),
            "trace": [],
        }
        graph_input: ResearchState | None = initial_state
        if resume:
            if not self.supports_resume:
                raise RuntimeError("This service was created without durable checkpoints.")
            checkpoint = await self._graph.compiled.aget_state(config)
            if checkpoint.values:
                # Paused wall-clock time must not consume the run's active soft-time budget.
                await self._graph.compiled.aupdate_state(config, {"started_at": started_at})
                graph_input = None

        with retrieval_scope():
            if progress_callback is None:
                if self.supports_resume:
                    state = await self._graph.compiled.ainvoke(
                        graph_input,
                        config=config,
                        durability="sync",
                    )
                else:
                    state = await self._graph.compiled.ainvoke(graph_input)
            else:
                async for update in self._graph.compiled.astream(
                    graph_input,
                    config=config,
                    stream_mode="updates",
                    durability="sync",
                ):
                    for node_name in update:
                        await progress_callback(node_name)
                snapshot = await self._graph.compiled.aget_state(config)
                state = snapshot.values

        elapsed_ms = round((datetime.now(UTC) - started_at).total_seconds() * 1000)
        token_usage = state["token_usage"]
        estimated_cost = self._estimate_model_cost(token_usage)
        sources = state["sources"]
        fetch_counts = Counter(s.fetch_status for s in sources if s.fetch_status != "knowledge")
        kb_events = [e for e in state["trace"] if e.operation in ("bind_index", "knowledge_search")]
        availability = Counter(s.availability for s in sources)
        mcp = [call for e in state["trace"] for call in e.retrieval_details.get("mcp_calls", [])]
        board = state.get("team_memory")
        collaboration = {}
        if board is not None:
            messages = board.get("messages", [])
            collaboration = {
                "messages": len(messages),
                "deliveries": sum(len(m["delivered"]) for m in messages),
                "findings": len(board.get("findings", {})),
                "conflicts": len(board.get("conflicts", [])),
                "reopened": sum(
                    len(e.retrieval_details["reopened"])
                    for e in state["trace"]
                    if e.operation == "team_sync"
                ),
            }
        supervision = {}
        if request.profile == "adaptive":
            decisions = [
                e.retrieval_details for e in state["trace"] if e.operation == "adaptive_route"
            ]
            missing_usage = sum(
                e.category == "model" and e.usage.total_tokens == 0 for e in state["trace"]
            )
            supervision = dict(
                economy=request.economy,
                deferred_queries=sum(d.get("deferred", 0) for d in decisions),
                prefix_reuses=sum(
                    e.retrieval_details.get("prefix_reused", False) for e in state["trace"]
                ),
                missing_usage_calls=missing_usage,
                routes=[d["route"] for d in decisions],
                worker_widths=[d["workers"] for d in decisions],
                worker_calls=sum(
                    e.operation == "react_decide" and e.category == "model" for e in state["trace"]
                ),
                soft_token_budget=request.soft_token_budget,
                token_target_exceeded=(
                    token_usage.total_tokens > request.soft_token_budget
                    if request.soft_token_budget is not None and not missing_usage
                    else None
                ),
            )
        if request.worker_recovery:
            from deep_research_agent.worker_recovery import counts

            supervision["worker_recovery"] = True
            collaboration.update(counts(state["trace"]))
        if request.answer_repair:
            outcomes = [
                e.retrieval_details["outcome"]
                for e in state["trace"]
                if e.operation == "answer_repair"
            ]
            supervision.update(
                answer_repair=True, repair_outcome=outcomes[-1] if outcomes else "not_needed"
            )
        if request.max_reference_hops:
            paths = [e.retrieval_details for e in state["trace"] if e.operation == "reference_path"]
            collaboration.update(
                catalog_enabled=int(self._graph.reference_catalog is not None),
                reference_lookups=sum(p["reason"] == "lookup" for p in paths),
                reference_resolved=sum(p["reason"] == "resolved" for p in paths),
                reference_cycles=sum(p["reason"] == "cycle" for p in paths),
                reference_fallbacks=sum(
                    p["reason"] == "resolved" and p["alternative"] for p in paths
                ),
                reference_stops=sum(p["reason"] not in ("lookup", "resolved") for p in paths),
            )
        metrics = RunMetrics(
            supervision=supervision,
            collaboration=collaboration,
            mcp_calls=len(mcp),
            mcp_retries=sum(c.get("retry_count", 0) for c in mcp),
            mcp_failures=sum(c["status"] != "success" for c in mcp),
            mcp_duration_ms=round(sum(c["duration_ms"] for c in mcp), 2),
            fetch_counts=dict(fetch_counts),
            availability_counts=dict(availability),
            knowledge_queries=sum(len(e.retrieval_details.get("queries", [])) for e in kb_events),
            knowledge_fallbacks=sum(e.status == "error" for e in kb_events),
            knowledge_sources=len(sources) - sum(fetch_counts.values()),
            fetch_success_rate=state["pages_fetched"] / max(1, sum(fetch_counts.values())),
            body_rate=availability["body"] / max(1, len(sources)),
            elapsed_ms=elapsed_ms,
            model_calls=state["model_calls_used"],
            search_queries=state["search_queries_used"],
            search_credits=state["search_queries_used"] * self._search_credits_per_query,
            pages_fetched=state["pages_fetched"],
            sources_collected=len(state["sources"]),
            token_usage=token_usage,
            estimated_model_cost_usd=estimated_cost,
            evidence_context_characters=sum(
                event.evidence_context_characters for event in state["trace"]
            ),
            output_token_limit_total=sum(
                event.output_token_limit for event in state["trace"] if event.category == "model"
            ),
            output_token_budget_adherence=all(
                event.output_token_limit == 0
                or event.usage.output_tokens <= event.output_token_limit
                for event in state["trace"]
                if event.category == "model"
            ),
        )
        sequence = state.get("writing_sequence")
        writing = next(
            (
                e.evidence
                for e in state["trace"]
                if e.sequence == sequence
                and e.operation == "write_report"
                and e.status == "success"
            ),
            None,
        )
        claim_evidence, claim_evidence_summary = await asyncio.to_thread(
            link_writing,
            state["report_markdown"],
            sources,
            state["citation_assessment"],
            writing,
            self._graph.snapshot_store,
        )
        warnings = list(
            dict.fromkeys(
                w for event in state["trace"] if event.evidence for w in event.evidence.warnings
            )
        )
        report = ResearchReport(
            run_id=run_id,
            question=request.question,
            profile=request.profile,
            retrieval=state.get("retrieval", "prefix"),
            writing_sequence=sequence,
            collection=state.get("collection"),
            index_version=state.get("index_version"),
            knowledge_only=state.get("knowledge_only", False),
            answer_markdown=state["report_markdown"],
            plan=state["plan"],
            sources=state["sources"],
            iterations=state["iteration"],
            gap_analysis=state["gap_analysis"],
            team_memory=state.get("team_memory"),
            citation_assessment=state["citation_assessment"],
            errors=[*state["errors"], *warnings],
            metrics=metrics,
            trace=state["trace"],
            claim_evidence=claim_evidence,
            claim_evidence_summary=claim_evidence_summary,
            claim_evidence_method=CLAIM_EVIDENCE_METHOD,
        )
        await asyncio.to_thread(self._persist, report)
        return report

    async def close(self) -> None:
        """Close the knowledge adapter and optional SQLite checkpoint connection."""

        if getattr(self._graph, "knowledge", None) is not None:
            await self._graph.knowledge.close()
        if self._checkpoint_connection is not None:
            await self._checkpoint_connection.close()
            self._checkpoint_connection = None

    async def load(self, run_id: str) -> ResearchReport | None:
        if not run_id.isalnum():
            return None
        path = self._run_directory / f"{run_id}.json"
        if not path.exists():
            return None
        raw = await asyncio.to_thread(path.read_text, encoding="utf-8")
        report = ResearchReport.model_validate_json(raw)
        if report.claim_evidence_method != CLAIM_EVIDENCE_METHOD:
            records, summary = build_claim_evidence(
                report.answer_markdown,
                report.sources,
                report.citation_assessment,
                writing=next(
                    (e.evidence for e in report.trace if e.sequence == report.writing_sequence),
                    None,
                ),
            )
            report.claim_evidence = records
            report.claim_evidence_summary = summary
            report.claim_evidence_method = CLAIM_EVIDENCE_METHOD
        return report

    def _estimate_model_cost(self, usage: TokenUsage) -> float | None:
        if (
            self._input_cost_per_million_tokens_usd == 0
            and self._output_cost_per_million_tokens_usd == 0
        ):
            return None
        cost = (
            usage.input_tokens * self._input_cost_per_million_tokens_usd
            + usage.output_tokens * self._output_cost_per_million_tokens_usd
        ) / 1_000_000
        return round(cost, 8)

    def _persist(self, report: ResearchReport) -> None:
        self._run_directory.mkdir(parents=True, exist_ok=True)
        path = self._run_directory / f"{report.run_id}.json"
        temporary_path = path.with_suffix(".tmp")
        temporary_path.write_text(
            json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary_path.replace(path)


def knowledge_resources(settings: Settings):
    if settings.kb_backend in ("mcp_stdio", "mcp_http"):
        from deep_research_agent.mcp_integration.backend import MCPKnowledgeBackend
        from deep_research_agent.mcp_integration.client import KnowledgeClient

        store = SnapshotStore(settings.mcp_cache_dir)
        return MCPKnowledgeBackend(KnowledgeClient(settings), store), store
    if settings.kb_password.get_secret_value():
        backend = DirectKnowledgeBackend.from_settings(settings)
        return backend, backend.store
    return None, SnapshotStore(settings.snapshot_directory)


def create_service(
    settings: Settings | None = None,
    *,
    enable_checkpoints: bool = False,
) -> ResearchService:
    """Build production dependencies from settings."""

    settings = settings or Settings()
    if not settings.openai_api_key:
        raise ConfigurationError("Set DRA_OPENAI_API_KEY before running research.")

    model = OpenAICompatibleResearchModel(
        api_key=settings.openai_api_key,
        model=settings.openai_model,
        base_url=settings.openai_base_url,
        stage_limits=ModelStageLimits(
            context_window_tokens=settings.context_window_tokens,
            safety_tokens=settings.context_safety_tokens,
            plan_output_tokens=settings.plan_max_output_tokens,
            analysis_output_tokens=settings.analysis_max_output_tokens,
            report_output_tokens=settings.report_max_output_tokens,
            verification_output_tokens=settings.verification_max_output_tokens,
            analysis_evidence_characters=settings.analysis_evidence_characters,
            report_evidence_characters=settings.report_evidence_characters,
            verification_evidence_characters=(settings.verification_evidence_characters),
            per_source_characters=settings.per_source_evidence_characters,
            reasoning_effort=settings.reasoning_effort,
        ),
    )
    search = TavilySearchProvider(
        api_key=settings.tavily_api_key,
        timeout_seconds=settings.request_timeout_seconds,
    )
    fetcher = SafePageFetcher(
        timeout_seconds=settings.request_timeout_seconds,
        max_characters=settings.snapshot_max_characters,
    )
    checkpoint_connection: aiosqlite.Connection | None = None
    checkpointer: AsyncSqliteSaver | None = None
    if enable_checkpoints:
        settings.checkpoint_database.parent.mkdir(parents=True, exist_ok=True)
        checkpoint_connection = aiosqlite.connect(str(settings.checkpoint_database))
        checkpointer = AsyncSqliteSaver(
            checkpoint_connection,
            serde=checkpoint_serializer(),
        )
    backend, snapshots = knowledge_resources(settings)
    graph = DeepResearchGraph(
        model=model,
        default_collection=settings.kb_collection,
        reranker=PairModel(settings.reranker_dir) if settings.reranker_dir else None,
        nli=PairModel(settings.nli_dir) if settings.nli_dir else None,
        knowledge=backend,
        search_provider=search if settings.tavily_api_key else None,
        page_fetcher=fetcher,
        prefix_limit=settings.max_page_characters,
        snapshot_store=snapshots,
        checkpointer=checkpointer,
    )
    return ResearchService(
        graph,
        run_directory=settings.run_directory,
        search_credits_per_query=settings.search_credits_per_query,
        input_cost_per_million_tokens_usd=(settings.input_cost_per_million_tokens_usd),
        output_cost_per_million_tokens_usd=(settings.output_cost_per_million_tokens_usd),
        checkpoint_connection=checkpoint_connection,
    )
