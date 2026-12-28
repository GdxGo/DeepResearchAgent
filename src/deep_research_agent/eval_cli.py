"""Command-line entrypoint for reproducible evaluation experiments."""

import argparse
import asyncio
from pathlib import Path
from typing import get_args

from deep_research_agent.config import Settings
from deep_research_agent.evaluation import (
    EvaluationRunner,
    build_ablation_report,
    load_evaluation_cases,
    persist_ablation_report,
    persist_experiment,
)
from deep_research_agent.models import REACT_PROFILES, VERIFIED_PROFILES, ResearchProfile
from deep_research_agent.service import ConfigurationError, create_service


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a reproducible Deep Research Agent evaluation."
    )
    parser.add_argument(
        "dataset",
        nargs="?",
        type=Path,
        default=Path("data/evals/questions.jsonl"),
        help="JSONL evaluation dataset",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/evaluations"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--pass-threshold", type=float, default=0.7)
    parser.add_argument("--max-iterations", type=int, default=2)
    parser.add_argument("--max-results", type=int, default=3)
    parser.add_argument("--max-search-queries", type=int, default=6)
    parser.add_argument("--max-total-sources", type=int, default=12)
    parser.add_argument("--max-model-calls", type=int, default=8)
    parser.add_argument(
        "--max-workers",
        type=int,
        choices=range(1, 5),
        default=4,
        help="Adaptive profile: maximum parallel workers",
    )
    parser.add_argument(
        "--soft-token-budget",
        type=int,
        default=None,
        help="Adaptive profile: optional token target, including final calls",
    )
    parser.add_argument("--max-elapsed-seconds", type=int, default=240)
    parser.add_argument(
        "--profiles",
        nargs="+",
        choices=get_args(ResearchProfile),
        default=["full"],
        help="Run one profile or a controlled ablation matrix",
    )
    parser.add_argument(
        "--retrieval", choices=["prefix", "bm25", "dense", "hybrid"], default="prefix"
    )
    parser.add_argument("--knowledge-backend", choices=["direct", "mcp_stdio", "mcp_http"])
    parser.add_argument("--collection", help="Knowledge collection for dense/hybrid")
    parser.add_argument(
        "--economy", action="store_true", help="Enable for adaptive-only experiments"
    )
    parser.add_argument(
        "--max-reference-hops",
        type=int,
        choices=range(4),
        default=0,
        help="Resolve explicit document references via the search provider (default off)",
    )
    parser.add_argument(
        "--answer-repair",
        action="store_true",
        help="Use body citations and allow one verified correction",
    )
    parser.add_argument(
        "--worker-recovery",
        action="store_true",
        help="Require visible body IDs and retry rejected worker actions once",
    )
    parser.add_argument("--knowledge-only", action="store_true", help="Never search the web")
    return parser


async def _run() -> int:
    args = _parser().parse_args()
    if args.worker_recovery and not set(args.profiles) <= REACT_PROFILES:
        print("--worker-recovery requires ReAct team profiles")
        return 2
    if args.answer_repair and not set(args.profiles) <= VERIFIED_PROFILES:
        print("--answer-repair requires verified profiles")
        return 2
    if args.max_reference_hops and not set(args.profiles) <= REACT_PROFILES:
        print("--max-reference-hops requires react_team, shared_team or adaptive")
        return 2
    if args.economy and args.profiles != ["adaptive"]:
        print("--economy requires --profiles adaptive")
        return 2
    if args.soft_token_budget is not None and args.soft_token_budget < 1:
        print("Argument error: --soft-token-budget must be positive.")
        return 2
    if args.limit is not None and args.limit < 1:
        print("Argument error: --limit must be at least 1.")
        return 2
    if not 0 <= args.pass_threshold <= 1:
        print("Argument error: --pass-threshold must be between 0 and 1.")
        return 2
    if len(set(args.profiles)) != len(args.profiles):
        print("Argument error: --profiles cannot contain duplicates.")
        return 2
    if len(args.profiles) > 1 and "full" not in args.profiles:
        print("Argument error: a multi-profile comparison must include full.")
        return 2

    try:
        cases = load_evaluation_cases(args.dataset)
    except (OSError, ValueError) as exc:
        print(f"Dataset error: {exc}")
        return 2
    if args.limit is not None:
        cases = cases[: args.limit]

    settings = Settings()
    if args.knowledge_backend:
        settings.kb_backend = args.knowledge_backend
    try:
        service = create_service(settings)
    except ConfigurationError as exc:
        print(f"Configuration error: {exc}")
        return 2

    base_request_config = {
        "retrieval": args.retrieval,
        "collection": args.collection,
        "knowledge_only": args.knowledge_only,
        "max_iterations": args.max_iterations,
        "max_results_per_query": args.max_results,
        "max_search_queries": args.max_search_queries,
        "max_total_sources": args.max_total_sources,
        "max_model_calls": args.max_model_calls,
        "max_workers": args.max_workers,
        "soft_token_budget": args.soft_token_budget,
        "economy": args.economy,
        "worker_recovery": args.worker_recovery,
        "answer_repair": args.answer_repair,
        "max_reference_hops": args.max_reference_hops,
        "max_elapsed_seconds": args.max_elapsed_seconds,
    }
    runner = EvaluationRunner(service)
    model_runtime_config = {
        "knowledge_backend": settings.kb_backend,
        "max_page_characters": settings.max_page_characters,
        "snapshot_max_characters": settings.snapshot_max_characters,
        "context_window_tokens": settings.context_window_tokens,
        "context_safety_tokens": settings.context_safety_tokens,
        "reasoning_effort": settings.reasoning_effort,
        "plan_max_output_tokens": settings.plan_max_output_tokens,
        "analysis_max_output_tokens": settings.analysis_max_output_tokens,
        "report_max_output_tokens": settings.report_max_output_tokens,
        "verification_max_output_tokens": settings.verification_max_output_tokens,
        "analysis_evidence_characters": settings.analysis_evidence_characters,
        "report_evidence_characters": settings.report_evidence_characters,
        "verification_evidence_characters": (settings.verification_evidence_characters),
        "per_source_evidence_characters": (settings.per_source_evidence_characters),
    }
    reports = []
    try:
        for profile in args.profiles:
            request_config = {**base_request_config, "profile": profile}
            report = await runner.run(
                cases,
                dataset_path=args.dataset,
                request_config=request_config,
                model=settings.openai_model,
                model_base_url=settings.openai_base_url,
                model_runtime_config=model_runtime_config,
                pass_threshold=args.pass_threshold,
            )
            reports.append(report)
            json_path, html_path = persist_experiment(report, args.output_dir)

            summary = report.summary
            print(f"[{profile}] Experiment: {report.manifest.experiment_id}")
            print(
                f"Passed: {summary.passed_cases}/{summary.case_count} ({summary.success_rate:.1%})"
            )
            print(
                f"Quality proxy: {summary.mean_deterministic_quality_proxy:.3f} | "
                f"P95 latency: {summary.p95_elapsed_ms / 1000:.1f}s"
            )
            print(
                f"Usage: {summary.total_model_calls} model calls, "
                f"{summary.total_search_queries} searches, "
                f"{summary.mean_total_tokens:,.0f} mean tokens"
            )
            print(f"JSON: {json_path.absolute()}")
            print(f"HTML: {html_path.absolute()}")

    except ConfigurationError as exc:
        print(f"Configuration error: {exc}")
        return 2
    finally:
        await service.close()
    if len(reports) > 1:
        comparison = build_ablation_report(reports)
        json_path, html_path = persist_ablation_report(comparison, args.output_dir)
        print(f"Comparison: {comparison.comparison_id}")
        print(f"Comparison JSON: {json_path.absolute()}")
        print(f"Comparison HTML: {html_path.absolute()}")
    return 0


def main() -> None:
    raise SystemExit(asyncio.run(_run()))


if __name__ == "__main__":
    main()
