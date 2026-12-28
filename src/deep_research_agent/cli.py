"""Command-line entrypoint for one-off research runs."""

import argparse
import asyncio
from typing import get_args

from deep_research_agent.config import Settings
from deep_research_agent.models import (
    REACT_PROFILES,
    VERIFIED_PROFILES,
    ResearchProfile,
    ResearchRequest,
)
from deep_research_agent.service import ConfigurationError, create_service


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run an evidence-first research task.")
    parser.add_argument("question", help="Open-ended question to research")
    parser.add_argument("--max-iterations", type=int, default=3)
    parser.add_argument("--max-results", type=int, default=4)
    parser.add_argument("--max-search-queries", type=int, default=16)
    parser.add_argument("--max-total-sources", type=int, default=24)
    parser.add_argument("--max-model-calls", type=int, default=12)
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
    parser.add_argument("--max-elapsed-seconds", type=int, default=300)
    parser.add_argument(
        "--profile",
        choices=get_args(ResearchProfile),
        default="full",
    )
    parser.add_argument(
        "--retrieval", choices=["prefix", "bm25", "dense", "hybrid"], default="prefix"
    )
    parser.add_argument("--knowledge-backend", choices=["direct", "mcp_stdio", "mcp_http"])
    parser.add_argument("--collection", help="Knowledge collection for dense/hybrid")
    parser.add_argument(
        "--economy", action="store_true", help="Adaptive staged search and shared worker context"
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
    if args.worker_recovery and args.profile not in REACT_PROFILES:
        print("--worker-recovery requires ReAct team profiles")
        return 2
    if args.answer_repair and args.profile not in VERIFIED_PROFILES:
        print("--answer-repair requires verified profiles")
        return 2
    if args.max_reference_hops and args.profile not in REACT_PROFILES:
        print("--max-reference-hops requires react_team, shared_team or adaptive")
        return 2
    if args.economy and args.profile != "adaptive":
        print("--economy requires --profile adaptive")
        return 2
    try:
        settings = Settings()
        if args.knowledge_backend:
            settings.kb_backend = args.knowledge_backend
        service = create_service(settings)
    except ConfigurationError as exc:
        print(f"Configuration error: {exc}")
        return 2

    try:
        report = await service.run(
            ResearchRequest(
                question=args.question,
                max_iterations=args.max_iterations,
                max_results_per_query=args.max_results,
                max_search_queries=args.max_search_queries,
                max_total_sources=args.max_total_sources,
                max_model_calls=args.max_model_calls,
                max_workers=args.max_workers,
                soft_token_budget=args.soft_token_budget,
                economy=args.economy,
                worker_recovery=args.worker_recovery,
                answer_repair=args.answer_repair,
                max_reference_hops=args.max_reference_hops,
                max_elapsed_seconds=args.max_elapsed_seconds,
                profile=args.profile,
                retrieval=args.retrieval,
                collection=args.collection,
                knowledge_only=args.knowledge_only,
            )
        )
    except ConfigurationError as exc:
        print(f"Configuration error: {exc}")
        return 2
    finally:
        await service.close()
    if report.metrics.supervision:
        info = report.metrics.supervision
        print("Supervisor:", " -> ".join(info["routes"]), "| Worker calls:", info["worker_calls"])
        if info.get("economy"):
            print(
                "Deferred seed queries:",
                info["deferred_queries"],
                "| Reused prefix renders:",
                info["prefix_reuses"],
            )
        if info["token_target_exceeded"]:
            print("Warning: reported token usage exceeded the soft target.")
        if info["missing_usage_calls"]:
            print("Warning: model usage metadata was incomplete.")
    if not report.citation_assessment.valid:
        print("警告：报告未通过引用核验，请在采信结论前核对原文。")
    print(report.answer_markdown)
    print(f"\nRun ID: {report.run_id}")
    print(f"Sources: {len(report.sources)} | Iterations: {report.iterations}")
    print(f"Profile: {report.profile}")
    if report.collection:
        actual = next(
            (
                e.evidence.strategy
                for e in report.trace
                if e.sequence == report.writing_sequence and e.evidence
            ),
            "none",
        )
        print(f"Backend: {settings.kb_backend}")
        print(f"Retrieval: {report.retrieval} -> {actual} | Collection: {report.collection}")
        print(f"Index: {report.index_version or 'unavailable'}")
        print(
            f"Local queries: {report.metrics.knowledge_queries} | "
            f"Knowledge sources: {report.metrics.knowledge_sources} | "
            f"Fallbacks: {report.metrics.knowledge_fallbacks}"
        )
        for event in report.trace:
            if event.operation in ("bind_index", "knowledge_search") and event.error_type:
                print(f"Warning: {event.operation} ({event.error_type})")
    print(
        "Usage: "
        f"{report.metrics.model_calls} model calls, "
        f"{report.metrics.search_queries} searches, "
        f"{report.metrics.token_usage.total_tokens} tokens"
    )
    return 0


def main() -> None:
    raise SystemExit(asyncio.run(_run()))


if __name__ == "__main__":
    main()
