"""Command-line entrypoint for one-off research runs."""

import argparse
import asyncio

from deep_research_agent.config import Settings
from deep_research_agent.models import ResearchRequest
from deep_research_agent.service import ConfigurationError, create_service


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run an evidence-first research task.")
    parser.add_argument("question", help="Open-ended question to research")
    parser.add_argument("--max-iterations", type=int, default=3)
    parser.add_argument("--max-results", type=int, default=4)
    parser.add_argument("--max-search-queries", type=int, default=16)
    parser.add_argument("--max-total-sources", type=int, default=24)
    parser.add_argument("--max-model-calls", type=int, default=12)
    parser.add_argument("--max-elapsed-seconds", type=int, default=300)
    parser.add_argument(
        "--profile",
        choices=["full", "multi_agent", "react_team", "shared_team", "no_verification", "one_shot"],
        default="full",
    )
    parser.add_argument(
        "--retrieval", choices=["prefix", "bm25", "dense", "hybrid"], default="prefix"
    )
    parser.add_argument("--knowledge-backend", choices=["direct", "mcp_stdio", "mcp_http"])
    parser.add_argument("--collection", help="Knowledge collection for dense/hybrid")
    parser.add_argument("--knowledge-only", action="store_true", help="Never search the web")
    return parser


async def _run() -> int:
    args = _parser().parse_args()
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
