"""Command-line entrypoint for one-off research runs."""

import argparse
import asyncio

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
        choices=["full", "no_verification", "one_shot"],
        default="full",
    )
    parser.add_argument("--retrieval", choices=["prefix", "bm25"], default="prefix")
    return parser


async def _run() -> int:
    args = _parser().parse_args()
    try:
        service = create_service()
    except ConfigurationError as exc:
        print(f"Configuration error: {exc}")
        return 2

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
        )
    )
    print(report.answer_markdown)
    print(f"\nRun ID: {report.run_id}")
    print(f"Sources: {len(report.sources)} | Iterations: {report.iterations}")
    print(f"Profile: {report.profile}")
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
