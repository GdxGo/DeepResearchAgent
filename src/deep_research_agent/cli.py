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
        )
    )
    print(report.answer_markdown)
    print(f"\nRun ID: {report.run_id}")
    print(f"Sources: {len(report.sources)} | Iterations: {report.iterations}")
    return 0


def main() -> None:
    raise SystemExit(asyncio.run(_run()))


if __name__ == "__main__":
    main()
