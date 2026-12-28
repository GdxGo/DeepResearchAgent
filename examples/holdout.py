"""Inspect or launch the paired field challenge. No API use unless explicitly enabled."""

import argparse
import asyncio
import json
from pathlib import Path

from deep_research_agent.field_eval import OUT, run
from deep_research_agent.field_report import audit, published
from deep_research_agent.holdout import ARMS, plan
from deep_research_agent.robustness import inspect_citations, summarize, sweep
from deep_research_agent.studio import render

ARCHIVE = OUT.parent / "holdout-v1"


BASELINE = Path("docs/holdout-v1-results.json")


def build(baseline):
    if baseline:
        results = published(BASELINE, arms=ARMS)
        runs = []
        page = ARCHIVE.parent / "holdout-v1-public.html"
    else:
        results, runs = audit(ARCHIVE, analyze=inspect_citations)
        page = ARCHIVE / "index.html"
    checks = dict(**summarize(results), sweep=asyncio.run(sweep()))
    if baseline and checks != results["robustness"]:
        raise ValueError("Published findings or retrieval curve changed")
    page.parent.mkdir(exist_ok=True, parents=True)
    if not baseline:
        results["robustness"] = checks
        (ARCHIVE / "results.json").write_text(
            json.dumps(results, indent=2) + "\n", encoding="utf8", newline="\n"
        )
    page.write_text(render(runs, results), encoding="utf8", newline="\n")
    print(results["profiles"])
    print(results["totals"])
    print(page)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true")
    mode.add_argument(
        "--baseline",
        action="store_true",
        help="Check published statistics and run offline retrieval",
    )
    mode.add_argument(
        "--audit", action="store_true", help="Audit the original archive without any API requests"
    )
    parser.add_argument("--cap", type=int, default=0)
    args = parser.parse_args()
    if args.baseline or args.audit:
        build(args.baseline)
    elif args.live:
        asyncio.run(run(ARCHIVE, 12, 1, args.cap, challenge=True))
    else:
        print(json.dumps(plan()[1], indent=2))


if __name__ == "__main__":
    main()
