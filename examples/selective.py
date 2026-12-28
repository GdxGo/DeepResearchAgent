"""Selective-answering evaluation. The default prints the plan without API calls."""

import argparse
import asyncio
import json

from deep_research_agent.field_eval import MODEL, OUT, run
from deep_research_agent.selective import PRO, plan

ARCHIVE = OUT.parent / "selective-v1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true")
    parser.add_argument("--judge", choices=[MODEL, PRO])
    parser.add_argument("--cap", type=int, default=0)
    args = parser.parse_args()
    if args.live:
        if not args.judge:
            parser.error("--live requires an explicit --judge")
        asyncio.run(run(ARCHIVE, 12, 2, args.cap, selective_judge=args.judge))
    else:
        print(json.dumps(plan(args.judge or PRO)[1], indent=2))


if __name__ == "__main__":
    main()
