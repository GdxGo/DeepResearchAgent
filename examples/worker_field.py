"""Paired worker reliability experiment on local dossiers. Defaults to a dry run."""

import argparse
import asyncio
import json

from deep_research_agent.field_eval import OUT, run
from deep_research_agent.holdout import worker_plan

ARCHIVE = OUT.parent / "workers-v1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true")
    parser.add_argument("--cap", type=int, default=0)
    args = parser.parse_args()
    if args.live:
        asyncio.run(run(ARCHIVE, 12, 1, args.cap, workers=True))
    else:
        print(json.dumps(worker_plan()[1], indent=2))


if __name__ == "__main__":
    main()
