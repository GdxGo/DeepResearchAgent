"""Paired real-provider study on new local dossiers. Defaults to a dry run."""

import argparse
import asyncio
import json

from deep_research_agent.field_eval import OUT, run
from deep_research_agent.holdout import repair_plan

ARCHIVE = OUT.parent / "repair-v1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--cap", type=int, default=0)
    args = parser.parse_args()
    if args.live:
        asyncio.run(run(ARCHIVE, 12, 1, args.cap, repair=True))
    else:
        print(json.dumps(repair_plan()[1], indent=2))


if __name__ == "__main__":
    main()
