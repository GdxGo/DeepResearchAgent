"""Inspect or launch the paired field challenge. No API use unless explicitly enabled."""

import argparse
import asyncio
import json

from deep_research_agent.field_eval import OUT, run
from deep_research_agent.holdout import plan

ARCHIVE = OUT.parent / "holdout-v1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--cap", type=int, default=0)
    args = parser.parse_args()
    if args.live:
        asyncio.run(run(ARCHIVE, 12, 1, args.cap, challenge=True))
    else:
        print(json.dumps(plan()[1], indent=2))


if __name__ == "__main__":
    main()
