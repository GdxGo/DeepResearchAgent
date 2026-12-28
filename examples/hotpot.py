"""The default plan never calls a model. --live needs a distinct paid budget."""

import argparse
import asyncio
import json
from pathlib import Path

from deep_research_agent import hotpot as h
from deep_research_agent.config import Settings

PLAN = Path("data/benchmarks/hotpot-v1.json")
LOCAL = h.ROOT / "live"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--cap", type=int, default=0)
    args = parser.parse_args()
    spec = json.loads(PLAN.read_bytes())
    if not args.live:
        print(spec)
        return
    rows = h.dataset()
    if h.protocol(rows) != spec or args.cap != h.LIMIT:
        raise ValueError("requires frozen protocol and exact cap")
    s = Settings()
    if (
        not s.openai_api_key
        or s.openai_model != h.MODEL
        or (s.openai_base_url or "").rstrip("/") != h.URL
    ):
        raise ValueError("unexpected endpoint or model")
    asyncio.run(h.run(rows, LOCAL, args.cap, s.openai_api_key))


if __name__ == "__main__":
    main()
