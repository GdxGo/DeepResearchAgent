"""The default plan never calls a model. --live needs a distinct paid budget."""

import argparse
import asyncio
import json
from pathlib import Path

from deep_research_agent import hotpot as h
from deep_research_agent import hotpot_report as rep
from deep_research_agent.config import Settings

PLAN = Path("data/benchmarks/hotpot-v1.json")
LOCAL = h.ROOT / "live"


BASELINE = Path("docs/hotpot-v1-results.json")


def verify(spec, result):
    rows = result["rows"]
    if result["protocol"] != spec or result["summary"] != rep.summarize(spec, rows):
        raise ValueError("inconsistent published results")
    for i in range(0, len(rows), 3):
        block = rows[i : i + 3]
        for row in block:
            rep.validate_trace(row)
            if row["required"] != block[0]["required"] or row["pages"][:2] != block[0]["pages"][:2]:
                raise ValueError("different contexts for same question")


def build(spec, baseline):
    private = None
    if baseline:
        result = json.loads(BASELINE.read_bytes())
        dest = h.ROOT / "index.html"
    else:
        cases = h.dataset()
        result = rep.audit(cases, LOCAL)
        private = {
            r["id"]: dict(
                question=r["question"], gold=r["answer"], titles=r["context"]["title"], answers={}
            )
            for r in cases
        }
        for row, trial in zip(result["rows"], rep.entries(LOCAL / "trials.jsonl"), strict=True):
            private[row["id"]]["answers"][row["arm"]] = trial["answer"]
        dest = LOCAL / "index.html"
    verify(spec, result)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not baseline:
        (LOCAL / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    payload = json.dumps(dict(**result, details=private), separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    dest.write_text(template.replace("__DATA__", payload), encoding="utf8")
    print(result["summary"], dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--audit", action="store_true")
    mode.add_argument("--baseline", action="store_true")
    parser.add_argument("--cap", type=int, default=0)
    args = parser.parse_args()
    spec = json.loads(PLAN.read_bytes())
    if args.audit or args.baseline:
        build(spec, args.baseline)
        return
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
