"""Run the full retrieval stress matrix offline and compare against a compact baseline."""

import argparse
import asyncio
import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from deep_research_agent.engineering_bench import BUDGET, execute, load
from scripts.build_stress_set import DATA, cases

BASELINE = Path("docs/stress-v1-results.json")
OUT = Path("data/evaluations/stress-v1")
PROFILES = ("full", "shared_team", "adaptive")


async def measure(directory, rows, profile, cap):
    budget = dict(BUDGET, max_model_calls=cap)
    records = [await execute(row, profile, directory, budget) for row in rows]
    if not all(r.hard_budget_adherence for r in records):
        raise ValueError("Hard budget exceeded")
    errors = Counter(r.failure_reasons[0] for r in records if not r.passed)
    return dict(
        passed=sum(r.passed for r in records),
        calls=sum(r.model_calls for r in records),
        searches=sum(r.search_queries for r in records),
        by_category=dict(Counter(r.category for r in records if r.passed)),
        failures=dict(errors),
        # The ordered match vector allows paired checks even if totals stay equal.
        outcomes="".join("1" if r.passed else "0" for r in records),
    )


async def run(directory):
    rows = load(DATA)
    if rows != list(cases()):
        raise ValueError("Frozen stress set differs from local probe results")
    matrix = {}
    for cap in (6, 12):
        for profile in PROFILES:
            scores = await measure(directory, rows, profile, cap)
            print(profile, cap, scores["passed"], scores["failures"], flush=True)
            matrix[f"{profile}-{cap}"] = scores
    return dict(
        dataset_sha256=hashlib.sha256(DATA.read_bytes()).hexdigest(),
        groups=len({r["group"] for r in rows}),
        cases=len(rows),
        profiles=matrix,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        summary = asyncio.run(run(Path(tmp)))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf8", newline="\n"
    )
    if args.check and summary != json.loads(BASELINE.read_bytes()):
        raise SystemExit("Stress regression: inspect data/evaluations/stress-v1/results.json")


if __name__ == "__main__":
    main()
