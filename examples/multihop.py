"""Recheck the frozen benchmark with opt-in reference resolution. No live providers."""

import argparse
import asyncio
import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from deep_research_agent.engineering_bench import BUDGET, execute, load
from deep_research_agent.models import ResearchReport
from deep_research_agent.studio import project, render
from scripts.build_stress_set import DATA

BASELINE = Path("docs/stress-v1-results.json")
EXPECTED = Path("docs/multihop-results.json")
OUT = Path("data/evaluations/multihop")


def compare(rows, records, baseline):
    before = baseline["outcomes"]
    recovered = []
    lost = []
    totals = Counter()
    outcomes = ""
    for row, r, previous in zip(rows, records, before, strict=True):
        if r.case_id != row["id"] or previous not in "01" or not r.hard_budget_adherence:
            raise ValueError("Case or budget mismatch")
        if r.passed and previous == "0":
            recovered.append(row["id"])
        elif not r.passed and previous == "1":
            lost.append(row["id"])
        totals.update({k: v for k, v in r.collaboration.items() if k.startswith("reference_")})
        outcomes += "1" if r.passed else "0"
    if before.count("1") != baseline["passed"]:
        raise ValueError("Inconsistent reference baseline")
    summary = dict(
        before=baseline["passed"],
        after=outcomes.count("1"),
        calls_before=baseline["calls"],
        calls=sum(r.model_calls for r in records),
        searches_before=baseline["searches"],
        searches=sum(r.search_queries for r in records),
        recovered=recovered,
        regressed=lost,
        outcomes=outcomes,
        by_category=dict(Counter(r.category for r in records if r.passed)),
        **totals,
    )
    return summary


async def measure(directory):
    previous = json.loads(await asyncio.to_thread(BASELINE.read_bytes))
    rows = load(DATA)
    digest = hashlib.sha256(await asyncio.to_thread(DATA.read_bytes)).hexdigest()
    if previous["dataset_sha256"] != digest or len(rows) != previous["cases"]:
        raise ValueError("Frozen data changed")
    matrix = {}
    for cap in (6, 12):
        for arm in ("adaptive", "shared_team"):
            budget = dict(BUDGET, max_model_calls=cap, max_reference_hops=2)
            results = [await execute(row, arm, directory, budget) for row in rows]
            name = f"{arm}-{cap}"
            scores = compare(rows, results, previous["profiles"][name])
            matrix[name] = scores
            print(
                name,
                scores["before"],
                scores["after"],
                "regressed",
                len(scores["regressed"]),
                flush=True,
            )
    return dict(policy="multihop", dataset_sha256=digest, cases=len(rows), hops=2, profiles=matrix)


def fallback_case():
    # A primary route loops to the original record. The alternate holds the result.
    row = next(r for r in load(DATA) if r["category"] == "indirect")
    group = row["group"]
    key, index, appendix = [group + "-" + part for part in ("a", "index", "appendix")]
    pages = {
        key: f"See [{index}] or [{appendix}]",
        index: f"See [{key}]",
        appendix: row["pages"][index],
    }
    return dict(row, id="fallback", pages=pages, gold=[appendix])


async def examples(directory):
    rows = {r["category"]: r for r in load(DATA)[:6]}
    examples = [
        ("连续索引 · 原始策略", rows["chain"], 0),
        ("连续索引 · 两跳追踪", rows["chain"], 2),
        ("循环中止 · 证据不足", rows["cycle"], 2),
        ("首选路径循环 · 切换备用路径", fallback_case(), 2),
        ("双分支 · 并行追踪", rows["branches"], 2),
    ]
    runs = []
    for title, row, depth in examples:
        record = await execute(
            row, "adaptive", directory, dict(BUDGET, max_model_calls=6, max_reference_hops=depth)
        )
        report = ResearchReport.model_validate_json(
            (directory / "runs" / f"{record.run_id}.json").read_bytes()
        )
        if not record.hard_budget_adherence or record.passed != bool(depth):
            raise ValueError("Unexpected demo outcome")
        runs.append(
            dict(
                **project(report, title),
                case=row["id"],
                passed=record.passed,
                failure=", ".join(record.failure_reasons),
            )
        )
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument(
        "--check", action="store_true", help="Rerun the matrix and verify published data"
    )
    options.add_argument(
        "--demo", action="store_true", help="Use published counts and replay five cases"
    )
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        runs = asyncio.run(examples(directory))
        results = (
            json.loads(EXPECTED.read_bytes()) if args.demo else asyncio.run(measure(directory))
        )
    OUT.mkdir(parents=True, exist_ok=True)
    if not args.demo:
        (OUT / "results.json").write_text(
            json.dumps(results, indent=2) + "\n", encoding="utf8", newline="\n"
        )
    if args.check and results != json.loads(EXPECTED.read_bytes()):
        raise SystemExit("Multihop results differ from the baseline")
    if any(r["regressed"] for r in results["profiles"].values()):
        raise SystemExit("Previously passing cases regressed")
    page = OUT / "index.html"
    page.write_text(render(runs, results, demo=True), encoding="utf8", newline="\n")
    print(page)


if __name__ == "__main__":
    main()
