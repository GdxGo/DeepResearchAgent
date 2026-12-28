"""Paired worker reliability experiment on local dossiers. Defaults to a dry run."""

import argparse
import asyncio
import json
from pathlib import Path

from deep_research_agent.field_eval import OUT, run
from deep_research_agent.field_report import audit, published
from deep_research_agent.holdout import WORKER_ARMS, worker_plan
from deep_research_agent.robustness import inspect_citations, paired_p, validate
from deep_research_agent.studio import render
from deep_research_agent.worker_recovery import diagnostics

ARCHIVE = OUT.parent / "workers-v1"


BASELINE = Path("docs/workers-v1-results.json")


def inspect(case, report, row):
    return dict(
        **inspect_citations(case, report, row),
        **diagnostics(report),
        answer_outcome=report.metrics.supervision["repair_outcome"],
    )


def check_worker(row):
    a = row["analysis"]
    if (
        not 0
        <= a["worker_recovered"]
        <= a["worker_retries"]
        <= a["worker_rejections"]
        <= a["decisions"]
        or not 0 <= a["worker_reassignments"] <= a["worker_rejections"]
        or not 0 <= a["completed"] <= a["tasks"] <= 4
        or not 0 <= a["rejected_ids"] <= a["decisions"]
        or (a["refused"] and (a["completed"] or row["passed"]))
        or (row["profile"] == "repair" and a["worker_rejections"])
        or (row["profile"] == "recovery" and a["rejected_ids"] > a["worker_rejections"])
    ):
        raise ValueError("Invalid worker metrics")


def summarize(results):
    validate(results, protocol=worker_plan)
    for row in results["rows"]:
        check_worker(row)
    groups = {}
    for arm in WORKER_ARMS:
        rows = [r for r in results["rows"] if r["profile"] == arm]
        groups[arm] = {
            key: sum(r["analysis"][key] for r in rows)
            for key in (
                "completed",
                "tasks",
                "worker_retries",
                "worker_recovered",
                "worker_rejections",
                "worker_reassignments",
                "rejected_ids",
                "decisions",
                "refused",
            )
        }
        groups[arm].update(
            covered=sum(r["all_required"] for r in rows),
            false_refusals=sum(r["all_required"] and r["analysis"]["refused"] for r in rows),
            faulty=sum(r["fault_triggered"] for r in rows),
            invalid_answers=sum(bool(r["analysis"]["unavailable_ids"]) for r in rows),
        )
    pairs = results["pairs"]
    return dict(
        groups=groups,
        exact_p=paired_p(pairs),
        improved=[p["case"] for p in pairs if p["pass_delta"] > 0],
        regressed=[p["case"] for p in pairs if p["pass_delta"] < 0],
    )


def build(baseline):
    if baseline:
        results = published(BASELINE, arms=WORKER_ARMS)
        runs = []
        if summarize(results) != results["workers"]:
            raise ValueError("Published worker metrics changed")
        dest = ARCHIVE.parent / "workers-v1-public.html"
    else:
        results, runs = audit(ARCHIVE, analyze=inspect)
        results["workers"] = summarize(results)
        (ARCHIVE / "results.json").write_text(
            json.dumps(results, indent=2) + "\n", encoding="utf8", newline="\n"
        )
        dest = ARCHIVE / "index.html"
    dest.parent.mkdir(exist_ok=True, parents=True)
    dest.write_text(render(runs, results), encoding="utf8", newline="\n")
    print(results["profiles"], results["totals"], results["workers"], dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--audit", action="store_true")
    mode.add_argument("--baseline", action="store_true")
    parser.add_argument("--cap", type=int, default=0)
    args = parser.parse_args()
    if args.baseline or args.audit:
        build(args.baseline)
    elif args.live:
        asyncio.run(run(ARCHIVE, 12, 1, args.cap, workers=True))
    else:
        print(json.dumps(worker_plan()[1], indent=2))


if __name__ == "__main__":
    main()
