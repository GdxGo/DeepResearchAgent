"""Paired real-provider study on new local dossiers. Defaults to a dry run."""

import argparse
import asyncio
import json
from collections import Counter
from pathlib import Path

from deep_research_agent.field_eval import OUT, run
from deep_research_agent.field_report import audit, published
from deep_research_agent.holdout import REPAIR_ARMS, repair_plan
from deep_research_agent.robustness import inspect_citations, paired_p, validate
from deep_research_agent.studio import render

ARCHIVE = OUT.parent / "repair-v1"


BASELINE = Path("docs/repair-v1-results.json")


def inspect(case, report, row):
    events = [e.retrieval_details for e in report.trace if e.operation == "answer_repair"]
    if len(events) > 1:
        raise ValueError("Multiple answer revisions")
    decision = events[0] if events else {}
    outcome = report.metrics.supervision.get("repair_outcome", "off")
    if decision.get("outcome", "not_needed" if row["profile"] == "repair" else "off") != outcome:
        raise ValueError("Repair decision missing")
    return dict(
        **inspect_citations(case, report, row),
        outcome=outcome,
        before=decision.get("before"),
        after=decision.get("after"),
        blocked=decision.get("blocked", []),
        writes=sum(e.operation == "write_report" and e.category == "model" for e in report.trace),
    )


def check_decision(row):
    info = row["analysis"]
    status = info["outcome"]
    if (
        status not in ("accepted", "rejected", "budget", "not_needed", "off")
        or (info["writes"] == 0 and (row["verified"] or row["passed"]))
        or (status in ("accepted", "rejected") and info["writes"] < 2)
        or (row["profile"] == "catalog") != (status == "off")
        or (
            status == "accepted"
            and (not row["verified"] or info["after"] != 0 or info["unavailable_ids"])
        )
        or (status in ("budget", "rejected") and row["verified"])
        or (status in ("budget", "rejected", "accepted") and not info["before"])
        or (
            status in ("off", "not_needed")
            and (info["before"] is not None or info["after"] is not None or info["blocked"])
        )
    ):
        raise ValueError("Inconsistent answer decision")


def summarize(results):
    validate(results, protocol=repair_plan)
    for row in results["rows"]:
        check_decision(row)
    groups = {}
    for arm in REPAIR_ARMS:
        rows = [r for r in results["rows"] if r["profile"] == arm]
        groups[arm] = dict(
            triggered=sum(r["fault_triggered"] for r in rows),
            no_writing=sum(r["analysis"]["writes"] == 0 for r in rows),
            collected=sum(r["all_required"] for r in rows),
            unavailable=sum(bool(r["analysis"]["unavailable_ids"]) for r in rows),
            first_pass=sum(r["passed"] and r["analysis"]["writes"] == 1 for r in rows),
            revision_pass=sum(r["passed"] and r["analysis"]["outcome"] == "accepted" for r in rows),
            outcomes=dict(Counter(r["analysis"]["outcome"] for r in rows)),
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
        results = published(BASELINE, arms=REPAIR_ARMS)
        runs = []
        if summarize(results) != results["repair"]:
            raise ValueError("Published correction results changed")
        dest = ARCHIVE.parent / "repair-v1-public.html"
    else:
        results, runs = audit(ARCHIVE, analyze=inspect)
        results["repair"] = summarize(results)
        (ARCHIVE / "results.json").write_text(
            json.dumps(results, indent=2) + "\n", encoding="utf8", newline="\n"
        )
        dest = ARCHIVE / "index.html"
    dest.parent.mkdir(exist_ok=True, parents=True)
    dest.write_text(render(runs, results), encoding="utf8", newline="\n")
    print(results["profiles"], results["totals"], results["repair"], dest)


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
        asyncio.run(run(ARCHIVE, 12, 1, args.cap, repair=True))
    else:
        print(json.dumps(repair_plan()[1], indent=2))


if __name__ == "__main__":
    main()
