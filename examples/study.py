"""Rebuild the economy study from a completed archive or published data, always offline."""

import argparse
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from deep_research_agent.field_eval import ECONOMY_PAIR, OUT, plan
from deep_research_agent.field_report import audit, published
from deep_research_agent.studio import render
from deep_research_agent.study import analyze
from examples.economy_replay import ablate, inputs, simulate

ARCHIVE = OUT.parent / "field-v4"
BASELINE = Path("docs/field-v4-results.json")


def probes(case, original):
    """Perturb one field at a time. These are rule checks, never model scores."""
    original = original.model_copy(deep=True)
    original.answer_markdown = " ".join(f"[{s.id}]" for s in original.sources)
    clean = dict(
        facts=[True] * len(case.facts),
        grounded=True,
        citations=True,
        passed=True,
        research=dict(tokens=0),
    )
    if analyze(case, original, clean)["signals"]:
        raise ValueError("Expected a clean probe fixture")
    checks = []
    for fault in (
        "plan_overlap",
        "missing_source",
        "duplicate",
        "handoff",
        "unsupported",
        "citation_gap",
        "budget",
    ):
        report = original.model_copy(deep=True)
        row = dict(clean, passed=False)
        searches = [e for e in report.trace if e.operation == "web_search"]
        action = next(e for e in report.trace if e.operation == "react_action")
        if fault == "plan_overlap":
            report.plan.subquestions[1] = report.plan.subquestions[0].upper()
        elif fault == "missing_source":
            report.sources = [
                s for s in report.sources if str(s.url).rsplit("/", 1)[-1] != case.required[0]
            ]
        elif fault == "duplicate":
            searches[1].input_summary = "  " + searches[0].input_summary
        elif fault == "handoff":
            action.status = "skipped"
            action.retrieval_details = {"action": "handoff"}
            action.output_summary = "Unknown target"
        elif fault == "unsupported":
            row["grounded"] = False
        elif fault == "citation_gap":
            report.answer_markdown += " [S999]"
        elif fault == "budget":
            action.operation = "search_budget"
            action.status = "skipped"
            action.output_summary = "Search budget exhausted"
        review = analyze(case, report, row)
        if review["primary"] != fault:
            raise ValueError(f"Missed injected fault: {fault}")
        checks.append(dict(expected=fault, signals=review["signals"]))
    return checks


async def offline(directory):
    fixtures = list(inputs())
    ablation = await ablate(directory, fixtures)
    _, case, fixed = fixtures[0]
    report, _ = await simulate(directory, case, fixed, False)
    return dict(ablation=ablation, probes=probes(case, report))


def validate(results):
    schedule, manifest = plan(3, 2, 3, economy_pair=True)
    if any(results["manifest"].get(k) != v for k, v in manifest.items()):
        raise ValueError("Unexpected study manifest")
    requests = sum(v["requests"] for v in results["totals"].values())
    if not requests <= results["manifest"]["cap"] == manifest["max_requests"]:
        raise ValueError("Study cap mismatch")
    for row, (rep, case, arm) in zip(results["rows"], schedule, strict=True):
        review = row["analysis"]
        steps = review["steps"]
        passed = bool(
            row["facts"]
            and all(row["facts"])
            and row["grounded"]
            and row["citations"]
            and row["required_cited"]
        )
        if (
            (row["case"], row["repeat"], row["profile"]) != (case.id, rep, arm)
            or row["fact_count"] != len(case.facts)
            or len(row["facts"]) not in (0, len(case.facts))
            or not 1 <= row["research"]["requests"] <= manifest["budget"]["max_model_calls"]
            or row["judge"]["requests"] != 1
            or row["searches"] > manifest["budget"]["max_search_queries"]
            or passed != row["passed"]
            or passed != (review["primary"] is None)
            or sum(s["tokens"] for s in steps) != row["research"]["tokens"]
            or [s["seq"] for s in steps] != list(range(1, len(steps) + 1))
        ):
            raise ValueError("Inconsistent study record")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", action="store_true", help="Recheck the published study")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        checks = asyncio.run(offline(Path(tmp)))
    if args.baseline:
        results = published(BASELINE, arms=ECONOMY_PAIR)
        if results["study"] != checks:
            raise ValueError("Offline study differs from published checks")
        runs = []
        page = ARCHIVE.parent / "field-v4-public.html"
    else:
        results, runs = audit(ARCHIVE, analyze=analyze)
        results["study"] = checks
        page = ARCHIVE / "study.html"
    validate(results)
    page.parent.mkdir(parents=True, exist_ok=True)
    if not args.baseline:
        page.with_suffix(".json").write_text(
            json.dumps(results, indent=2) + "\n", encoding="utf8", newline="\n"
        )
    page.write_text(render(runs, results), encoding="utf8", newline="\n")
    print(checks["ablation"]["totals"])
    print(page)


if __name__ == "__main__":
    main()
