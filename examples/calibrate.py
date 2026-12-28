"""Audit the 12-question study and build a local blind review or published dashboard."""

import argparse
import json
from pathlib import Path

from deep_research_agent.blind import Sheet, compare_sheets, packet, render_packet
from deep_research_agent.calibration import agreement, statistics
from deep_research_agent.field_eval import ECONOMY_PAIR, OUT, plan
from deep_research_agent.field_report import audit, published
from deep_research_agent.studio import render
from deep_research_agent.study import analyze

ARCHIVE = OUT.parent / "field-v5"
BASELINE = Path("docs/field-v5-results.json")


def validate(results):
    schedule, expected = plan(12, 1, economy_pair=True, extended=True)
    manifest = results["manifest"]
    if any(manifest[k] != v for k, v in expected.items()) or manifest["cap"] != 192:
        raise ValueError("Unexpected study manifest")
    for row, (rep, case, arm) in zip(results["rows"], schedule, strict=True):
        passed = bool(
            row["facts"]
            and all(row["facts"])
            and row["grounded"]
            and row["citations"]
            and row["required_cited"]
        )
        if (
            (row["case"], row["repeat"], row["profile"], row["kind"])
            != (case.id, rep, arm, case.kind)
            or row["fact_count"] != len(case.facts)
            or len(row["facts"]) not in (0, len(case.facts))
            or not 1 <= row["research"]["requests"] <= expected["budget"]["max_model_calls"]
            or row["judge"]["requests"] != 1
            or row["searches"] > expected["budget"]["max_search_queries"]
            or passed != row["passed"]
            or sum(s["tokens"] for s in row["analysis"]["steps"]) != row["research"]["tokens"]
        ):
            raise ValueError("Inconsistent study record")


def summary(results, checks):
    validate(results)
    metrics = statistics(results)
    metrics["control_vs_judge"] = agreement((r["expected"], r["accepted"]) for r in checks)
    return metrics


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--ratings", type=Path, nargs="+")
    args = parser.parse_args()
    checks = published()["controls"]
    if args.baseline:
        if args.ratings:
            parser.error("Rating imports require the original archive")
        results = published(BASELINE, arms=ECONOMY_PAIR)
        if results["calibration"] != summary(results, checks):
            raise ValueError("Published calibration does not match trial records")
        runs = []
        page = ARCHIVE.parent / "field-v5-public.html"
    else:
        results, runs = audit(ARCHIVE, analyze=analyze)
        for row, (_, case, _) in zip(
            results["rows"], plan(12, 1, economy_pair=True, extended=True)[0], strict=True
        ):
            row["kind"] = case.kind
        results["calibration"] = summary(results, checks)
        payload, key = packet(results, runs, checks)
        if args.ratings:
            sheets = [Sheet.model_validate_json(p.read_bytes()) for p in args.ratings]
            report = compare_sheets(payload, key, sheets)
            save(ARCHIVE / "agreement.json", report)
            print(report)
            return
        (ARCHIVE / "review.html").write_text(render_packet(payload), encoding="utf8", newline="\n")
        save(ARCHIVE / "calibration.json", results)
        page = ARCHIVE / "calibration.html"
    page.parent.mkdir(exist_ok=True, parents=True)
    page.write_text(render(runs, results), encoding="utf8", newline="\n")
    print(results["calibration"])
    print(page)


if __name__ == "__main__":
    main()
