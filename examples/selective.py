"""Selective-answering evaluation. The default prints the plan without API calls."""

import argparse
import asyncio
import json
from pathlib import Path

from deep_research_agent.blind import Sheet, compare_sheets, render_packet
from deep_research_agent.field_eval import MODEL, OUT, run
from deep_research_agent.field_report import audit, published
from deep_research_agent.selective import ARMS, PRO, Decision, passed, plan, summary
from deep_research_agent.selective_review import packet
from deep_research_agent.studio import render

ARCHIVE = OUT.parent / "selective-v1"
BASELINE = Path("docs/selective-v1-results.json")


def validate(result):
    meta = result["manifest"]
    trials, expected = plan(meta["judge_model"])
    if any(meta[k] != v for k, v in expected.items()) or meta["cap"] != expected["max_requests"]:
        raise ValueError("Selective manifest mismatch")
    for r, (rep, case, arm) in zip(result["rows"], trials, strict=True):
        v = None
        if r["decisions"]:
            v = Decision(
                facts=r["facts"],
                decisions=r["decisions"],
                grounded=r["grounded"],
                citations=r["citations"],
                rationale="redacted",
            )
        if (
            (r["case"], r["kind"], r["repeat"], r["profile"]) != (case.id, case.kind, rep, arm)
            or r["answerable"] != case.answerable
            or r["fact_count"] != 2
            or not 1 <= r["research"]["requests"] <= meta["budget"]["max_model_calls"]
            or r["judge"]["requests"] != 1
            or not 0 <= r["searches"] <= meta["budget"]["max_search_queries"]
            or (
                v is None
                and (r["facts"] or r["grounded"] is not None or r["citations"] is not None)
            )
            or r["passed"] != passed(case, v, r["required_cited"])
        ):
            raise ValueError("Selective trial mismatch")


def build(baseline, ratings):
    if baseline:
        result = published(BASELINE, arms=ARMS)
        runs = []
        dest = ARCHIVE.parent / "selective-v1-public.html"
    else:
        result, runs = audit(ARCHIVE)
        dest = ARCHIVE / "index.html"
    validate(result)
    metrics = summary(result["rows"], ARMS)
    if baseline:
        if metrics != result["selective"]:
            raise ValueError("Published decision metrics changed")
    else:
        result["selective"] = metrics
        cases = {c.id: c for _, c, _ in plan(result["manifest"]["judge_model"])[0]}
        payload, key = packet(cases, result["rows"], runs)
        if ratings:
            people = [Sheet.model_validate_json(p.read_bytes()) for p in ratings]
            scores = compare_sheets(payload, key, people)
            (ARCHIVE / "agreement.json").write_text(json.dumps(scores, indent=2), encoding="utf8")
            print(scores)
            return
        (ARCHIVE / "review.html").write_text(render_packet(payload), encoding="utf8", newline="\n")
        (ARCHIVE / "results.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf8", newline="\n"
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(render(runs, result), encoding="utf8", newline="\n")
    print(result["profiles"], result["totals"], metrics["comparisons"], dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--audit", action="store_true")
    mode.add_argument("--baseline", action="store_true")
    mode.add_argument("--ratings", type=Path, nargs="+")
    parser.add_argument("--judge", choices=[MODEL, PRO])
    parser.add_argument("--cap", type=int, default=0)
    args = parser.parse_args()
    if args.baseline or args.audit or args.ratings:
        build(args.baseline, args.ratings)
    elif args.live:
        if not args.judge:
            parser.error("--live requires an explicit --judge")
        asyncio.run(run(ARCHIVE, 12, 2, args.cap, selective_judge=args.judge))
    else:
        print(json.dumps(plan(args.judge or PRO)[1], indent=2))


if __name__ == "__main__":
    main()
