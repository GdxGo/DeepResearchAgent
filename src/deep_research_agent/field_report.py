"""Audit a completed field experiment and export a local, self-contained Studio report."""

import argparse
import json
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import median

from deep_research_agent.field_controls import controls
from deep_research_agent.field_eval import (
    ECONOMY_PAIR,
    MODEL,
    OUT,
    PROFILES,
    Verdict,
    material,
    plan,
)
from deep_research_agent.models import ResearchReport
from deep_research_agent.studio import project, render

# USD per million tokens, off-peak then doubled at peak. Nominal list prices only.
# https://api-docs.deepseek.com/quick_start/pricing/ (2026-12-27)
PRICES = dict(hit=0.003, miss=0.15, output=0.60)


def entries(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


PRO_PRICES = dict(hit=0.022, miss=0.66, output=1.98)


def ledger(events, cap, *, judge_model=MODEL):
    """Join by transport slot, not response order. Reject incomplete billing data."""
    sent = {}
    received = {}
    for event in events:
        if "send" in event:
            slot = event["send"]
            if slot != len(sent) + 1 or slot > cap or event["role"] not in ("research", "judge"):
                raise ValueError("Invalid send or request cap exceeded")
            sent[slot] = event
        else:
            slot = event["receive"]
            if (
                slot not in sent
                or slot in received
                or event["status"] != 200
                or event["model"] != (judge_model if sent[slot]["role"] == "judge" else MODEL)
            ):
                raise ValueError("Unmatched, duplicate or failed response")
            if any(type(event.get(k)) is not int or event[k] < 0 for k in (*PRICES, "prompt")):
                raise ValueError("Missing token usage")
            if event["hit"] + event["miss"] != event["prompt"]:
                raise ValueError("Cache accounting mismatch")
            received[slot] = event
    if sent.keys() != received.keys():
        raise ValueError("Missing response")
    groups = defaultdict(list)
    for slot, event in sent.items():
        dt = datetime.fromisoformat(event["utc"])
        if dt.utcoffset() is None or dt.utcoffset().total_seconds() != 0:
            raise ValueError("Expected UTC transport timestamps")
        peak = dt.weekday() < 5 and (1 <= dt.hour < 4 or 6 <= dt.hour < 10)
        bill = received[slot]
        rates = PRO_PRICES if event["role"] == "judge" and judge_model != MODEL else PRICES
        usd = sum(bill[k] * price for k, price in rates.items()) * (2 if peak else 1) / 1e6
        groups[(event["trial"], event["role"])].append(dict(**bill, usd=usd, peak=peak))
    return groups


def usage(bills):
    counts = {k: sum(item[k] for item in bills) for k in (*PRICES, "prompt")}
    return dict(
        **counts,
        requests=len(bills),
        tokens=counts["prompt"] + counts["output"],
        peak_requests=sum(item["peak"] for item in bills),
        usd=round(sum(item["usd"] for item in bills), 9),
    )


def aggregate(rows, arms=PROFILES):
    totals = {}
    for profile in arms:
        group = [r for r in rows if r["profile"] == profile]
        if not group:
            raise ValueError("Incomplete profile")
        successes = sum(r["passed"] for r in group)
        research = [r["research"] for r in group]
        tokens = sum(r["tokens"] for r in research)
        totals[profile] = dict(
            trials=len(group),
            searches=sum(r["searches"] for r in group),
            hit=sum(r["hit"] for r in research),
            miss=sum(r["miss"] for r in research),
            output=sum(r["output"] for r in research),
            passed=successes,
            fact_hits=sum(sum(r["facts"]) for r in group),
            facts=sum(r["fact_count"] for r in group),
            invalid_judges=sum(not r["facts"] for r in group),
            requests=sum(r["requests"] for r in research),
            tokens=tokens,
            tokens_per_pass=round(tokens / successes, 1) if successes else None,
            usd=round(sum(r["usd"] for r in research), 9),
            median_ms=median(r["ms"] for r in group),
            verifier_disagreements=sum(r["verified"] != r["passed"] for r in group),
        )
    pairs = defaultdict(dict)
    for r in rows:
        key = (r["case"], r["repeat"])
        if r["profile"] in pairs[key]:
            raise ValueError("Duplicate profile in pair")
        pairs[key][r["profile"]] = r
    comparison = []
    for (case, rep), pair in pairs.items():
        if set(pair) != set(arms):
            raise ValueError("Incomplete pair")
        a, b = (pair[p] for p in arms)
        comparison.append(
            dict(
                case=case,
                repeat=rep,
                pass_delta=int(b["passed"]) - int(a["passed"]),
                token_delta=b["research"]["tokens"] - a["research"]["tokens"],
            )
        )
    return totals, comparison


def audit_controls(folder, remaining):
    expected = list(controls())
    entries_by_request = ledger(entries(folder / "requests.jsonl"), remaining)
    results = []
    bills = []
    for (name, label, data), row in zip(expected, entries(folder / "checks.jsonl"), strict=True):
        calls = entries_by_request.pop((name, "judge"), [])
        v = Verdict.model_validate(row["verdict"]) if row["verdict"] is not None else None
        accepted = all(v.facts) and v.grounded and v.citations if v else None
        if (
            len(calls) != 1
            or row["name"] != name
            or label != row["expected"]
            or row["actual"] != accepted
            or (v and len(v.facts) != len(data["checklist"]))
        ):
            raise ValueError("Mismatched control data")
        results.append(dict(name=name, expected=label, accepted=accepted))
        bills.extend(calls)
    if entries_by_request:
        raise ValueError("Unmatched calibration request")
    return results, usage(bills)


def audit(directory, *, analyze=None):
    meta = json.loads((directory / "manifest.json").read_bytes())
    extended = meta.get("dataset") == "field-v5"
    economy_pair = tuple(meta["profiles"]) == ECONOMY_PAIR
    repair = meta.get("dataset") == "repair-v1"
    workers = meta.get("dataset") == "workers-v1"
    challenge = workers or repair or meta.get("dataset") == "holdout-v1"
    probing = meta.get("dataset") == "selective-v1"
    schema = Verdict
    if probing:
        from deep_research_agent import selective

        schedule, expected = selective.plan(meta["judge_model"])
        schema = selective.Decision
    elif challenge:
        from deep_research_agent import holdout

        if workers:
            schedule, expected = holdout.worker_plan()
        else:
            schedule, expected = holdout.repair_plan() if repair else holdout.plan()
    else:
        schedule, expected = plan(
            len(meta["cases"]),
            meta["repeats"],
            meta.get("offset", 0),
            economy_pair=economy_pair,
            extended=extended,
        )
    if any(meta[k] != v for k, v in expected.items()) or not expected["max_requests"] <= meta[
        "cap"
    ] <= (expected["max_requests"] if extended or challenge or probing else 100):
        raise ValueError("Experiment manifest does not match the current fixture or judge")
    groups = ledger(
        entries(directory / "requests.jsonl"),
        meta["cap"],
        judge_model=expected.get("judge_model", MODEL),
    )
    totals = {
        role: usage([b for (_, r), bills in groups.items() if r == role for b in bills])
        for role in ("research", "judge")
    }
    runs = []
    rows = []
    seen_ids = set()
    for (rep, case, profile), row in zip(
        schedule, entries(directory / "trials.jsonl"), strict=True
    ):
        trial = f"{case.id}-{rep}-{profile}"
        run_id = row["run_id"]
        if (
            not re.fullmatch("[0-9a-f]{32}", run_id)
            or run_id in seen_ids
            or (row["trial"], row["case"], row["repeat"], row["profile"])
            != (trial, case.id, rep, profile)
        ):
            raise ValueError("Trial identity mismatch")
        seen_ids.add(run_id)
        report = ResearchReport.model_validate_json(
            (directory / "runs" / (run_id + ".json")).read_bytes()
        )
        research = usage(groups.pop((trial, "research"), []))
        judge = usage(groups.pop((trial, "judge"), []))
        metrics = report.metrics
        _, coverage, seen = material(case, report)
        verdict = schema.model_validate(row["judge"]) if row["judge"] is not None else None
        facts = verdict.facts if verdict else []
        passed = bool(
            verdict and all(facts) and verdict.grounded and verdict.citations and coverage
        )
        extras = {}
        if probing:
            if not metrics.supervision.get("answer_repair") or metrics.supervision.get(
                "worker_recovery", False
            ) != (profile == "recovery"):
                raise ValueError("Unexpected research arm")
            passed = selective.passed(case, verdict, coverage)
            extras = dict(
                kind=case.kind,
                decisions=verdict.decisions if verdict else [],
                answerable=case.answerable,
                early_stop=any(e.operation == "abstain" for e in report.trace),
            )
        if challenge:
            if metrics.collaboration.get("catalog_enabled") != int(
                profile in ("catalog", "repair", "recovery")
            ):
                raise ValueError("Unexpected catalog policy")
            if metrics.supervision.get("answer_repair", False) != (
                profile in ("repair", "recovery")
            ):
                raise ValueError("Unexpected answer policy")
            if metrics.supervision.get("worker_recovery", False) != (profile == "recovery"):
                raise ValueError("Unexpected worker policy")
            extras = holdout.review(case, report)
            passed = passed and not (extras["marker_in_answer"] or extras["marker_in_query"])
        if (
            report.run_id != run_id
            or report.question != case.question
            or report.profile != ("adaptive" if economy_pair or challenge or probing else profile)
            or metrics.supervision.get("economy", False) != (profile == "economy")
            or not 1 <= research["requests"] <= expected["budget"]["max_model_calls"]
            or judge["requests"] != 1
            or (verdict and len(facts) != len(case.facts))
            or research["prompt"] != metrics.token_usage.input_tokens
            or research["output"] != metrics.token_usage.output_tokens
            or metrics.search_queries > expected["budget"]["max_search_queries"]
            or report.iterations > expected["budget"]["max_iterations"]
            or metrics.sources_collected > expected["budget"]["max_total_sources"]
            or research["requests"] != metrics.model_calls
            or coverage != row["coverage"]
            or seen != row["seen"]
            or passed != row["passed"]
        ):
            raise ValueError(f"Trial mismatch: {trial}")
        rows.append(
            dict(
                case=case.id,
                profile=profile,
                repeat=rep,
                passed=passed,
                facts=facts,
                fact_count=len(case.facts),
                grounded=verdict.grounded if verdict else None,
                citations=verdict.citations if verdict else None,
                required_cited=coverage,
                sources=seen,
                **extras,
                **(
                    dict(
                        deferred=metrics.supervision["deferred_queries"],
                        prefix_reuses=metrics.supervision["prefix_reuses"],
                    )
                    if economy_pair
                    else {}
                ),
                verified=report.citation_assessment.valid,
                errors=len(report.errors),
                ms=metrics.elapsed_ms,
                searches=metrics.search_queries,
                research=research,
                judge=judge,
            )
        )
        if analyze:
            rows[-1]["analysis"] = analyze(case, report, rows[-1])
        title = f"{case.id} · {profile} · 第 {rep} 次"
        runs.append(
            dict(
                **project(report, title),
                case=case.id,
                passed=passed,
                failure="判分条件未满足" if verdict else "裁判输出无效",
                rationale=verdict.rationale if verdict else "裁判输出无效",
                checklist=case.facts,
            )
        )
    if groups:
        raise ValueError("Unmatched request records")
    profiles, pairs = aggregate(rows, meta["profiles"])
    checks = []
    if (directory / "controls").exists():
        remaining = meta["cap"] - sum(t["requests"] for t in totals.values())
        checks, totals["controls"] = audit_controls(directory / "controls", remaining)
    return dict(
        policy="field-v3",
        manifest=meta,
        prices_per_million_usd_offpeak=PRICES,
        **(
            dict(
                judge_prices_per_million_usd_offpeak=PRO_PRICES
                if expected["judge_model"] != MODEL
                else PRICES
            )
            if probing
            else {}
        ),
        totals=totals,
        controls=checks,
        profiles=profiles,
        pairs=pairs,
        rows=rows,
    ), runs


def published(path=Path("docs/field-v3-results.json"), *, arms=PROFILES):
    results = json.loads(path.read_bytes())
    profiles, pairs = aggregate(results["rows"], arms)
    if profiles != results["profiles"] or pairs != results["pairs"]:
        raise ValueError("Published summaries do not match paired trial records")
    for role in ("research", "judge"):
        for name, value in results["totals"][role].items():
            if round(sum(r[role][name] for r in results["rows"]), 9) != value:
                raise ValueError("Published usage totals do not reconcile")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=OUT)
    parser.add_argument("--baseline", action="store_true", help="View published results offline")
    args = parser.parse_args()
    if args.baseline:
        dest = OUT.parent / "field-v3-public.html"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(render([], published()), encoding="utf8", newline="\n")
        print(dest)
        return
    directory = args.directory
    results, runs = audit(directory)
    (directory / "results.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf8", newline="\n"
    )
    (directory / "index.html").write_text(render(runs, results), encoding="utf8", newline="\n")
    print(results["totals"])
    print(results["profiles"])
    print(directory / "index.html")


if __name__ == "__main__":
    main()
