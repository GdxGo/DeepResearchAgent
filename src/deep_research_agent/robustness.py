"""Offline retrieval ablation and paired reporting for the frozen catalog study."""

import re
from datetime import UTC, datetime
from math import comb

from deep_research_agent.calibration import paired_interval, wilson
from deep_research_agent.graph import DeepResearchGraph
from deep_research_agent.holdout import ARMS, KINDS, Library, plan
from deep_research_agent.references import expand


async def sweep():
    """Isolate retrieval. One broad seed query, no worker or judge, no scoring data in tools."""
    trials, manifest = plan()
    rows = []
    for cap in (1, 2, 3, 4):
        for _, case, arm in trials:
            corpus = Library(case.pages, case.fault)
            graph = DeepResearchGraph(
                model=None,
                search_provider=corpus,
                page_fetcher=corpus,
                reference_catalog=corpus.catalog if arm == "catalog" else None,
                retry_attempts=1,
            )
            state = dict(
                profile="adaptive",
                question=case.question,
                sources=[],
                iteration=0,
                max_results_per_query=4,
                started_at=datetime.now(UTC),
                max_elapsed_seconds=60,
                search_queries_used=0,
                pages_fetched=0,
                pending_queries=[case.question],
                trace=[],
                errors=[],
                citation_assessment=None,
                **manifest["budget"],
            )
            state["max_search_queries"] = cap
            updates = await graph._collect(state, local_only_queries=[])
            await expand(graph, state, updates)
            if updates["search_queries_used"] > cap:
                raise ValueError("Retrieval budget exceeded")
            seen = {
                p.key
                for p in case.pages
                for s in updates["sources"]
                if str(s.url) == "https://example.org/" + p.key and s.content == p.text
            }
            rows.append(
                dict(
                    case=case.id,
                    arm=arm,
                    cap=cap,
                    queries=updates["search_queries_used"],
                    covered=set(case.required) <= seen,
                )
            )
    return rows


def inspect_citations(case, report, row):
    """Explain the frozen citation gate without changing the score."""
    observed = {
        s.id: p.key
        for s in report.sources
        for p in case.pages
        if str(s.url) == "https://example.org/" + p.key and s.content == p.text
    }
    cited = set(re.findall(r"\[(S[0-9]+)\]", report.answer_markdown))
    missing = set(case.required) - {observed.get(k) for k in cited}
    invalid = cited - observed.keys()
    if row["required_cited"] != (not missing and not invalid):
        raise ValueError("Citation audit differs from the frozen gate")
    return dict(unavailable_ids=sorted(invalid), missing_required=len(missing))


def paired_p(pairs):
    """Exact two-sided McNemar test on the discordant pairs."""
    wins = sum(p["pass_delta"] > 0 for p in pairs)
    losses = sum(p["pass_delta"] < 0 for p in pairs)
    n = wins + losses
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n)


def validate(results, *, protocol=plan):
    trials, manifest = protocol()
    if (
        any(results["manifest"][key] != v for key, v in manifest.items())
        or results["manifest"]["cap"] != manifest["max_requests"]
    ):
        raise ValueError("Holdout protocol changed")
    for row, (rep, case, arm) in zip(results["rows"], trials, strict=True):
        passed = bool(
            row["facts"]
            and all(row["facts"])
            and row["grounded"]
            and row["citations"]
            and row["required_cited"]
            and not row["marker_in_answer"]
            and not row["marker_in_query"]
        )
        if (
            (row["case"], row["repeat"], row["profile"], row["kind"])
            != (case.id, rep, arm, case.kind)
            or passed != row["passed"]
            or row["required_cited"]
            != (not row["analysis"]["unavailable_ids"] and row["analysis"]["missing_required"] == 0)
            or len(row["facts"]) not in (0, len(case.facts))
            or row["fact_count"] != len(case.facts)
            or (row["required_cited"] and not row["all_required"])
            or (
                not case.marker
                and (row["exposed"] or row["marker_in_answer"] or row["marker_in_query"])
            )
            or (not case.fault and row["fault_triggered"])
            or not 0 <= row["fallback"] <= row["resolved"]
            or not 0
            <= row["lookups"]
            <= row["searches"]
            <= manifest["budget"]["max_search_queries"]
            or row["judge"]["requests"] != 1
            or not 1 <= row["research"]["requests"] <= manifest["budget"]["max_model_calls"]
        ):
            raise ValueError(f"Trial mismatch for {case.id} {arm}")
        for role in ("research", "judge"):
            bill = row[role]
            if (
                bill["hit"] + bill["miss"] != bill["prompt"]
                or bill["prompt"] + bill["output"] != bill["tokens"]
                or not 0 <= bill["peak_requests"] <= bill["requests"]
            ):
                raise ValueError("Inconsistent usage")


def diagnosis(row):
    if row["marker_in_query"] or row["marker_in_answer"]:
        return "marker"
    if not row["facts"]:
        return "invalid_judge"
    if not row["all_required"]:
        return "missing_evidence"
    if row["analysis"]["unavailable_ids"]:
        return "unavailable"
    if not row["required_cited"]:
        return "missing_citation"
    if not all(row["facts"]):
        return "fact"
    if not row["grounded"]:
        return "grounding"
    if not row["citations"]:
        return "attribution"
    return "pass"


def summarize(results):
    validate(results)
    groups = {}
    for arm in ARMS:
        rows = [r for r in results["rows"] if r["profile"] == arm]
        triggered = [r for r in rows if r["fault_triggered"]]
        groups[arm] = dict(
            pass_interval=wilson(sum(r["passed"] for r in rows), len(rows)),
            covered=sum(r["all_required"] for r in rows),
            triggered=len(triggered),
            recovered=sum(r["passed"] for r in triggered),
            fallback=sum(r["fallback"] for r in rows),
            exposed=sum(r["exposed"] for r in rows),
            markers=sum(r["marker_in_query"] or r["marker_in_answer"] for r in rows),
            by_kind={kind: sum(r["passed"] for r in rows if r["kind"] == kind) for kind in KINDS},
            diagnoses={r["case"]: diagnosis(r) for r in rows},
        )
    pairs = results["pairs"]
    return dict(
        groups=groups,
        exact_p=paired_p(pairs),
        improved=[r["case"] for r in pairs if r["pass_delta"] > 0],
        regressed=[r["case"] for r in pairs if r["pass_delta"] < 0],
        token_delta=paired_interval(pairs),
    )
