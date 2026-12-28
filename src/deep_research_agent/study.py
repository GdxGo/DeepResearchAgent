"""Project a field trial to review signals and text-free event records."""

import re

from deep_research_agent.diagnostics import diagnose
from deep_research_agent.field_eval import Case, material
from deep_research_agent.models import ResearchReport


def normalized(value):
    return " ".join(value.casefold().split())


def analyze(case: Case, report: ResearchReport, row: dict) -> dict:
    """Separate outcome checks from incidents and repeat-result observations."""
    signals = []

    def flag(category, step=None):
        item = dict(category=category, step=step)
        if item not in signals:
            signals.append(item)

    steps = []
    queries = set()
    full_returns = 0
    repeats = 0
    topics = [normalized(q) for q in report.plan.subquestions]
    docs, coverage, _ = material(case, report)
    missing = any(
        page.key in case.required and doc["source_id"] is None
        for page, doc in zip(case.pages, docs["documents"], strict=True)
    )
    if missing:
        flag("missing_source")
    if not row["facts"]:
        flag("invalid_judge")
    elif not all(row["facts"]):
        flag("fact_gap", report.writing_sequence)
    if row["grounded"] is False:
        flag("unsupported", report.writing_sequence)
    if not coverage or row["citations"] is False:
        flag("citation_gap", report.writing_sequence)

    for event in report.trace:
        op, seq = event.operation, event.sequence
        meta = event.retrieval_details
        worker = str(meta.get("worker_id", ""))
        action = meta.get("action")
        if op == "create_plan" and (not all(topics) or len(set(topics)) < len(topics)):
            flag("plan_overlap", seq)
        if op == "web_search" and event.status == "success":
            query = normalized(event.input_summary)
            if query and query in queries:
                flag("duplicate", seq)
                repeats += 1
            queries.add(query)
            # This provider returns the same ordered pages for every query.
            # The control arm does not log fingerprints. Count only full returns.
            if event.output_summary == f"Returned {len(case.pages)} results.":
                full_returns += 1
        if event.status == "error":
            if op == "team_message":
                flag("communication", seq)
            if op == "react_action" and action == "handoff":
                flag("handoff", seq)
        steps.append(
            dict(
                seq=seq,
                op=op,
                status=event.status,
                worker=worker if re.fullmatch(r"W\d+", worker) else None,
                action=action
                if action
                in (
                    "handoff",
                    "finish",
                    "abstain",
                    "web_search",
                    "get_evidence",
                    "search_knowledge",
                )
                else None,
                tokens=event.usage.input_tokens + event.usage.output_tokens,
            )
        )
    if any(not m.get("delivered") for m in (report.team_memory or {}).get("messages", [])):
        flag("undelivered")
    diagnosis = diagnose(report, passed=row["passed"])
    for signal in diagnosis.signals:
        flag(signal.category, signal.step)
    if sum(step["tokens"] for step in steps) != row["research"]["tokens"]:
        raise ValueError("Trace usage does not match the research ledger")
    return dict(
        primary=None if row["passed"] else signals[0]["category"] if signals else diagnosis.primary,
        signals=signals,
        repeated_queries=repeats,
        repeated_results=max(0, full_returns - 1),
        steps=steps,
    )
