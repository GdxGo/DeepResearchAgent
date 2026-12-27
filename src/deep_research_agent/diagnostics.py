"""Observable failure signals. A rule match is a lead for review, not causal proof."""

from collections import Counter

from pydantic import BaseModel, Field

from deep_research_agent.models import ResearchReport


class Signal(BaseModel):
    category: str
    step: int | None = None
    operation: str | None = None
    worker: str | None = None
    task: str | None = None
    detail: str = ""


class Diagnosis(BaseModel):
    primary: str | None = None
    signals: list[Signal] = Field(default_factory=list)


_FAILURES = {
    "create_plan": "planning",
    "web_search": "retrieval",
    "fetch_page": "fetch",
    "bind_index": "knowledge",
    "knowledge_search": "knowledge",
    "get_evidence": "evidence_read",
    "verify_citations": "verification",
    "write_report": "synthesis",
    "react_decide": "worker",
    "worker_review": "worker",
    "analyze_gaps": "analysis",
}


def diagnose(
    report: ResearchReport,
    *,
    passed: bool,
    budget_ok: bool = True,
    missing: bool = False,
    verdict: str | None = None,
) -> Diagnosis:
    signals = []
    for event in report.trace:
        meta = event.retrieval_details
        kind = None
        detail = event.error_type or ""
        if event.status == "error":
            kind = _FAILURES.get(event.operation, "execution")
        elif event.status == "skipped":
            if event.operation == "react_action":
                kind = "handoff" if meta.get("action") == "handoff" else "tool_selection"
                if "duplicate" in event.output_summary:
                    kind = "duplicate"
            elif event.operation == "team_message":
                kind = "communication"
            elif event.operation == "abstain":
                kind = "abstention"
            elif "budget" in event.operation or "budget" in event.output_summary.lower():
                kind = "budget"
        if event.operation == "react_round":
            for key, value in meta.get("tasks", {}).items():
                if value.get("status") in ("stalled", "budget"):
                    signals.append(
                        Signal(
                            category=value["status"],
                            step=event.sequence,
                            worker=value.get("owner"),
                            task=key,
                            operation=event.operation,
                        )
                    )
        if kind:
            signals.append(
                Signal(
                    category=kind,
                    step=event.sequence,
                    operation=event.operation,
                    worker=meta.get("worker_id"),
                    task=meta.get("task_id"),
                    detail=detail,
                )
            )
    if not budget_ok:
        signals.append(Signal(category="budget_overrun"))
    if not any(s.content.strip() for s in report.sources):
        signals.append(Signal(category="no_body"))
    if not report.citation_assessment.valid:
        signals.append(Signal(category="citation"))
    if report.metrics.collaboration.get("conflicts", 0):
        signals.append(Signal(category="conflict"))
    if missing:
        signals.append(Signal(category="coverage"))
    if verdict and not any(s.category == verdict for s in signals):
        signals.append(Signal(category=verdict))
    kinds = {s.category for s in signals}
    # Prioritize explicit scoring failures over upstream incidents which may have recovered.
    priority = [
        "budget_overrun",
        verdict,
        "synthesis",
        "verification",
        "citation",
        "coverage",
        "planning",
        "analysis",
        "execution",
        "handoff",
        "worker",
        "communication",
        "tool_selection",
        "stalled",
        "budget",
        "duplicate",
        "knowledge",
        "evidence_read",
        "retrieval",
        "fetch",
        "no_body",
        "abstention",
    ]
    primary = None if passed else next((key for key in priority if key in kinds), "quality")
    return Diagnosis(primary=primary, signals=signals)


def paired(baseline, variant):
    """Match outcomes by case ID. Never silently discard a missing/duplicate result."""

    def index(rows):
        mapped = {r.case_id: r.passed for r in rows}
        if len(mapped) != len(rows):
            raise ValueError("Duplicate case IDs in comparison")
        return mapped

    left, right = index(baseline), index(variant)
    if left.keys() != right.keys():
        raise ValueError("Mismatched case IDs in comparison")
    return {
        "improved": [k for k in left if right[k] and not left[k]],
        "regressed": [k for k in left if left[k] and not right[k]],
        "both_passed": sum(left[k] and right[k] for k in left),
        "both_failed": sum(not left[k] and not right[k] for k in left),
    }


def efficiency(rows):
    passed = sum(row.passed for row in rows)
    complete = bool(rows) and all(row.run_id and row.usage_complete for row in rows)
    priced = complete and all(row.estimated_model_cost_usd is not None for row in rows)
    return dict(
        model_calls_per_pass=sum(r.model_calls for r in rows) / passed
        if passed and all(r.run_id for r in rows)
        else None,
        tokens_per_pass=sum(r.total_tokens for r in rows) / passed if passed and complete else None,
        model_usd_per_pass=sum(r.estimated_model_cost_usd for r in rows) / passed
        if passed and priced
        else None,
        primary_failures=dict(
            Counter(r.diagnosis.primary or "unknown" for r in rows if not r.passed)
        ),
        cases_with_signals=sum(bool(r.diagnosis.signals) for r in rows),
    )
