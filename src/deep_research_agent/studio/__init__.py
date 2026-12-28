"""Self-contained post-run replay. Never embed the raw provider response or trace."""

import base64
import hashlib
import json
from pathlib import Path

from deep_research_agent.models import ResearchReport

ASSETS = Path(__file__).parent
DETAILS = {
    "worker_id",
    "task_id",
    "round",
    "received",
    "action",
    "query",
    "note",
    "target",
    "source_ids",
    "result_ids",
    "conflicts",
    "reopened",
    "findings",
    "messages",
    "route",
    "reason",
    "workers",
    "calls_left",
    "searches_left",
    "worker_slots",
    "scheduled",
    "matched",
    "topics",
    "allow_follow_up",
    "seed_reason",
    "deferred",
    "prefix_reused",
    "depth",
    "alternative",
    "retry",
    "allowed",
    "blocked",
    "outcome",
    "before",
    "after",
    "original_sequence",
}


def project(report: ResearchReport, title: str = "") -> dict:
    memory = report.team_memory or {}
    metrics = report.metrics
    return {
        "title": title or report.question,
        "question": report.question,
        "profile": report.profile,
        "answer": report.answer_markdown,
        "valid": report.citation_assessment.valid,
        "issues": [i.reason for i in report.citation_assessment.issues],
        "sources": [
            dict(id=s.id, title=s.title, excerpt=(s.content or s.snippet or "")[:360])
            for s in report.sources
        ],
        "calls": metrics.model_calls,
        "queries": metrics.search_queries + metrics.knowledge_queries,
        "iterations": report.iterations,
        "messages": [
            {k: m.get(k) for k in ("sender", "round", "delivered", "text", "id")}
            for m in memory.get("messages", [])
        ],
        "conflicts": [
            [{k: c[side].get(k) for k in ("source", "quote")} for side in ("left", "right")]
            for c in memory.get("conflicts", [])
        ],
        "events": [
            dict(
                seq=t.sequence,
                op=t.operation,
                type=t.category,
                status=t.status,
                ms=t.duration_ms,
                error=t.error_type,
                summary=t.output_summary,
                meta={k: v for k, v in t.retrieval_details.items() if k in DETAILS},
            )
            for t in report.trace
        ],
    }


def render(runs, benchmark=None, *, demo=False):
    if not runs and (benchmark or {}).get("policy") not in (
        "field-v3",
        "economy-replay",
        "selective-offline",
    ):
        raise ValueError("Choose at least one run")
    payload = json.dumps(dict(runs=runs, benchmark=benchmark, demo=demo), ensure_ascii=False)
    script = (ASSETS / "app.js").read_text(encoding="utf8")
    if (
        benchmark and (benchmark.get("repair") or benchmark.get("policy") == "repair-fixtures")
    ) or any(e["op"] == "answer_repair" for run in runs for e in run.get("events", [])):
        script = (ASSETS / "repair.js").read_text(encoding="utf8") + "\n" + script
    if benchmark and (benchmark.get("workers") or benchmark.get("policy") == "worker-fixtures"):
        script = (ASSETS / "workers.js").read_text(encoding="utf8") + "\n" + script
    if benchmark and benchmark.get("selective"):
        script = (ASSETS / "selective.js").read_text(encoding="utf8") + "\n" + script
    if benchmark and benchmark.get("study"):
        script = (ASSETS / "study.js").read_text(encoding="utf8") + "\n" + script
    if benchmark and benchmark.get("robustness"):
        script = (ASSETS / "holdout.js").read_text(encoding="utf8") + "\n" + script
    digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    policy = (
        "default-src 'none'; base-uri 'none'; form-action 'none'; "
        f"style-src 'unsafe-inline'; script-src 'sha256-{digest}'"
    )
    shell = (ASSETS / "index.html").read_text(encoding="utf8")
    return (
        shell.replace("@@CSP@@", policy)
        .replace("@@CSS@@", (ASSETS / "style.css").read_text(encoding="utf8"))
        .replace("@@JS@@", script)
        .replace("@@DATA@@", payload.replace("<", r"\u003c"))
    )
