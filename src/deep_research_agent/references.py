"""Resolve explicit document redirects within one bounded retrieval action."""

import re
from collections import defaultdict
from dataclasses import dataclass

from deep_research_agent.models import SourceRecord

# Only full, standalone index bodies. Never interpret URLs, commands, or arbitrary prose.
_KEY = r"[\w-]{1,80}"
_POINTER = re.compile(
    rf"(?:see|refer to|参见|另见)\s*\[({_KEY})\](?:\s*(?:or|或)\s*\[({_KEY})\])?[.。]?",
    re.I,
)


def references(source: SourceRecord) -> tuple[str, ...]:
    if (
        source.fetch_status == "knowledge"
        or source.truncated_by
        or source.body_characters > len(source.content)
        or len(source.content) > 256
    ):
        return ()
    match = _POINTER.fullmatch(source.content.strip())
    return tuple(k for k in match.groups() if k) if match else ()


@dataclass(frozen=True)
class Step:
    path: tuple[str, ...]
    reason: str
    query: str = ""
    alternative: bool = False


def next_step(root, sources, seen, limit, rejected):
    """Recompute from trusted source IDs after every batch. Backtrack on a dead end."""
    by_title = defaultdict(list)
    for s in sources:
        if s.fetch_status != "knowledge":
            by_title[s.title.strip().casefold()].append(s)

    def visit(source, path, alternative):
        if source.id in path:
            return Step((*path, source.id), "cycle", alternative=alternative)
        path = (*path, source.id)
        keys = references(source)
        if not keys:
            reason = "resolved" if source.content.strip() else "empty_body"
            if source.truncated_by or source.body_characters > len(source.content):
                reason = "incomplete_body"
            return Step(path, reason, alternative=alternative)
        if len(path) > limit:
            return Step(path, "depth_limit", alternative=alternative)
        for index, key in enumerate(keys):
            backup = alternative or index > 0
            candidates = by_title[key.casefold()]
            if len(candidates) > 1:
                outcome = Step(path, "ambiguous_title", key, backup)
            elif candidates:
                outcome = visit(candidates[0], path, backup)
            elif key.casefold() in seen:
                outcome = Step(path, "not_found", key, backup)
            else:
                return Step(path, "lookup", key, backup)
            if outcome.reason in ("resolved", "lookup"):
                return outcome
            if index + 1 < len(keys):
                rejected.append(outcome)
        return outcome

    return visit(root, (), False)


async def expand(graph, state, updates):
    """One frontier per batch. Reuse the graph's budget, dedup, fetch and trace machinery."""
    limit = state.get("max_reference_hops", 0)
    if not limit or state.get("knowledge_only") or graph.web_disabled:
        return
    roots = [s for s in updates["sources"][len(state["sources"]) :] if references(s)]
    # Never restart depth at a descendant within this tool action.
    if not roots:
        return
    seen = {
        e.input_summary.strip().casefold() for e in updates["trace"] if e.operation == "web_search"
    }

    failures = set()

    def record(step, reason):
        trace = updates["trace"]
        event = graph._event(
            trace,
            category="decision",
            operation="reference_path",
            status="success" if reason in ("lookup", "resolved") else "skipped",
            output_summary=reason,
        )
        event.retrieval_details.update(
            round=state["iteration"] + 1,
            source_ids=list(step.path),
            reason=reason,
            query=step.query,
            depth=len(step.path) - 1,
            alternative=step.alternative,
        )
        trace.append(event)

    while roots:
        current = {**state, **updates}
        remaining = state["max_search_queries"] - graph._budget_used(current)
        capacity = state["max_total_sources"] - len(current["sources"])
        pending = {}
        waiting = []
        for root in roots:
            rejected = []
            step = next_step(root, current["sources"], seen, limit, rejected)
            for failure in rejected:
                if failure not in failures:
                    record(failure, failure.reason)
                    failures.add(failure)
            if step.reason != "lookup":
                record(step, step.reason)
                continue
            if not graph._within_time_budget(current):
                record(step, "time_limit")
            elif remaining <= 0:
                record(step, "query_limit")
            elif capacity <= 0:
                record(step, "source_limit")
            else:
                waiting.append(root)
                key = step.query.casefold()
                if key not in pending and len(pending) < min(remaining, capacity):
                    pending[key] = step.query
                    record(step, "lookup")
        if not pending:
            break
        seen.update(pending)
        # These lookups consume searches, not extra model/agent rounds.
        batch = await graph._collect(
            {**current, "pending_queries": list(pending.values()), "iteration": state["iteration"]},
            local_only_queries=[],
        )
        updates.update(batch)
        if "team_memory" in updates:
            board = updates["team_memory"]
            for query in pending.values():
                board.setdefault("searches", []).append(
                    dict(worker="supervisor", task="reference", tool="web_search", query=query)
                )
        roots = waiting


def guidance(trace):
    """Only host-observed IDs and outcomes are shared, never text-derived instructions."""
    paths = [
        e.retrieval_details
        for e in trace
        if e.operation == "reference_path" and e.retrieval_details["reason"] != "lookup"
    ]
    return [dict(path=p["source_ids"], outcome=p["reason"]) for p in paths[-8:]]
