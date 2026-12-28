"""Deterministic, run-local routing. The supervisor makes no additional model requests."""

import re
from math import ceil
from typing import TYPE_CHECKING

from deep_research_agent import references
from deep_research_agent.models import GapAnalysis
from deep_research_agent.retrieval import terms

if TYPE_CHECKING:
    from deep_research_agent.graph import DeepResearchGraph, ResearchState

_COMPLEX = re.compile(
    r"比较|对比|冲突|核实|争议|区别|差异|例外|多源|分别|"
    r"\b(compare|contrast|versus|vs|verify|conflict|dispute|exceptions?|differences?)\b",
    re.I,
)
_STOP = set("the a an to how why and for is are what when of do does in on which".split())


def topics(plan):
    unique = {}
    for question in plan.subquestions:
        q = " ".join(question.split())
        if q:
            unique.setdefault(q.casefold(), q)
    return list(unique.values()) or [plan.objective]


def worker_slots(state, *, reserve=2):
    """Calls left after reserving synthesis and verification. Tokens are a forecast."""
    slots = state["max_model_calls"] - state["model_calls_used"] - reserve
    target = state.get("soft_token_budget")
    if target is None:
        return slots
    used = state["token_usage"].total_tokens
    # Use measured calls only. Until a measurement arrives, enforce the hard call limit.
    observations = [
        e.usage.total_tokens
        for e in state["trace"]
        if e.category == "model" and e.usage.total_tokens
    ]
    if not observations:
        return slots
    average = ceil(sum(observations) / len(observations))
    return min(slots, (target - used) // average - reserve)


def matching(topics, sources):
    """Return lexical retrieval signals, never a factual correctness judgment."""
    bodies = [(s.id, set(terms(s.content[:4096]))) for s in sources if s.content.strip()]
    matches = {}
    for q in topics:
        keys = set(terms(q)) - _STOP
        if not keys:
            continue
        found = [sid for sid, body in bodies if len(keys & body) / len(keys) >= 0.6]
        if found:
            matches[q] = found
    return matches


def _decision(graph, state, route, reason, workers, **details):
    event = graph._event(
        state["trace"],
        category="decision",
        operation="adaptive_route",
        status="success",
        output_summary=f"{route}: {reason}",
    )
    event.retrieval_details.update(
        route=route,
        reason=reason,
        workers=workers,
        round=state["iteration"] + 1,
        calls_left=state["max_model_calls"] - state["model_calls_used"],
        worker_slots=worker_slots(state),
        tokens_used=state["token_usage"].total_tokens,
        token_target=state.get("soft_token_budget"),
        searches_left=max(0, state["max_search_queries"] - graph._budget_used(state)),
        **details,
    )
    return event


def _probe_result(state, updates):
    """Repeated result sets justify deferral only if a reviewer can still explore."""
    searches = [e for e in updates["trace"] if e.operation == "web_search"]
    sources = updates["sources"]
    if len(searches) != 2 or any(e.status != "success" for e in searches):
        return "search_failure"
    first, second = (e.retrieval_details for e in searches)
    if not first.get("results_sha256") or first["results_sha256"] != second.get("results_sha256"):
        return "different_results"
    if (
        len(sources) < 2
        or first["unique_urls"] != len(sources)
        or len(sources) >= state["max_total_sources"]
        or any(not s.content.strip() or s.truncated_by for s in sources)
    ):
        return "incomplete_bodies"
    if updates["team_memory"]["conflicts"]:
        return "conflicting_sources"
    return "repeated_results"


def _uncovered(queries, sources):
    body = " ".join(s.content for s in sources)
    words = set(terms(body)) - _STOP
    numbers = set(re.findall(r"\d+(?:\.\d+)?", body))
    for q in queries:
        # A common product name by itself must not hide a different subject/version.
        if len(set(terms(q)) & words) < 2 or set(re.findall(r"\d+(?:\.\d+)?", q)) - numbers:
            yield q


async def _collect_seed(graph, state, web, local):
    staged = (
        state.get("economy")
        and len(web) > 2
        and not state.get("index_version")
        and state["max_iterations"] >= 3
        and worker_slots(state) >= 2
    )
    head = web[:2] if staged else web
    updates = await graph._collect({**state, "pending_queries": head}, local_only_queries=local)
    if not staged:
        return updates, web, "parallel"
    reason = _probe_result(state, updates)
    tail = web[2:]
    if reason == "repeated_results":
        tail = list(_uncovered(tail, updates["sources"]))
        if not tail:
            return updates, head, reason
    # Two batches still form one seed iteration. Merge trace, sources and budgets.
    second = {**state, **updates, "iteration": state["iteration"], "pending_queries": tail}
    return await graph._collect(second, local_only_queries=[]), head + tail, reason


async def seed(graph: "DeepResearchGraph", state: "ResearchState"):
    """Use already planned queries as the first observation instead of asking each worker."""
    plan = state["plan"]
    assert plan
    questions = topics(plan)
    room = state["max_search_queries"] - graph._budget_used(state)
    if state["max_model_calls"] - state["model_calls_used"] < 2 or not graph._within_time_budget(
        state
    ):
        room = 0
    chosen = questions[: max(0, min(room, state["max_total_sources"]))]
    web = [] if state.get("knowledge_only") else chosen
    local = []
    if state.get("index_version"):
        local = chosen[: max(0, room - len(web))]
    planned = len(web)
    updates, web, seed_reason = await _collect_seed(graph, state, web, local)
    deferred = planned - len(web)
    if state.get("economy"):
        web = [e.input_summary for e in updates["trace"] if e.operation == "web_search"]
    board = updates["team_memory"]
    board["searches"] = [
        dict(worker="supervisor", task="seed", tool=tool, query=q[:160])
        for tool, queries in (("web_search", web), ("search_knowledge", local))
        for q in queries
    ]
    # Reference lookups share the search budget but are not seed queries.
    await references.expand(graph, state, updates)
    board = updates["team_memory"]
    bodies = updates["sources"]
    if state.get("max_reference_hops"):
        bodies = [s for s in bodies if not references.references(s)]
    matched = matching(questions, bodies)
    missing = [q for q in questions if q not in matched]
    conflicts = len(board["conflicts"])
    complex_query = bool(_COMPLEX.search(state["question"]))
    slots = worker_slots(state)
    width = 0
    if room < 1 or not graph._within_time_budget(state):
        reason = "no_search_window"
    elif slots < 1 or updates["iteration"] >= state["max_iterations"]:
        reason = "reserve_final_calls"
    elif len(questions) == 1 and not missing and not complex_query and not conflicts:
        reason = "single_body_match"
    elif not updates["sources"] and (
        slots < 2
        or state["max_iterations"] < 3
        or graph._budget_used({**state, **updates}) >= state["max_search_queries"]
        or (state.get("knowledge_only") and not state.get("index_version"))
    ):
        reason = "no_evidence_or_searches"
    else:
        # Consolidate overlapping topics only when one document covers every query.
        common = set.intersection(*(set(v) for v in matched.values())) if matched else set()
        same_source = common and not missing and not conflicts and not complex_query
        desired = 1 if same_source else len(questions)
        # With gaps, leave time for a second decision after another action.
        if (missing or conflicts or deferred) and state["max_iterations"] > 2:
            desired = min(desired, max(1, slots // 2))
        width = min(desired, state.get("max_workers", 4), slots)
        reason = (
            "conflict"
            if conflicts
            else "coverage_gap"
            if missing
            else "shared_source"
            if same_source
            else "independent_topics"
        )
    score = len(matched) / len(questions)
    if state["max_model_calls"] - state["model_calls_used"] < 2:
        score = 0
    # When direct writing is the only option, flag every unsupported dimension.
    analysis = GapAnalysis(
        enough_evidence=score == 1 and not conflicts,
        coverage_score=score,
        missing_topics=missing,
        reasoning="Lexical body overlap at routing time, not verification.",
    )
    route = "team" if width > 1 else "single_review" if width else "direct" if score else "abstain"
    event = _decision(
        graph,
        {**state, "trace": updates["trace"], "search_queries_used": updates["search_queries_used"]},
        route,
        reason,
        width,
        topics=len(questions),
        matched=len(matched),
        conflicts=conflicts,
        complex_query=complex_query,
        **(dict(seed_reason=seed_reason, deferred=deferred) if state.get("economy") else {}),
    )
    updates["trace"].append(event)
    updates.update(
        react_tasks={}, react_continue=bool(width), adaptive_width=width, gap_analysis=analysis
    )
    return updates


def dispatch(graph, state, tasks, active, can_follow_up):
    """Prioritize reopened work, then gaps. Permit extra searches only with a return slot."""
    todo = [q for task in tasks.values() if task["status"] == "active" for q in task["topics"]]
    bodies = state["sources"]
    if state.get("max_reference_hops"):
        bodies = [s for s in bodies if not references.references(s)]
    matched = matching(todo, bodies)
    slots = max(0, worker_slots(state))
    conflicts = state.get("team_memory", {}).get("conflicts", [])

    def priority(key):
        task = tasks[key]
        return (
            "correction" not in task,
            not task.get("revisited", False),
            all(q in matched for q in task["topics"]),
            len(task["history"]),
        )

    active = sorted(active, key=priority)[:slots]
    # Each granted exploration slot needs a later observation-consuming call.
    extra = max(0, slots - len(active)) if can_follow_up else 0
    grants = active[:extra]
    if not active:
        reason = "reserve_final_calls"
    elif not grants:
        reason = "final_review"
    elif conflicts:
        reason = "conflict_review"
    elif len(matched) < len(todo):
        reason = "prioritize_gaps"
    else:
        reason = "review_coverage"
    event = _decision(
        graph,
        state,
        "review" if active else "stop",
        reason,
        len(active),
        scheduled=active,
        allow_follow_up=grants,
        matched=len(matched),
        topics=len(todo),
        conflicts=len(conflicts),
        completed=sum(t["status"] == "finished" for t in tasks.values()),
    )
    return active, grants, matched, event
