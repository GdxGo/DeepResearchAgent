"""Checkpointable action/observation rounds for the opt-in research team."""

import asyncio
from copy import deepcopy
from time import perf_counter
from typing import TYPE_CHECKING

from deep_research_agent import adaptive, references, team_memory, worker_recovery
from deep_research_agent.answer_repair import allowed_ids
from deep_research_agent.context import WorkerBatch, retrieval_scope
from deep_research_agent.knowledge.backend import record_calls
from deep_research_agent.knowledge.schemas import EvidenceRequest
from deep_research_agent.models import SHARED_PROFILES, GapAnalysis
from deep_research_agent.multi_agent import assign, worker_plan

if TYPE_CHECKING:
    from deep_research_agent.graph import DeepResearchGraph, ResearchState


def _initial(plan, slots, width=None):
    # Each initial assignment should be able to search once and then submit findings.
    groups = assign(plan, max_workers=width or max(1, slots // 2)) or {"W1": [plan.objective]}
    return {
        name: dict(
            owner=name, topics=topics, status="active", history=[], finding="", previous_owner=None
        )
        for name, topics in groups.items()
    }


def _schedule(tasks, slots):
    # One decision per worker per tick. Prioritize untouched jobs, then least-served jobs.
    owners = set()
    scheduled = []
    for key in sorted(
        tasks, key=lambda k: ("correction" not in tasks[k], len(tasks[k]["history"]))
    ):
        task = tasks[key]
        if task["status"] != "active" or task["owner"] in owners or len(scheduled) >= slots:
            continue
        scheduled.append(key)
        owners.add(task["owner"])
    return scheduled


def _catalog(state):
    items = state.get("knowledge_spans", [])
    return {f"K{i}": span for i, span in enumerate(items, 1) if i > len(items) - 30}


async def _read(graph, state, span):
    """Never trust model-specified paths, offsets, snapshot IDs or collections."""
    with record_calls() as calls:
        started = perf_counter()
        error = None
        try:
            request = EvidenceRequest(
                collection=state["collection"],
                index_version=state["index_version"],
                doc_id=span.doc_id,
                snapshot_id=span.snapshot_id,
                start=span.start,
                end=span.end,
            )
            async with asyncio.timeout(30):
                reply = await graph.knowledge.get_evidence(request)
            if (
                any(getattr(reply, k) != v for k, v in request.model_dump().items())
                or not reply.snapshot_verified
                or len(reply.text) != span.end - span.start
            ):
                raise ValueError("Evidence identity or length mismatch")
            observation = {"source": span.source_id, "excerpt": reply.text[:900]}
        except Exception as exc:
            error = type(exc).__name__
            observation = {"error": "evidence unavailable"}
    event = graph._event(
        [],
        category="decision",
        operation="get_evidence",
        status="error" if error else "success",
        error_type=error,
        duration_ms=round((perf_counter() - started) * 1000),
    )
    event.retrieval_details.update(
        mcp_calls=calls,
        source=span.source_id,
        chunk_id=span.chunk_id,
        start=span.start,
        end=span.end,
    )
    return observation, event


async def run_round(graph: "DeepResearchGraph", state: "ResearchState") -> dict:
    plan = state["plan"]
    assert plan is not None
    round_no = state["iteration"] + 1
    slots = state["max_model_calls"] - state["model_calls_used"] - 2
    automatic = state["profile"] == "adaptive"
    tasks = deepcopy(state.get("react_tasks") or _initial(plan, slots, state.get("adaptive_width")))
    remaining = state["max_search_queries"] - graph._budget_used(state)
    active = _schedule(tasks, slots) if graph._within_time_budget(state) else []
    guarded = state.get("worker_recovery", False)
    failures = {}
    permissions = {}
    shared = state["profile"] in SHARED_PROFILES
    board = deepcopy(state.get("team_memory", {}))
    previous_count = len(board.get("conflicts", []))
    catalog = _catalog(state)
    source_ids = {s.id for s in state["sources"] if s.availability != "empty"}
    # Do not request observations if no subsequent turn can consume them.
    can_follow_up = round_no < state["max_iterations"] and slots >= 2 * len(active)
    route = None
    if automatic:
        active, grants, matches, route = adaptive.dispatch(
            graph, state, tasks, active, round_no < state["max_iterations"]
        )
        can_follow_up = bool(grants)
    tools = ["abstain"]
    if source_ids:
        tools.append("finish")
    if can_follow_up and remaining > 0 and len(state["sources"]) < state["max_total_sources"]:
        if not state.get("knowledge_only") and not graph.web_disabled:
            tools.append("web_search")
        if state.get("index_version"):
            tools.append("search_knowledge")
    if can_follow_up and catalog and state.get("index_version"):
        tools.append("get_evidence")

    batch = WorkerBatch(state["sources"]) if state.get("economy") else None

    async def decide(key):
        task = tasks[key]
        local = worker_plan(plan, task["topics"], None)
        actions = tools.copy()
        can_explore = can_follow_up and (not automatic or key in grants)
        if not can_explore:
            actions = [a for a in actions if a in ("finish", "abstain")]
        if len(tasks) > 1 and not task["previous_owner"] and can_explore:
            actions.append("handoff")
        context = dict(
            worker=task["owner"],
            task_id=key,
            topics=task["topics"],
            previous_owner=task["previous_owner"],
            peers={k: t["topics"] for k, t in tasks.items() if k != task["owner"]},
            history=deepcopy(task["history"]),
            round=round_no,
            rounds_left=state["max_iterations"] - round_no if can_explore else 0,
            available=actions,
            query_budget=remaining,
            catalog={
                k: dict(source=s.source_id, start=s.start, end=s.end) for k, s in catalog.items()
            },
        )
        if task.get("correction"):
            context["correction"] = deepcopy(task["correction"])
        if state.get("max_reference_hops"):
            context["recovery"] = dict(
                references=references.guidance(state["trace"]),
                previous_error=(
                    task["history"][-1].get("error") or task["history"][-1].get("replan")
                )
                if task["history"]
                else None,
            )
        if automatic:
            context["supervisor"] = {
                "body_matches": {q: matches.get(q, [])[:4] for q in task["topics"]},
                "directive": "Review existing evidence before requesting new observations."
                if can_explore
                else "Final decision. Finish with supported facts or abstain.",
            }
        if shared:
            context["shared"] = team_memory.view(board, task["owner"])
        with retrieval_scope():
            result, event, error = await graph._call_model(
                {**state, "plan": local},
                "react_decide",
                lambda **options: graph._model.decide_action(
                    state["question"], context, state["sources"], **options
                ),
                worker_batch=batch,
            )
        inbox = context.get("shared", {}).get("inbox", [])
        return result, event, error, actions, inbox

    results = await asyncio.gather(*(decide(key) for key in active))
    trace = list(state["trace"])
    if route:
        trace.append(route)
    errors = list(state["errors"])
    usage = state["token_usage"]
    web, local = [], []
    seen = {
        (e.operation, " ".join(e.input_summary.split()).casefold())
        for e in trace
        if e.operation == "web_search"
    }
    seen.update(
        ("search_knowledge", " ".join(q.split()).casefold())
        for e in trace
        if e.operation == "knowledge_search"
        for q in e.retrieval_details.get("queries", [])
    )
    pending = {}
    reads = {}
    for key, (result, event, error, actions, inbox) in zip(active, results, strict=True):
        task = tasks[key]
        actor = task["owner"]
        metadata = dict(worker_id=actor, task_id=key, round=round_no)
        if task.pop("correction", None):
            event.retrieval_details["retry"] = True
        visible = allowed_ids(state["sources"], event.evidence) if guarded else source_ids
        if guarded:
            permissions[key] = sorted(visible)
            event.retrieval_details["allowed"] = permissions[key]
        event.retrieval_details.update(metadata)
        trace.append(event)
        usage = usage.plus(event.usage)
        if error:
            errors.append(f"{actor}/{key}: {error}")
            if guarded:
                failures[key] = dict(
                    reason="Worker call failed. Return one valid available action.",
                    allowed=sorted(visible),
                    blocked=[],
                )
            task["status"] = "failed"
            continue
        if shared:
            team_memory.acknowledge(board, actor, inbox)
            event.retrieval_details["received"] = [m["id"] for m in inbox]
        choice = result.output
        action = choice.action
        item = choice.model_dump(exclude_defaults=True)
        item.pop("message", None)
        task["history"].append(item)
        issue = None
        if action not in actions:
            issue = "action unavailable"
        elif action in ("web_search", "search_knowledge"):
            query = " ".join(choice.query.split())
            fingerprint = (action, query.casefold())
            if fingerprint in seen:
                issue = "duplicate search; use shared evidence"
            elif remaining < 1 or not graph._within_time_budget(state):
                issue = "budget exhausted"
            else:
                remaining -= 1
                seen.add(fingerprint)
                (web if action == "web_search" else local).append(query)
                pending[key] = item
        elif action == "get_evidence":
            span = catalog.get(choice.ref)
            if not span or span.source_id not in source_ids:
                issue = "unknown reference"
            elif any(h.get("chunk_id") == span.chunk_id for h in task["history"][:-1]):
                issue = "duplicate evidence read"
            elif not graph._within_time_budget(state):
                issue = "time budget exhausted"
            else:
                item["chunk_id"] = span.chunk_id
                reads[key] = span
        elif action == "handoff":
            if choice.target not in tasks or choice.target == actor:
                issue = "invalid handoff target"
            else:
                task.update(owner=choice.target, previous_owner=actor)
        elif action == "finish":
            if not set(choice.source_ids) <= visible:
                issue = (
                    "Use only current visible body IDs. Exclude inaccessible sources."
                    if guarded
                    else "unknown source"
                )
            elif state.get("max_reference_hops") and all(
                references.references(s) for s in state["sources"] if s.id in choice.source_ids
            ):
                issue = "index only; check terminal sources or abstain"
            else:
                task.update(status="finished", finding=f"{key} {choice.source_ids}: {choice.note}")
        else:
            task["status"] = "abstained"
        if issue:
            item["error"] = issue
            if guarded:
                failures[key] = dict(
                    reason=issue,
                    allowed=sorted(visible),
                    blocked=sorted(set(choice.source_ids) - visible),
                )
            if sum("error" in h for h in task["history"]) >= 2:
                task["status"] = "stalled"
        decision = graph._event(
            trace,
            category="decision",
            operation="react_action",
            status="skipped" if issue else "success",
            output_summary=issue or action,
        )
        decision.retrieval_details.update(
            metadata,
            action=action,
            target=choice.target,
            ref=choice.ref,
            source_ids=choice.source_ids,
            note=choice.note,
            query=choice.query,
        )
        trace.append(decision)
        if shared and not issue:
            if action == "finish":
                board.setdefault("findings", {})[key] = dict(
                    worker=actor,
                    task=key,
                    note=choice.note,
                    source_ids=choice.source_ids,
                    round=round_no,
                )
            if action in ("web_search", "search_knowledge"):
                board.setdefault("searches", []).append(
                    dict(worker=actor, task=key, tool=action, query=choice.query[:160])
                )
            message = getattr(choice, "message", None)
            if message:
                rejected = team_memory.post(board, message, actor, tasks, visible, round_no)
                entry = graph._event(
                    trace,
                    category="decision",
                    operation="team_message",
                    status="skipped" if rejected else "success",
                    output_summary=rejected or board["messages"][-1]["id"],
                )
                entry.retrieval_details.update(metadata, target=message.target)
                trace.append(entry)

    # Reads are scoped to the catalog shown in this round, before merging fresh search hits.
    if reads:
        read_results = await asyncio.gather(*(_read(graph, state, s) for s in reads.values()))
        for key, (observation, event) in zip(reads, read_results, strict=True):
            task = tasks[key]
            task["history"][-1]["observation"] = observation
            event.retrieval_details.update(task_id=key, worker_id=task["owner"], round=round_no)
            trace.append(event)
            if event.error_type:
                errors.append(f"{key}: get_evidence failed ({event.error_type})")
                if guarded:
                    failures[key] = dict(
                        reason="Evidence read failed. Use another reference or abstain.",
                        blocked=[],
                        allowed=permissions[key],
                    )

    updates = dict(
        trace=graph._resequence(trace),
        errors=errors,
        token_usage=usage,
        model_calls_used=state["model_calls_used"] + len(active),
        pending_queries=[],
    )
    if shared:
        updates["team_memory"] = board
    if web or local:
        collected = await graph._collect(
            {**state, **updates, "pending_queries": web}, local_only_queries=local
        )
        await references.expand(graph, state, collected)
        updates.update(collected)
        trace = updates["trace"]
        for key, item in pending.items():
            is_web = item["action"] == "web_search"
            matches = [
                e
                for e in trace
                if (
                    e.operation == "web_search"
                    and e.input_summary == " ".join(item["query"].split())
                    if is_web
                    else e.operation == "knowledge_search"
                    and " ".join(item["query"].split()) in e.retrieval_details.get("queries", [])
                )
            ]
            if state.get("max_reference_hops") and is_web and matches:
                event = matches[-1]
                if event.status != "success" or not event.retrieval_details.get("result_ids"):
                    item["replan"] = "No usable hit. Try a distinct query or abstain."
            if guarded and (not matches or matches[-1].status != "success"):
                failures[key] = dict(
                    reason="Search failed. Review evidence, try another query or abstain.",
                    blocked=[],
                    allowed=permissions[key],
                )
            item["observation"] = {
                "status": matches[-1].status if matches else "skipped",
                "shared_sources": [
                    s.id for s in collected["sources"] if (s.fetch_status != "knowledge") == is_web
                ],
            }

    if automatic and adaptive.worker_slots({**state, **updates}) <= 0:
        can_follow_up = False
        route.retrieval_details["stop_after_batch"] = "reserve_final_calls"
    if shared:
        board = updates["team_memory"]
        reopened = team_memory.reopen(
            board, tasks, previous_count, can_follow_up and graph._within_time_budget(state)
        )
        event = graph._event(trace, category="decision", operation="team_sync", status="success")
        event.retrieval_details.update(
            round=round_no,
            reopened=reopened,
            conflicts=len(board.get("conflicts", [])),
            findings=len(board.get("findings", {})),
            messages=len(board.get("messages", [])),
        )
        trace.append(event)

    retry_pending = worker_recovery.schedule(graph, state, updates, tasks, failures, round_no)
    continuing = bool(
        active
        and (can_follow_up or retry_pending)
        and graph._within_time_budget(state)
        and any(t["status"] == "active" for t in tasks.values())
    )
    if not continuing:
        for task in tasks.values():
            if task["status"] == "active":
                task["status"] = "budget"
    missing = [topic for t in tasks.values() if t["status"] != "finished" for topic in t["topics"]]
    count = sum(len(t["topics"]) for t in tasks.values())
    summary = graph._event(
        trace,
        category="decision",
        operation="react_round",
        status="success",
        output_summary="continue" if continuing else "synthesize",
    )
    summary.retrieval_details.update(
        round=round_no,
        scheduled=active,
        tasks={
            k: dict(owner=t["owner"], status=t["status"], topics=t["topics"])
            for k, t in tasks.items()
        },
    )
    trace.append(summary)
    updates.update(
        react_tasks=tasks,
        react_continue=continuing,
        iteration=round_no,
        gap_analysis=GapAnalysis(
            enough_evidence=not missing,
            coverage_score=1 - len(missing) / count,
            missing_topics=missing,
            reasoning="Fraction of topics closed with source IDs.",
        ),
    )
    return updates
