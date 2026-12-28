"""Host-owned, bounded recovery for rejected researcher actions."""

from deep_research_agent.adaptive import worker_slots


def instructions(ids):
    return (
        "\nAllowed source_ids: " + (", ".join(sorted(ids)) or "none") + ". "
        "Use only these exact IDs for finish and messages. Include only documents "
        "whose visible body directly supports your finding. An inaccessible source "
        "is not evidence. Explain access limitations separately without its ID. "
        "Recheck any rejected attempt against the current evidence. When nothing "
        "supports the requested fact, search if permitted or abstain."
    )


def schedule(graph, state, updates, tasks, failures, round_no):
    """Wait for the batch barrier. Transfer only to an idle peer, once per task."""
    if not failures:
        return False
    trace = updates["trace"]
    room = worker_slots({**state, **updates})
    if round_no >= state["max_iterations"] or not graph._within_time_budget(state):
        room = 0
    busy = {t["owner"] for t in tasks.values() if t["status"] == "active"}
    idle = sorted({t["owner"] for t in tasks.values() if t["status"] == "finished"} - busy)
    scheduled = False
    for key, feedback in failures.items():
        task = tasks[key]
        actor = task["owner"]
        if task.get("recovery_used"):
            outcome = "stalled"
        elif room <= 0:
            outcome = "budget"
        else:
            room -= 1
            scheduled = True
            outcome = "retry"
            if idle and task["previous_owner"] is None:
                task.update(previous_owner=actor, owner=idle.pop(0))
                outcome = "reassign"
            task.update(status="active", correction=feedback, recovery_used=True)
        if outcome in ("budget", "stalled"):
            task["status"] = outcome
        event = graph._event(
            trace,
            category="decision",
            operation="worker_recovery",
            status="success" if outcome in ("retry", "reassign") else "skipped",
            output_summary=feedback["reason"],
        )
        event.retrieval_details.update(
            task_id=key,
            worker_id=actor,
            target=task["owner"],
            round=round_no,
            outcome=outcome,
            **feedback,
        )
        trace.append(event)
    return scheduled


def counts(trace):
    decisions = [e.retrieval_details for e in trace if e.operation == "worker_recovery"]
    attempts = set()
    completed = set()
    for event in trace:
        data = event.retrieval_details
        if event.operation == "react_decide" and data.get("retry"):
            attempts.add(data["task_id"])
        if (
            event.operation == "react_action"
            and event.status == "success"
            and data["action"] == "finish"
            and data["task_id"] in attempts
        ):
            completed.add(data["task_id"])
    return dict(
        worker_rejections=len(decisions),
        worker_retries=len(attempts),
        worker_reassignments=sum(d["outcome"] == "reassign" for d in decisions),
        worker_recovered=len(completed),
    )


def diagnostics(report):
    """Use final task status, not the presence of an earlier, possibly reopened note."""
    rounds = [e.retrieval_details for e in report.trace if e.operation == "react_round"]
    tasks = rounds[-1]["tasks"] if rounds else {}
    stats = counts(report.trace)
    for key, value in stats.items():
        if report.metrics.collaboration.get(key, 0) != value:
            raise ValueError("Worker metrics differ from the event log")
    return dict(
        **stats,
        tasks=len(tasks),
        completed=sum(t["status"] == "finished" for t in tasks.values()),
        decisions=sum(e.operation == "react_decide" for e in report.trace),
        rejected_ids=sum(
            e.operation == "react_action"
            and e.status == "skipped"
            and e.retrieval_details["action"] == "finish"
            and (
                e.output_summary == "unknown source"
                or e.output_summary.startswith("Use only current visible")
            )
            for e in report.trace
        ),
        refused=any(e.operation == "abstain" for e in report.trace),
    )
