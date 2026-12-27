"""Deterministic supervisor for independent evidence reviews."""

from itertools import zip_longest

from deep_research_agent.models import GapAnalysis, ResearchPlan, TraceEvent


def assign(plan: ResearchPlan, *, max_workers: int = 4) -> dict[str, list[str]]:
    """Keep worker IDs stable across rounds and checkpoint resumes."""
    unique = {}
    for topic in plan.subquestions:
        topic = " ".join(topic.split())
        if topic:
            unique.setdefault(topic.casefold(), topic)
    topics = list(unique.values())
    count = min(4, max_workers, len(topics))
    return {f"W{i + 1}": topics[i::count] for i in range(count)}


def worker_plan(plan: ResearchPlan, topics: list[str], previous: GapAnalysis | None):
    criteria = [
        "Review only the assigned subquestions in the context of the original objective. "
        "Check scope, dates and contrary evidence. Request searches only for unresolved facts."
    ]
    if previous:
        criteria.append(f"Recheck these unresolved topics: {previous.missing_topics[:6]}")
        criteria.append(f"Avoid repeating previous searches: {previous.follow_up_queries}")
    return ResearchPlan(
        objective=plan.objective,
        subquestions=topics,
        source_preferences=plan.source_preferences,
        completion_criteria=criteria,
    )


def combine(
    reviews: dict[str, GapAnalysis],
    assignments: dict[str, list[str]],
    trace: list[TraceEvent],
    remaining: int,
) -> GapAnalysis:
    """Round-robin unique follow-ups. Never let one worker spend the whole queue first."""
    seen = set()
    for event in trace:
        prior = event.retrieval_details.get("queries", [])
        if event.operation == "web_search":
            prior = [event.input_summary]
        seen.update(" ".join(q.split()).casefold() for q in prior)
    missing = []
    queues = []
    for name, topics in assignments.items():
        review = reviews[name]
        if review.enough_evidence:
            continue
        missing.extend(review.missing_topics or topics)
        queue = []
        for raw in review.follow_up_queries:
            query = " ".join(raw.split())[:400].rstrip()
            if query and query.casefold() not in seen:
                queue.append(query)
        queues.append(queue)
    selected = []
    for row in zip_longest(*queues):
        for query in row:
            if query and query.casefold() not in seen and len(selected) < min(6, remaining):
                selected.append(query)
                seen.add(query.casefold())
    total = sum(map(len, assignments.values()))
    return GapAnalysis(
        enough_evidence=all(r.enough_evidence for r in reviews.values()),
        coverage_score=sum(reviews[k].coverage_score * len(v) for k, v in assignments.items())
        / total,
        missing_topics=list(dict.fromkeys(missing)),
        follow_up_queries=selected,
        reasoning="Topic-weighted worker assessments. See worker_review events for details.",
    )
