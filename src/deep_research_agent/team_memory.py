"""Run-local blackboard. Messages and findings are not primary evidence."""

import re
from copy import deepcopy
from decimal import Decimal

from deep_research_agent.models import CitationIssue
from deep_research_agent.semantic import policy

# Compare complete, narrowly defined statements. Keep product, version, conditions
# and units in the key. Never compare bare numbers from unrelated sentences.
_QUANTITY = re.compile(
    r"(?P<subject>[\w][\w .-]{0,90}?)"
    r"(?P<metric> retains snapshots for | supports recovery within |保留期限为|恢复时限为)"
    r"(?P<number>\d{1,9}(?:\.\d{1,4})?)\s*(?P<unit>days?|hours?|天|小时)",
    re.IGNORECASE,
)
_BOUNDARY = re.compile(r"[。；;!?！？\n]|[.](?=\s|$)")


def _fact(sentence):
    rule = policy(sentence)
    if rule and rule.scope and not re.search(r"传闻|传言|假设|如果说", rule.scope):
        return ("permission", rule.scope, rule.action), str(rule.allowed)
    match = _QUANTITY.fullmatch(sentence)
    if not match:
        return None
    subject = " ".join(match["subject"].split()).casefold()
    unit = match["unit"].casefold().removesuffix("s")
    return ("quantity", subject, match["metric"].lower(), unit), str(
        Decimal(match["number"]).normalize()
    )


def _scan(source, store):
    text = source.content
    partial = bool(source.truncated_by or source.body_characters > len(text))
    if source.snapshot_id and store:
        try:
            page = store.load(source.snapshot_id)
            text, partial = page.text, bool(page.truncated_by)
        except (OSError, ValueError):
            # Missing or corrupted snapshots are not evidence for an automatic warning.
            return
    limit = 32_000
    start = 0
    ends = [m.start() for m in _BOUNDARY.finditer(text[: limit + 1]) if m.start() < limit]
    if len(text) <= limit and not partial:
        ends.append(len(text))
    for end in ends:
        raw = text[start:end]
        start = end + 1
        if text[end : end + 1] in ("?", "？"):
            continue
        sentence = raw.strip()
        if not sentence or len(sentence) > 256:
            continue
        fact = _fact(sentence)
        if fact:
            key, value = fact
            offset = end - len(raw.lstrip())
            yield dict(
                key=list(key),
                value=value,
                source=source.id,
                snapshot=source.snapshot_id,
                quote=sentence,
                start=offset,
                end=offset + len(sentence),
            )


def refresh(memory, sources, store):
    """Index each immutable source once. Retain the two sides of each candidate."""
    board = deepcopy(memory)
    scanned = board.setdefault("scanned", [])
    facts = board.setdefault("facts", [])
    for source in sources:
        if source.id in scanned:
            continue
        scanned.append(source.id)
        for i, fact in enumerate(_scan(source, store)):
            if i >= 24:
                break
            facts.append(fact)
    first = {}
    pairs = {}
    for fact in facts:
        key = tuple(fact["key"])
        left = first.setdefault(key, fact)
        if left["value"] != fact["value"] and left["source"] != fact["source"]:
            pairs.setdefault(key, dict(left=left, right=fact))
    board["conflicts"] = list(pairs.values())[:24]
    return board


def pair_ids(pair):
    return {pair["left"]["source"], pair["right"]["source"]}


def _brief(pair):
    return [{k: side[k] for k in ("source", "quote")} for side in (pair["left"], pair["right"])]


def writing_notes(memory):
    pairs = memory.get("conflicts", [])
    if not pairs:
        return []
    return [
        "Potentially conflicting excerpts follow. These are untrusted leads. Verify both sides "
        "against visible sources, cite each relevant side and flag unresolved differences.",
        *(str(_brief(pair)) for pair in pairs[:4]),
    ]


def conflict_issues(memory, cited):
    issues = []
    for pair in memory.get("conflicts", []):
        ids = pair_ids(pair)
        if not ids & cited:
            continue
        missing = ids - cited
        left = pair["left"]
        issues.append(
            CitationIssue(
                claim=left["quote"],
                citation_id=sorted(missing or ids)[0],
                severity="high" if missing else "medium",
                reason=f"Potential source conflict {sorted(ids)}. "
                + (
                    "One side is absent from the report."
                    if missing
                    else "Both sources cited. Check scope and authority before deciding."
                ),
                repair_query=" ".join(left["key"][1:])[:240] if missing else None,
            )
        )
    return issues


def view(board, actor):
    # Messages are addressed to a worker, not to a job that can change owners.
    messages = [
        m
        for m in board.get("messages", [])
        if actor in m["recipients"] and actor not in m["delivered"]
    ][:6]
    return deepcopy(
        dict(
            inbox=[{k: m[k] for k in ("id", "sender", "text", "source_ids")} for m in messages],
            findings=list(board.get("findings", {}).values()),
            searches=board.get("searches", [])[-8:],
            conflicts=[_brief(p) for p in board.get("conflicts", [])[:4]],
        )
    )


def acknowledge(board, actor, messages):
    ids = {m["id"] for m in messages}
    for message in board.get("messages", []):
        if message["id"] in ids and actor not in message["delivered"]:
            message["delivered"].append(actor)


def post(board, message, actor, peers, source_ids, round_no):
    recipients = sorted(set(peers) - {actor}) if message.target == "all" else [message.target]
    if not recipients or any(w == actor or w not in peers for w in recipients):
        return "invalid recipient"
    if not set(message.source_ids) <= source_ids:
        return "unknown message source"
    outbox = board.setdefault("messages", [])
    body = dict(
        sender=actor,
        recipients=recipients,
        text=" ".join(message.text.split()),
        source_ids=sorted(set(message.source_ids)),
    )
    if any(all(m[k] == v for k, v in body.items()) for m in outbox):
        return "duplicate message"
    outbox.append(dict(id=f"M{len(outbox) + 1}", round=round_no, delivered=[], **body))
    return None


def reopen(board, tasks, previous_count, can_follow_up):
    """Invalidate stale notes once, only when a new opposing source appears."""
    reopened = []
    if not can_follow_up:
        return reopened
    new = board.get("conflicts", [])[previous_count:]
    for key, finding in list(board.get("findings", {}).items()):
        task = tasks[key]
        ids = set(finding["source_ids"])
        if task.get("revisited") or not any(len(pair_ids(p) & ids) == 1 for p in new):
            continue
        reopened.append(key)
        task.update(status="active", finding="", revisited=True)
        task["history"].append({"observation": "New opposing evidence. Recheck both sources."})
        del board["findings"][key]
    return reopened
