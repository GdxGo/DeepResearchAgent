"""Two parallel readers, two reserved slots and deterministic evidence handoff."""

import asyncio
import hashlib
import json
import re

from . import hotpot as h

ARMS = ("team", "split", "dynamic")
COST = dict.fromkeys(ARMS, 3)
ROLES = ("entity", "relation")
ROOT = h.ROOT.parent / "dispatch-v1"


def eligible(row):
    ctx = row["context"]
    titles = ctx["title"]
    if len(titles) != 10 or len(set(titles)) != 10 or len(ctx["sentences"]) != 10:
        return False
    labels = h.support_set(row)
    return bool(labels) and all(
        t in titles and 0 <= i < len(ctx["sentences"][titles.index(t)]) for t, i in labels
    )


def select(records):
    used = {r["id"] for r in h.sample(records)}
    return h.sample([r for r in records if r["id"] not in used and eligible(r)])


def records():
    raw = (h.ROOT / "dev.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != h.DIGEST:
        raise ValueError("unrecognized dataset")
    return json.loads(raw)


def protocol(rows):
    spec = h.protocol(rows)
    spec.update(
        sample="exclude v1; first 12 valid 10-page records per type by SHA256(id); interleave",
        arms=list(ARMS),
        requests=COST,
        cap=len(rows) * 9,
        failure="invalid final scores zero; resolve invalid reads according to arm",
        policies=dict(
            team="v1 sequential BM25 fallback",
            split="alternating BM25 partition, local fallback",
            dynamic="reserve valid picks, follow title links then BM25",
        ),
        secondary="coverage, equal raw choices, resolution routes, tokens, latency",
        offline="force both to rank 3 on remaining ten-page records; coverage only",
    )
    return spec


def pools(order, arm):
    if arm not in ARMS or len(order) < 4 or sorted(order) != list(range(len(order))):
        raise ValueError("invalid allocation input")
    return [order[2 + i :: 2] if arm == "split" else order[2:] for i in range(2)]


def mentions(pages, src, available):
    page = pages[src]
    if "edges" in page:
        yield from (i for i in available if i in page["edges"])
        return
    body = " ".join(s for _, s in page["sentences"]).casefold()
    for dest in available:
        title = pages[dest]["title"].strip().casefold()
        if (
            len(title) >= 4
            and title in body
            and re.search(r"(?<!\w)" + re.escape(title) + r"(?!\w)", body)
        ):
            yield dest


def follow(pages, visible, available):
    """Use only already assigned bodies and unread titles. New pages take precedence."""
    for src in visible:
        first = next(mentions(pages, src, available), None)
        if first is not None:
            return first, src
    return available[0], None


def allocate(task, arm, choices):
    """Stable role order regardless of response order. Never read a fifth page."""
    order = task["order"]
    allowed = pools(order, arm)
    if len(choices) != 2:
        raise ValueError("expected both proposals")
    choices = [p if type(p) is int else None for p in choices]
    reserved = set(order[:2])
    slots = [None, None]
    reasons = []
    routes = ["worker", "worker"]
    links = [None, None]

    def reassign(i):
        remaining = [p for p in allowed[i] if p not in reserved]
        pick = remaining[0]
        if arm == "dynamic":
            visible = [p for p in slots if p is not None] + order[:2]
            pick, links[i] = follow(task["pages"], visible, remaining)
        routes[i] = "link" if links[i] is not None else "bm25"
        slots[i] = pick
        reserved.add(pick)

    for i, pick in enumerate(choices):
        if pick not in order:
            reason = "invalid"
        elif pick in order[:2]:
            reason = "seed"
        elif pick not in allowed[i]:
            reason = "outside"
        elif pick in reserved:
            reason = "duplicate"
        else:
            reason = "accept"
            slots[i] = pick
            reserved.add(pick)
        reasons.append(reason)
        if slots[i] is None and arm != "dynamic":
            reassign(i)
    for i, pick in enumerate(slots):
        if pick is None:
            reassign(i)
    return dict(
        pages=order[:2] + slots,
        choices=choices,
        reasons=reasons,
        routes=routes,
        links=links,
        fallbacks=2 - routes.count("worker"),
    )


async def solve(task, arm, ask):
    pages, order = task["pages"], task["order"]

    def payload(ids):
        return dict(question=task["question"], pages=[pages[i] for i in ids])

    async def propose(role, pool):
        data = payload(order[:2])
        data["available"] = [[i, p["title"]] for i, p in enumerate(pages) if i in pool]
        reply = await ask(role, data)
        return reply.get("read") if isinstance(reply, dict) else None

    proposals = await asyncio.gather(
        *(propose(role, pool) for role, pool in zip(ROLES, pools(order, arm), strict=True))
    )
    plan = allocate(task, arm, proposals)
    raw = await ask("answer", payload(plan["pages"]))
    try:
        answer, support = h.decode(raw, plan["pages"], pages)
        valid = True
    except ValueError:
        answer, support, valid = "", [], False
    return dict(**plan, answer=answer, support=support, valid=valid)


async def run(rows, directory, cap, key, transport=None):
    if len(rows) not in (12, 24) or cap != 9 * len(rows):
        raise ValueError("invalid request allowance")
    await h.run_trials(rows, directory, cap, key, transport, ARMS, COST, solve)
