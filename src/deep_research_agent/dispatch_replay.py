"""Matched interventions on public HotpotQA page indices, without generating answers."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from . import dispatch as d
from . import hotpot as h

SPEC = Path("data/benchmarks/dispatch-v1.json")
V1 = Path("docs/hotpot-v1-results.json")


def packet(record, task):
    order = task["order"]
    titles = record["context"]["title"]
    return dict(
        id=record["id"],
        kind=record["type"],
        order=order,
        required=sorted({titles.index(t) for t, _ in h.support_set(record)}),
        edges=[[i, j] for i in order for j in d.mentions(task["pages"], i, order) if i != j],
    )


def assign(task, choices, reader):
    order = task["order"]
    plans = {}
    for arm in d.ARMS:
        picks = choices
        if reader:
            picks = [d.follow(task["pages"], order[:2], pool)[0] for pool in d.pools(order, arm)]
        elif picks is None:
            picks = [order[2]] * 2
        plans[arm] = d.allocate(task, arm, picks)
    return plans


def compare(record, task, choices=None, *, reader=False):
    plans = assign(task, choices, reader)
    return dict(**packet(record, task), **plans)


def replay(p, choices=None, *, reader=False):
    order = p["order"]
    if (
        len(order) != 10
        or sorted(order) != list(range(10))
        or not p["required"]
        or not set(p["required"]) <= set(order)
        or p["kind"] not in ("bridge", "comparison")
    ):
        raise ValueError("invalid replay document IDs")
    pages = [dict(edges=[]) for _ in order]
    for src, dest in p["edges"]:
        if src not in order or dest not in order or src == dest:
            raise ValueError("invalid replay edge")
        pages[src]["edges"].append(dest)
    plans = assign(dict(order=order, pages=pages), choices, reader)
    return dict(**p, **plans)


def stats(rows):
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("empty or duplicate samples")
    counts = {arm: Counter() for arm in d.ARMS}
    for r in rows:
        required = set(r["required"])
        before = required <= set(r["team"]["pages"])
        for arm, c in counts.items():
            plan = r[arm]
            chosen = set(plan["pages"])
            after = required <= chosen
            if len(chosen) != 4:
                raise ValueError("nonunique assignment")
            c.update(
                covered=int(after),
                gained=int(after and not before),
                lost=int(before and not after),
                changed=int(chosen != set(r["team"]["pages"])),
                link=plan["routes"].count("link"),
                bm25=plan["routes"].count("bm25"),
                same=int(plan["choices"][0] == plan["choices"][1]),
            )
    return {k: dict(v) for k, v in counts.items()}


def interval(counts, n):
    """Resample the observed +1/0/-1 paired coverage differences."""
    win, loss = counts["gained"], counts["lost"]
    freq = np.random.default_rng(1801).multinomial(
        n, [win / n, loss / n, 1 - (win + loss) / n], 10000
    )
    return np.percentile((freq[:, 0] - freq[:, 1]) / n, [2.5, 97.5]).round(6).tolist()


def prepare():
    records = d.records()
    reserved = d.select(records)
    if d.protocol(reserved) != json.loads(SPEC.read_bytes()):
        raise ValueError("unexpected reserved sample")
    prior = json.loads(V1.read_bytes())
    held = {r["id"] for r in reserved}
    original = {r["id"]: r for r in prior["rows"] if r["arm"] == "team"}
    packets = []
    for row in records:
        qid = row["id"]
        if qid in held or not d.eligible(row):
            continue
        task = h.inputs(row)
        p = packet(row, task)
        old = original.get(qid)
        if old:
            p["previous"] = old["choices"]
        # Recheck the text-free representation against the actual allocator.
        for reader in [False] if old else [False, True]:
            plans = assign(task, p.get("previous"), reader)
            event = replay(p, p.get("previous"), reader=reader)
            if any(event[arm] != plans[arm] for arm in d.ARMS):
                raise ValueError("cached title links differ from raw text")
            if old and plans["team"]["pages"] != old["pages"]:
                raise ValueError("v1 ranking changed")
        packets.append(p)
    return packets


def experiment(packets):
    previous = {r["id"]: r for r in json.loads(V1.read_bytes())["rows"] if r["arm"] == "team"}
    excluded = set(json.loads(SPEC.read_bytes())["ids"])
    if (
        len({p["id"] for p in packets}) != len(packets)
        or {p["id"] for p in packets} & excluded
        or {p["id"] for p in packets if "previous" in p} != previous.keys()
    ):
        raise ValueError("cohort contamination")
    groups = {"forced": [], "reader": [], "previous": []}
    for p in packets:
        if p["id"] in previous:
            old = previous[p["id"]]
            r = replay(p, p["previous"])
            if (
                old["choices"] != p["previous"]
                or old["pages"] != r["team"]["pages"]
                or sorted({i for i, _ in old["required"]}) != p["required"]
            ):
                raise ValueError("v1 trace mismatch")
            groups["previous"].append(r)
        else:
            groups["forced"].append(replay(p))
            groups["reader"].append(replay(p, reader=True))
    ids = list(previous)
    groups["previous"].sort(key=lambda row: ids.index(row["id"]))
    summary = {}
    for mode, rows in groups.items():
        summary[mode] = {}
        for kind in ("all", "bridge", "comparison"):
            subset = [r for r in rows if kind == "all" or r["kind"] == kind]
            totals = stats(subset)
            summary[mode][kind] = dict(
                n=len(subset), arms=totals, ci=interval(totals["dynamic"], len(subset))
            )
    return summary, groups
