"""Recompute HotpotQA trial metrics, pairwise comparisons and transport totals."""

import json
from statistics import mean, median

import numpy as np

from . import hotpot as h
from .field_report import entries, ledger

METRICS = ("em", "f1", "sp_em", "sp_f1", "sp_recall", "joint_em", "joint_f1")


def summarize(spec, rows):
    arms = spec["arms"]
    n = len(spec["ids"])
    expected = list(h.schedule(spec["ids"], arms))
    if (
        n not in (12, 24)
        or len(set(spec["ids"])) != n
        or [(r["id"], r["arm"]) for r in rows] != expected
        or sum(r["calls"] for r in rows) != spec["cap"]
    ):
        raise ValueError("incomplete or reordered trial set")
    for i, r in enumerate(rows):
        if (
            r["kind"] != ("bridge", "comparison")[i // 3 % 2]
            or r["calls"] != spec["requests"][r["arm"]]
            or any(
                type(r[k]) is not int or r[k] < 0 for k in ("prompt", "output", "ms", "fallbacks")
            )
            or r["fallbacks"] > r["calls"] - 1
            or any(not 0 <= r[k] <= 1 for k in METRICS)
            or any(r[k] not in (0, 1) for k in ("em", "sp_em", "joint_em"))
            or r["joint_em"] != r["em"] * r["sp_em"]
            or (not r["covered"] and r["sp_recall"] == 1)
            or (not r["valid"] and any(r[k] for k in METRICS))
        ):
            raise ValueError("inconsistent trial metrics")
    groups = {}
    scores = {}
    for arm in arms:
        data = [r for r in rows if r["arm"] == arm]
        scores[arm] = np.array([r["joint_f1"] for r in data])
        groups[arm] = dict(
            **{k: round(mean(r[k] for r in data), 6) for k in METRICS},
            **{
                kind: round(mean(r["joint_f1"] for r in data if r["kind"] == kind), 6)
                for kind in ("bridge", "comparison")
            },
            passed=sum(r["joint_em"] for r in data),
            tokens=sum(r["prompt"] + r["output"] for r in data),
            median_ms=median(r["ms"] for r in data),
            **{
                k: sum(r[k] for r in data)
                for k in ("calls", "prompt", "output", "covered", "fallbacks", "valid")
            },
        )
    rng = np.random.default_rng(1701)
    # Keep equal type weights and all arms for each resampled question.
    indices = np.hstack(
        [rng.integers(0, n // 2, (10000, n // 2)) * 2 + offset for offset in (0, 1)]
    )
    pairs = {}
    for left, right in ((arms[1], arms[0]), (arms[2], arms[0]), (arms[2], arms[1])):
        delta = scores[left] - scores[right]
        ci = np.percentile(delta[indices].mean(axis=1), [2.5, 97.5])
        signs = np.sign(delta.round(12))
        pairs[f"{left}-{right}"] = dict(
            delta=round(float(delta.mean()), 6),
            ci=ci.round(6).tolist(),
            wtl=[int(sum(signs == v)) for v in (1, 0, -1)],
        )
    return dict(groups=groups, pairs=pairs)


def check_observations(row, arm, trial):
    task = h.inputs(row)
    order = task["order"]
    seen = order[:2] if arm != "single" else order[:4]
    bad = 0
    for pick in trial["choices"]:
        if type(pick) is not int or pick not in order or pick in seen:
            bad += 1
            pick = next(i for i in order if i not in seen)
        seen.append(pick)
    if len(seen) != 4 or seen != trial["pages"] or trial["fallbacks"] != bad:
        raise ValueError("inconsistent page trace")
    return check_citations(row, seen, trial)


def check_citations(row, seen, trial):
    titles = row["context"]["title"]
    sentences = row["context"]["sentences"]
    visible = {(titles[d], i) for d in seen for i in range(len(sentences[d]))}
    if (
        not {tuple(x) for x in trial["support"]} <= visible
        or trial["valid"] != bool(trial["answer"].strip())
        or (not trial["valid"] and trial["support"])
    ):
        raise ValueError("invalid citation or answer")
    return h.support_set(row) <= visible


def audit(cases, directory, *, protocol=h.protocol, observe=check_observations):
    spec = protocol(cases)
    arms = spec["arms"]
    usage = ledger(entries(directory / "requests.jsonl"), spec["cap"])
    trials = entries(directory / "trials.jsonl")
    gold = []
    predictions = {a: dict(answer={}, sp={}) for a in arms}
    rows = []
    for r in cases:
        gold.append(
            {"_id": r["id"], "answer": r["answer"], "supporting_facts": sorted(h.support_set(r))}
        )
    for (row, arm), trial in zip(h.schedule(cases, arms), trials, strict=True):
        key = row["id"]
        name = f"{key}-{arm}"
        if trial["trial"] != name:
            raise ValueError("trial ID mismatch")
        bills = usage.pop((name, "research"), [])
        covered = observe(row, arm, trial)
        answer = trial["answer"]
        support = trial["support"]
        predictions[arm]["answer"][key] = answer
        predictions[arm]["sp"][key] = support
        rows.append(
            dict(
                id=key,
                arm=arm,
                kind=row["type"],
                ms=trial["ms"],
                calls=len(bills),
                prompt=sum(b["prompt"] for b in bills),
                output=sum(b["output"] for b in bills),
                covered=covered,
                fallbacks=trial["fallbacks"],
                valid=trial["valid"],
                **trace(row, trial),
                **h.score(row, answer, support),
            )
        )
    if usage:
        raise ValueError("unknown requests")
    summary = summarize(spec, rows)
    for key, value in {"gold": gold, **predictions}.items():
        (directory / f"{key}.json").write_text(json.dumps(value), encoding="utf8")
    return dict(protocol=spec, rows=rows, summary=summary)


def trace(row, trial):
    titles = row["context"]["title"]

    def positions(items):
        return sorted([[titles.index(t), i] for t, i in items])

    return dict(
        pages=trial["pages"],
        choices=trial["choices"],
        required=positions(h.support_set(row)),
        cited=positions(trial["support"]),
    )


def validate_trace(row):
    pages = row["pages"]
    choices = row["choices"]
    if (
        len(pages) != 4
        or len(set(pages)) != 4
        or any(type(p) is not int or not 0 <= p < 10 for p in pages)
        or len(choices) != row["calls"] - 1
    ):
        raise ValueError("invalid page trace")
    bad = 0
    for j, pick in enumerate(choices, 2):
        if type(pick) is not int or not 0 <= pick < 10 or pick in pages[:j]:
            bad += 1
        elif pages[j] != pick:
            raise ValueError("invalid selected page")
    if row["fallbacks"] != bad:
        raise ValueError("invalid fallback count")
    check_support(row)


def check_support(row):
    pages = row["pages"]
    gold = {tuple(x) for x in row["required"]}
    cited = {tuple(x) for x in row["cited"]}
    if (
        not gold
        or row["covered"] != all(p in pages for p, _ in gold)
        or any(p not in pages for p, _ in cited)
        or any(
            type(p) is not int or not 0 <= p < 10 or type(i) is not int or i < 0
            for p, i in gold | cited
        )
    ):
        raise ValueError("invalid evidence trace")
    hits = len(gold & cited)
    recall = hits / len(gold)
    precision = hits / max(1, len(cited))
    if (
        recall != row["sp_recall"]
        or h.harmonic(precision, recall) != row["sp_f1"]
        or int(cited == gold) != row["sp_em"]
    ):
        raise ValueError("inconsistent evidence score")
