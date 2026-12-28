"""Descriptive paired uncertainty and binary agreement with explicit abstentions."""

import math
import random
from collections import defaultdict
from statistics import mean


def wilson(passed, n):
    if n == 0:
        return None
    z = 1.95996398454
    p = passed / n
    center = p + z * z / (2 * n)
    margin = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    return [
        round(max(0, min(1, t / (1 + z * z / n))), 5) for t in (center - margin, center + margin)
    ]


def paired_interval(pairs, draws=10000):
    """Equal weight per distinct question, even if some questions have more runs."""
    cases = defaultdict(list)
    seen = set()
    for row in pairs:
        key = row["case"], row["repeat"]
        if key in seen:
            raise ValueError("Duplicate pair")
        seen.add(key)
        cases[key[0]].append(row["token_delta"])
    values = [mean(cases[k]) for k in sorted(cases)]
    n = len(values)
    if n < 2:
        raise ValueError("Need at least two questions")
    rng = random.Random(101)
    samples = sorted(sum(rng.choices(values, k=n)) / n for _ in range(draws))
    return dict(
        questions=n,
        draws=draws,
        mean_delta=round(mean(values), 2),
        interval=[round(samples[i], 2) for i in (draws // 40, draws - 1 - draws // 40)],
        fewer=sum(v < 0 for v in values),
        more=sum(v > 0 for v in values),
    )


def agreement(pairs):
    """Pairs are (reference, candidate). None means no decision, never a negative."""
    tp = tn = fp = fn = skipped = 0
    for reference, candidate in pairs:
        if any(x is not None and type(x) is not bool for x in (reference, candidate)):
            raise ValueError("Expected a binary decision or abstention")
        if reference is None or candidate is None:
            skipped += 1
        elif reference:
            if candidate:
                tp += 1
            else:
                fn += 1
        elif candidate:
            fp += 1
        else:
            tn += 1
    n = tp + tn + fp + fn
    product = (tp + fn) * (tp + fp) + (tn + fp) * (tn + fn)
    denominator = n * n - product
    return dict(
        n=n,
        skipped=skipped,
        tp=tp,
        tn=tn,
        fp=fp,
        fn=fn,
        agreement=round((tp + tn) / n, 5) if n else None,
        kappa=round(((tp + tn) * n - product) / denominator, 5) if denominator else None,
    )


def judge_label(row):
    if not row["facts"]:
        return None
    return all(row["facts"]) and row["grounded"] and row["citations"]


def statistics(results):
    rows = results["rows"]
    return dict(
        pass_wilson_95={
            name: wilson(r["passed"], r["trials"]) for name, r in results["profiles"].items()
        },
        token_bootstrap_95=paired_interval(results["pairs"]),
        verifier_vs_judge=agreement((judge_label(r), r["verified"]) for r in rows),
        discordant_cases=[r["case"] for r in results["pairs"] if r["pass_delta"]],
        by_kind={
            kind: {
                arm: sum(r["passed"] for r in rows if r["kind"] == kind and r["profile"] == arm)
                for arm in results["profiles"]
            }
            for kind in sorted({r["kind"] for r in rows})
        },
    )
