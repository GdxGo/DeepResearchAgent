"""Audit both the factual scores and the exact assignment path on each trial."""

from . import dispatch as d
from . import dispatch_replay as replay
from . import hotpot as h
from . import hotpot_report as report


def observations(row, arm, trial):
    expected = d.allocate(h.inputs(row), arm, trial["choices"])
    if any(trial[key] != value for key, value in expected.items()):
        raise ValueError("allocation did not replay")
    return report.check_citations(row, trial["pages"], trial)


def summarize(spec, rows):
    result = report.summarize(spec, rows)
    for arm, group in result["groups"].items():
        subset = [row for row in rows if row["arm"] == arm]
        group["same"] = sum(
            r["choices"][0] is not None and r["choices"][0] == r["choices"][1] for r in subset
        )
        for key in ("seed", "duplicate", "outside", "invalid"):
            group[key] = sum(r["reasons"].count(key) for r in subset)
        for key in ("link", "bm25"):
            group[key] = sum(r["routes"].count(key) for r in subset)
    return result


def verify(spec, result):
    rows = result["rows"]
    if result["protocol"] != spec or summarize(spec, rows) != result["summary"]:
        raise ValueError("published statistics changed")
    by_id = {p["id"]: p for p in result["packets"]}
    if list(by_id) != spec["ids"] or len(result["packets"]) != len(by_id):
        raise ValueError("wrong trial contexts")
    for row in rows:
        packet = by_id[row["id"]]
        plan = replay.replay(packet, row["choices"])[row["arm"]]
        if (
            any(row[key] != value for key, value in plan.items())
            or row["kind"] != packet["kind"]
            or sorted({p for p, _ in row["required"]}) != packet["required"]
        ):
            raise ValueError("invalid published assignment")
        report.check_support(row)


def audit(cases, directory):
    result = report.audit(cases, directory, protocol=d.protocol, observe=observations)
    result["packets"] = [replay.packet(r, h.inputs(r)) for r in cases]
    for row, trial in zip(result["rows"], report.entries(directory / "trials.jsonl"), strict=True):
        for key in ("reasons", "routes", "links"):
            row[key] = trial[key]
    result["summary"] = summarize(result["protocol"], result["rows"])
    verify(result["protocol"], result)
    return result
