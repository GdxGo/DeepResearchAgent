import json

import pytest

from deep_research_agent.field_eval import ECONOMY_PAIR
from deep_research_agent.field_report import published
from deep_research_agent.study import analyze
from examples.economy_replay import ablate, inputs, simulate
from examples.study import BASELINE, probes, validate


@pytest.fixture
async def trial(tmp_path):
    _, case, plan = next(inputs())
    report, _ = await simulate(tmp_path, case, plan, False)
    report.answer_markdown = " ".join(f"[{s.id}]" for s in report.sources)
    row = dict(
        passed=True,
        facts=[True] * len(case.facts),
        grounded=True,
        citations=True,
        research=dict(tokens=0),
    )
    return case, report, row


async def test_each_arm_keeps_the_same_sources_and_reuse_keeps_text(tmp_path):
    comparison = await ablate(tmp_path, [next(inputs())])
    a, b, c, d = comparison["totals"].values()
    assert a["searches"] > b["searches"] == c["searches"] == d["searches"]
    assert b["renders"] > c["renders"] == d["renders"]
    assert b["prompt_bytes"] == c["prompt_bytes"] > d["prompt_bytes"]
    assert d["common_bytes"] > c["common_bytes"]


def test_review_distinguishes_identical_results_from_identical_queries(trial):
    case, report, row = trial
    assert len(probes(case, report)) == 7
    clean = analyze(case, report, row)
    assert clean["repeated_results"] == report.metrics.search_queries - 1
    assert clean["repeated_queries"] == 0
    assert not clean["signals"]
    first, second, *_ = [e for e in report.trace if e.operation == "web_search"]
    first.input_summary = "Private topic"
    second.input_summary = "private   TOPIC"
    report.team_memory = dict(messages=[dict(text="Private message", delivered=[])])
    review = analyze(case, report, row)
    assert review["primary"] is None
    assert review["repeated_queries"] == 1
    assert {s["category"] for s in review["signals"]} == {"duplicate", "undelivered"}
    assert "private" not in json.dumps(review).lower()


@pytest.mark.parametrize(("facts", "reason"), [([], "invalid_judge"), ([False], "fact_gap")])
def test_review_missing_or_failed_fact(trial, facts, reason):
    case, report, row = trial
    row.update(facts=facts, passed=False)
    assert analyze(case, report, row)["primary"] == reason


def test_trace_usage_must_match_ledger(trial):
    case, report, row = trial
    row["research"]["tokens"] = 1
    with pytest.raises(ValueError, match="usage"):
        analyze(case, report, row)


def test_published_records_are_paired_and_text_free():
    results = published(BASELINE, arms=ECONOMY_PAIR)
    validate(results)
    assert len(results["pairs"]) == 6
    assert sum(t["requests"] for t in results["totals"].values()) == 72
    for row in results["rows"]:
        for step in row["analysis"]["steps"]:
            assert set(step) == {"seq", "op", "status", "worker", "action", "tokens"}
    results["rows"][0]["analysis"]["steps"][0]["tokens"] += 1
    with pytest.raises(ValueError, match="Inconsistent"):
        validate(results)
