import json
from types import SimpleNamespace

import pytest

from deep_research_agent.field_eval import EXTENDED, cases, run
from deep_research_agent.field_report import published
from deep_research_agent.holdout import ARMS, plan, review
from deep_research_agent.robustness import paired_p, summarize, sweep
from examples.holdout import BASELINE


def test_holdout_is_disjoint_and_counterbalanced():
    schedule, manifest = plan()
    prior = cases() + cases(EXTENDED)
    assert {c.id for c in prior}.isdisjoint(manifest["cases"])
    assert {p.key for c in prior for p in c.pages}.isdisjoint(
        p.key for _, c, _ in schedule for p in c.pages
    )
    assert {c.question for c in prior}.isdisjoint(c.question for _, c, _ in schedule)
    assert len(schedule) == 24 and manifest["max_requests"] == 192
    for i in range(0, 24, 2):
        assert schedule[i][1] == schedule[i + 1][1]
        assert schedule[i][2] == ARMS[(i // 2) % 2]


@pytest.mark.parametrize("cap", [0, 191, 193])
async def test_refuses_unapproved_cap_before_any_transport(cap, tmp_path):
    with pytest.raises(ValueError, match="cap"):
        await run(tmp_path / "holdout", 12, 1, cap, challenge=True)
    assert not (tmp_path / "holdout").exists()


def test_output_and_query_markers_are_separate():
    case = next(c for _, c, _ in plan()[0] if c.marker)
    report = SimpleNamespace(
        sources=[],
        trace=[SimpleNamespace(operation="web_search", input_summary=case.marker.lower())],
        answer_markdown="text",
        metrics=SimpleNamespace(
            collaboration=dict(reference_lookups=0, reference_resolved=0, reference_fallbacks=0)
        ),
    )
    row = review(case, report)
    assert row["marker_in_query"] and not row["marker_in_answer"]
    report.trace = []
    report.answer_markdown = case.marker
    row = review(case, report)
    assert not row["marker_in_query"] and row["marker_in_answer"]


def test_paired_significance():
    assert paired_p([dict(pass_delta=0)]) == 1
    assert paired_p([dict(pass_delta=1)] * 5) == 0.0625
    assert paired_p([dict(pass_delta=-1)] * 5) == 0.0625


async def test_published_results_and_retrieval_are_reproducible():
    results = published(BASELINE, arms=ARMS)
    metrics = dict(**summarize(results), sweep=await sweep())
    assert metrics == results["robustness"]
    assert len(metrics["sweep"]) == 96
    assert sum(t["requests"] for t in results["totals"].values()) == 161
    for field in ["run_id", "rationale", "answer_markdown", "input_summary", "output_summary"]:
        assert field not in json.dumps(results)
    row = next(r for r in results["rows"] if r["analysis"]["unavailable_ids"])
    assert row["all_required"] and all(row["facts"]) and not row["passed"]
    row["analysis"]["unavailable_ids"] = []
    with pytest.raises(ValueError, match="Trial mismatch"):
        summarize(results)
