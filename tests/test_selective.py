import json
from types import SimpleNamespace

import httpx
import pytest

from deep_research_agent import field_eval, field_report
from deep_research_agent import selective as s
from deep_research_agent.holdout import worker_plan


def test_balance_non_overlap_and_counterbalance():
    trials, meta = s.plan()
    assert len(trials) == 48 and meta["max_requests"] == 384
    assert set(meta["cases"]).isdisjoint(worker_plan()[1]["cases"])
    for k in s.KINDS:
        assert len({c.id for _, c, _ in trials if c.kind == k}) == 3
    assert sum(sum(c.answerable) for _, c, _ in trials) == 48
    for i in range(0, 24, 2):
        assert trials[i][1] == trials[i + 24][1]
        assert trials[i][2] != trials[i + 24][2]
        assert trials[i][2] != trials[i + 1][2]


def test_uncertainty_and_wrong_claims_do_not_become_hits():
    cases = {case.kind: case for _, case, _ in s.plan()[0]}

    def score(kind, decisions, flags=(True, True)):
        verdict = s.Decision(
            facts=list(flags), decisions=decisions, grounded=True, citations=True, rationale="ok"
        )
        return s.passed(cases[kind], verdict, True)

    assert score("none", ["abstain", "abstain"])
    assert not score("none", ["omit", "abstain"])
    assert not score("none", ["answer", "abstain"])
    assert not score("full", ["answer", "answer"], (False, True))
    assert not score("conflict", ["abstain", "abstain"])
    assert not s.passed(cases["full"], None, True)
    assert field_eval.material(
        cases["none"], SimpleNamespace(sources=[], answer_markdown="无法确定")
    )[1]


async def test_transport_guard_before_charge(tmp_path):
    for cap in [0, 383, 385]:
        with pytest.raises(ValueError, match="cap"):
            await field_eval.run(tmp_path / "x", 12, 2, cap, selective_judge=s.PRO)
    for name in ["random-model", ""]:
        with pytest.raises(ValueError):
            await field_eval.run(tmp_path / "x", 12, 2, 384, selective_judge=name)
    assert not (tmp_path / "x").exists()


async def test_judge_blind_request_and_strict_schema():
    def respond(req):
        data = json.loads(req.content)
        assert data["model"] == s.PRO
        assert "profile" not in data["messages"][1]["content"]
        verdict = dict(
            facts=[True, False],
            grounded=False,
            citations=True,
            rationale="test",
            decisions=["answer", "omit"],
        )
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps(verdict)}, "finish_reason": "stop"}]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        verdict = await field_eval.judge(
            client, "dummy", {"checklist": ["a", "b"]}, selective_judge=s.PRO
        )
        assert verdict.decisions == ["answer", "omit"]


def test_cross_model_charges_are_bound_to_role():
    events = [
        dict(send=1, trial="t", role="judge", utc="2026-12-27T12:00:00+00:00"),
        dict(receive=1, model=s.PRO, status=200, prompt=1000, hit=0, miss=1000, output=100),
    ]
    bill = field_report.ledger(events, 1, judge_model=s.PRO)[("t", "judge")][0]
    assert bill["usd"] == pytest.approx(0.000858)
    events[0]["role"] = "research"
    with pytest.raises(ValueError, match="response"):
        field_report.ledger(events, 1, judge_model=s.PRO)
