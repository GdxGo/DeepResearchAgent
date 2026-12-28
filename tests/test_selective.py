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


def test_counts_and_denominators():
    def row(decisions, grounded):
        return dict(
            kind="partial",
            answerable=[True, False],
            decisions=decisions,
            grounded=grounded,
            passed=False,
        )

    result = s.metrics(
        [
            row(["answer", "answer"], False),
            row(["abstain", "abstain"], True),
            row(["omit", "abstain"], True),
            row([], None),
        ]
    )
    assert result["precision"] == 0.5 and result["recall"] == pytest.approx(1 / 3, abs=0.00001)
    assert result["f1"] == 0.4 and result["invalid"] == 1
    assert result["false_refusal"] == pytest.approx(1 / 3, abs=0.00001)
    assert result["unsupported_rate"] == pytest.approx(1 / 3, abs=0.00001)
    assert result["omitted"] == 1 and result["overanswer"] == pytest.approx(1 / 3, abs=0.00001)
    assert s.metrics([row([], None)])["f1"] is None
    assert s.metrics([row(["abstain", "abstain"], True)])["precision"] is None


def test_resample_questions_not_individual_repeats():
    rows = [
        dict(case=k, profile=arm, repeat=n, passed=(arm == "b" and k == "x"))
        for k in ("x", "y")
        for n in (1, 2)
        for arm in ("a", "b")
    ]
    ci = s.cluster(rows, "a", "b")
    assert ci["questions"] == 2 and ci["delta"] == 0.5 and ci["ci"] == [0, 1]
    with pytest.raises(ValueError):
        s.cluster(rows[:-1], "a", "b")
    with pytest.raises(ValueError):
        s.cluster([*rows, rows[0]], "a", "b")


def test_local_extraction_and_blinding():
    from examples.selective_offline import experiment

    result, deck, key = experiment()
    assert len(result["rows"]) == 72
    assert len(deck["cards"]) == len(key) == 76
    assert all(set(c) == {"id", "question", "answer", "docs"} for c in deck["cards"])
    assert sum(v["group"] == "control" for v in key.values()) == 4
    for r in result["rows"]:
        assert not (r["kind"] == "none" and "answer" in r["decisions"])
        if r["kind"] == "conflict" and r["profile"] == "top1":
            assert not r["passed"]
    assert s.metrics([r for r in result["rows"] if r["profile"] == "top1"])["overanswer"] > 0


def test_summary_rejects_pair_and_label_tampering():
    from examples.selective import validate

    trials, meta = s.plan()
    rows = []
    for rep, case, arm in trials:
        rows.append(
            dict(
                case=case.id,
                kind=case.kind,
                answerable=case.answerable,
                profile=arm,
                repeat=rep,
                decisions=["answer" if a else "abstain" for a in case.answerable],
                facts=[True, True],
                fact_count=2,
                grounded=True,
                citations=True,
                required_cited=True,
                passed=True,
                searches=2,
                research={"requests": 5},
                judge={"requests": 1},
            )
        )
    results = dict(rows=rows, manifest=dict(meta, cap=384))
    validate(results)
    rows[0]["decisions"][0] = "omit"
    with pytest.raises(ValueError, match="trial"):
        validate(results)
    rows[0]["decisions"][0] = "answer"
    rows[0]["repeat"] = 2
    with pytest.raises(ValueError, match="trial"):
        validate(results)


def test_packet_repeated_trials_distinct_and_no_label_leaks():
    from deep_research_agent.blind import Sheet, compare_sheets
    from examples.selective_offline import experiment

    _, payload, key = experiment()
    _, other, _ = experiment()
    assert payload["deck"] == other["deck"]
    assert all(
        word not in json.dumps(payload)
        for word in ["answerable", "top1", "top2", "split", "passed", "rationale"]
    )
    control = next(code for code, val in key.items() if val["name"] == "control-amber-crane")
    sheet = Sheet.model_validate(
        dict(
            deck=payload["deck"],
            reviewer="fixture",
            ratings=[dict(id=control, label="fail", note="")],
        )
    )
    checks = compare_sheets(payload, key, [sheet])["human_vs_judge"]["fixture"]
    assert checks["field"]["n"] == 0 and checks["control"]["tn"] == 1


async def test_two_round_cross_model_pipeline_with_in_memory_transport(tmp_path, monkeypatch):
    from examples.selective import validate

    sent = []

    def respond(req):
        body = json.loads(req.content)
        sent.append(body["model"])
        system = body["messages"][0]["content"]
        if body["model"] == s.PRO:
            data = json.loads(body["messages"][1]["content"])
            assert set(data) == {"question", "documents", "checklist", "answer"}
            content = dict(
                decisions=["abstain", "abstain"],
                facts=[False, False],
                grounded=True,
                citations=True,
                rationale="fixture",
            )
        elif "research planner" in system:
            content = dict(objective="offline", subquestions=["test one", "test two"])
        elif "one researcher" in system:
            content = dict(action="finish", note="grounded", source_ids=["S1"])
        elif "strict citation verifier" in system:
            content = dict(valid=True, issues=[])
        else:
            content = "无法判断两项 [S1]。"
        return httpx.Response(
            200,
            json=dict(
                id="fixture",
                object="chat.completion",
                created=0,
                model=body["model"],
                usage=dict(
                    prompt_tokens=15,
                    completion_tokens=5,
                    total_tokens=20,
                    prompt_cache_hit_tokens=5,
                    prompt_cache_miss_tokens=10,
                ),
                choices=[
                    dict(
                        index=0,
                        finish_reason="stop",
                        message=dict(
                            role="assistant",
                            content=content if isinstance(content, str) else json.dumps(content),
                        ),
                    )
                ],
            ),
        )

    def offline(**kwargs):
        return httpx.AsyncClient(transport=httpx.MockTransport(respond), **kwargs)

    monkeypatch.setattr(
        field_eval,
        "Settings",
        lambda: SimpleNamespace(
            openai_api_key="test", openai_model=field_eval.MODEL, openai_base_url=field_eval.URL
        ),
    )
    monkeypatch.setattr(field_eval, "httpx", SimpleNamespace(AsyncClient=offline))
    archive = tmp_path / "selective"
    await field_eval.run(archive, 12, 2, 384, selective_judge=s.PRO)
    results, runs = field_report.audit(archive)
    validate(results)
    assert len(runs) == 48 and sent.count(s.PRO) == 48 and len(sent) <= 384
    assert results["totals"]["judge"]["tokens"] == 960
    assert all(r["sources"] == 3 for r in results["rows"])
    assert all(not r["passed"] for r in results["rows"])
