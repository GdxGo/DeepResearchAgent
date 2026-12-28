import pytest

from deep_research_agent import holdout


def test_repair_data_is_new_and_balanced():
    schedule, meta = holdout.repair_plan()
    cases = [c for _, c, _ in schedule[::2]]
    old = [c for _, c, _ in holdout.plan()[0]]
    assert len(cases) == 12 and len(schedule) == 24
    assert len({c.question for c in cases}) == 12
    assert not set(meta["cases"]).intersection(c.id for c in old)
    assert {c.question for c in cases}.isdisjoint(c.question for c in old)
    assert sum(c.fault == "fetch" for c in cases) == 6
    assert meta["max_requests"] == 240 and meta["profiles"] == ["catalog", "repair"]
    assert [arm for _, _, arm in schedule[:4]] == ["catalog", "repair", "repair", "catalog"]


async def test_scripted_repair_matrix_has_no_budget_or_retrieval_drift(tmp_path):
    from examples.repair import measure

    result, runs = await measure(tmp_path)
    assert len(runs) == 144
    for key, group in result["matrix"].items():
        assert group["before"] == (12 if key == "clean" else 0)
        assert group["after"] == (12 if key in ("clean", "outage", "unknown") else 0)
        assert (
            group["extra_calls"]
            == dict(clean=0, outage=24, unknown=24, bad=24, error=12, tight=0)[key]
        )
    assert all(r["queries"] == 3 for r in runs)
    decision = next(e for r in runs for e in r["events"] if e["op"] == "answer_repair")
    assert decision["meta"]["blocked"] == ["S3"]
    assert decision["meta"]["outcome"] == "accepted"


async def test_repair_request_caps_before_transport(tmp_path):
    import httpx

    from deep_research_agent.field_eval import URL, Meter, run

    for cap in [0, 192, 239, 241]:
        with pytest.raises(ValueError, match="cap"):
            await run(tmp_path / "blocked", 12, 1, cap, repair=True)
    meter = Meter(tmp_path, 240, research_limit=9)
    meter.begin("test", "research")
    for _ in range(9):
        await meter.before(httpx.Request("POST", URL + "/chat/completions"))
    with pytest.raises(RuntimeError, match="refused"):
        await meter.before(httpx.Request("POST", URL + "/chat/completions"))
    assert meter.sent == 9


def test_public_repair_audit_fails_closed_on_outcome_mismatch():
    from examples.repair_field import check_decision

    row = dict(
        profile="repair",
        verified=False,
        analysis=dict(
            outcome="accepted", before=1, after=0, writes=2, blocked=["S3"], unavailable_ids=[]
        ),
    )
    with pytest.raises(ValueError, match="decision"):
        check_decision(row)
    row["verified"] = True
    check_decision(row)
    row["profile"] = "catalog"
    with pytest.raises(ValueError, match="decision"):
        check_decision(row)


def test_cannot_describe_zero_writes_as_verified_or_rewritten():
    from examples.repair_field import check_decision

    row = dict(
        profile="repair",
        verified=True,
        passed=True,
        analysis=dict(
            outcome="accepted", before=1, after=0, writes=0, blocked=["S3"], unavailable_ids=[]
        ),
    )
    with pytest.raises(ValueError, match="decision"):
        check_decision(row)
