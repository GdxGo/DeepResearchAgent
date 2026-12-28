import pytest

from deep_research_agent import holdout
from deep_research_agent.field_eval import run


def test_worker_protocol():
    trials, meta = holdout.worker_plan()
    _, previous = holdout.repair_plan()
    assert len(trials) == 24 and meta["max_requests"] == 240
    assert meta["profiles"] == ["repair", "recovery"]
    assert [arm for _, _, arm in trials[:4]] == ["repair", "recovery", "recovery", "repair"]
    assert not set(previous["cases"]) & set(meta["cases"])
    old = {c.question for p in [holdout.plan, holdout.repair_plan] for _, c, _ in p()[0]}
    assert not {c.question for _, c, _ in trials} & old
    assert sum(c.fault == "fetch" for _, c, _ in trials) == 12


async def test_no_live_transport_outside_protocol(tmp_path):
    for cap in [0, 239, 241]:
        with pytest.raises(ValueError, match="cap"):
            await run(tmp_path / "blocked", 12, 1, cap, workers=True)
    with pytest.raises(ValueError, match="protocol"):
        await run(tmp_path / "blocked", 12, 1, 240, repair=True, workers=True)
    assert not (tmp_path / "blocked").exists()


async def test_worker_matrix_recovery_and_refusal_controls(tmp_path):
    from examples.worker_replay import measure

    summary, runs = await measure(tmp_path)
    assert len(runs) == 168
    groups = summary["matrix"]
    assert groups["mixed"]["repair"]["false_refusals"] == 12
    assert groups["mixed"]["recovery"]["false_refusals"] == 0
    assert groups["mixed"]["recovery"]["worker_recovered"] == 36
    for mode in ["duplicate", "timeout", "fail"]:
        assert groups[mode]["recovery"]["worker_reassignments"] == 12
        assert groups[mode]["recovery"]["completed"] == 36
    for arm in ["repair", "recovery"]:
        assert groups["clean"][arm]["completed"] == 36
        assert groups["missing"][arm]["correct_refusals"] == 12
        assert groups["unknown"][arm]["completed"] == 0
    assert all(r["calls"] <= 9 for r in runs)


def test_worker_audit_rejects_invented_recoveries():
    from examples.worker_field import check_worker

    row = dict(
        profile="recovery",
        analysis=dict(
            worker_retries=1,
            worker_recovered=2,
            worker_reassignments=1,
            worker_rejections=2,
            tasks=3,
            completed=2,
            refused=False,
            rejected_ids=1,
            decisions=5,
        ),
    )
    with pytest.raises(ValueError, match="worker"):
        check_worker(row)
