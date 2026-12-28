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
