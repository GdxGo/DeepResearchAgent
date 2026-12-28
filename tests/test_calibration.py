import json

import pytest
from pydantic import ValidationError

from deep_research_agent.blind import Sheet, compare_sheets, packet, render_packet
from deep_research_agent.calibration import agreement, paired_interval, wilson
from deep_research_agent.engineering_bench import load
from deep_research_agent.field_eval import ECONOMY_PAIR, plan, run
from deep_research_agent.field_report import published
from examples.calibrate import BASELINE, summary
from scripts.build_stress_set import DATA, cases


def test_extended_is_opt_in_and_does_not_change_legacy():
    schedule, manifest = plan(12, 1, extended=True, economy_pair=True)
    assert len(schedule) == 24 and manifest["max_requests"] == 192
    assert len(set(manifest["cases"])) == 12
    assert not set(manifest["cases"]) & set(plan(6, 2)[1]["cases"])
    assert {i[2] for i in schedule[:2]} == set(ECONOMY_PAIR)
    for limit, repeats in [(13, 1), (12, 2), (3, 1)]:
        with pytest.raises(ValueError):
            plan(limit, repeats, extended=True, economy_pair=True)


@pytest.mark.parametrize("cap", [191, 193])
async def test_invalid_budget_never_starts(tmp_path, cap):
    with pytest.raises(ValueError, match="cap"):
        await run(tmp_path / "study", 12, 1, cap, economy_pair=True, extended=True)
    assert not (tmp_path / "study").exists()


def test_stress_probes_are_distinct_and_frozen():
    rows = load(DATA)
    assert rows == list(cases())
    assert len(rows) == 240 and len({r["group"] for r in rows}) == 40
    assert not {r["id"] for r in rows} & {r["id"] for r in load()}


def test_confusion_and_no_decision():
    assert wilson(0, 0) is None
    assert wilson(11, 12) == [0.64612, 0.98513]
    assert agreement([(True, True)])["kappa"] is None
    assert agreement([(False, True), (True, False)])["kappa"] == -1
    assert agreement([(True, None), (None, False)])["n"] == 0
    with pytest.raises(ValueError):
        agreement([(1, False)])


def test_clustered_delta_weights_questions_not_repeats():
    rows = [
        dict(case=k, repeat=i, token_delta=v) for k, i, v in [("a", 1, 2), ("a", 2, 4), ("b", 1, 9)]
    ]
    stats = paired_interval(rows)
    assert stats["questions"] == 2 and stats["mean_delta"] == 6
    assert stats == paired_interval(rows[::-1])
    with pytest.raises(ValueError, match="Duplicate"):
        paired_interval(rows + rows)


def test_published_study_is_recomputable():
    results = published(BASELINE, arms=ECONOMY_PAIR)
    checks = published()["controls"]
    assert results["calibration"] == summary(results, checks)
    results["rows"][0]["kind"] = "changed"
    with pytest.raises(ValueError, match="Inconsistent"):
        summary(results, checks)


def test_blind_packet_and_strict_import():
    results = published(BASELINE, arms=ECONOMY_PAIR)
    checks = published()["controls"]
    runs = [dict(answer="</script><script>bad()", sources=[]) for _ in results["rows"]]
    payload, key = packet(results, runs, checks)
    assert (
        len(payload["cards"]) == 33 and payload["deck"] == packet(results, runs, checks)[0]["deck"]
    )
    assert all(set(c) == {"id", "question", "answer", "docs"} for c in payload["cards"])
    html = render_packet(payload)
    assert "</script><script>bad" not in html
    assert all(
        x not in json.dumps(payload) for x in ("adaptive", "economy", "accepted", "rationale")
    )

    def sheet(reviewer, label):
        return Sheet.model_validate(
            dict(
                deck=payload["deck"],
                reviewer=reviewer,
                ratings=[dict(id=next(iter(key)), label=label, note="")],
            )
        )

    a, b = sheet("a", "pass"), sheet("b", "fail")
    scored = compare_sheets(payload, key, [a, b])
    field = scored["human_vs_human"][0]["metrics"]["field"]
    assert field["n"] == 1 and field["skipped"] == 23 and field["fn"] == 1
    assert len(field["disagreements"]) == 1
    with pytest.raises(ValidationError):
        sheet("a", "true")
    with pytest.raises(ValueError):
        compare_sheets(payload, key, [a, a])
    with pytest.raises(ValueError):
        compare_sheets(dict(deck="stale"), key, [a])
    a.ratings.append(a.ratings[0])
    with pytest.raises(ValueError, match="duplicate card"):
        compare_sheets(payload, key, [a])
