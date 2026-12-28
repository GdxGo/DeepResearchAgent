import asyncio
import json

import httpx
import pytest

from deep_research_agent import hotpot as h


def item(i=0):
    return dict(
        id=str(i),
        type="comparison" if i % 2 else "bridge",
        question="Where is Alpha Beta?",
        answer="gold secret",
        context={
            "title": ["Alpha", "Beta", "Third", "Fourth", "Fifth", "Sixth"],
            "sentences": [
                ["Alpha here.", "Extra."],
                ["Beta."],
                ["three"],
                ["four"],
                ["five"],
                ["six"],
            ],
        },
        supporting_facts={"title": ["Alpha", "Beta"], "sent_id": [0, 0]},
    )


def test_frozen_selection_stable_balanced_and_blind():
    rows = [item(i) for i in range(36)]
    selected = h.sample(rows)
    assert selected == h.sample(rows[::-1])
    assert len(selected) == 24
    assert [r["type"] for r in selected] == ["bridge", "comparison"] * 12
    assert [a for _, a in h.schedule(selected)][:6] == [
        "single",
        "react",
        "team",
        "react",
        "team",
        "single",
    ]
    assert h.inputs(item())["order"][:2] == [1, 0]
    assert "gold secret" not in json.dumps(h.inputs(item()))
    with pytest.raises(ValueError):
        h.sample(rows[:20])


def test_answer_and_evidence_joint_not_product_of_f1():
    metrics = h.score(item(), "The Gold!", [["Alpha", 0], ["Alpha", 1], ["Beta", 0]])
    assert metrics["f1"] == pytest.approx(2 / 3)
    assert metrics["sp_f1"] == pytest.approx(0.8)
    assert metrics["joint_f1"] == pytest.approx(4 / 7)
    assert not metrics["joint_em"]
    assert h.score(item(), "gold secret!", [["Alpha", 0], ["Beta", 0]])["joint_em"] == 1
    assert h.score(dict(item(), answer="yes"), "yes indeed", [])["f1"] == 0


@pytest.mark.parametrize(("arm", "calls"), [("single", 1), ("react", 3), ("team", 3)])
async def test_observations_follow_execution_topology(arm, calls):
    seen = []
    gate = asyncio.Event()

    async def ask(role, payload):
        assert "gold secret" not in json.dumps(payload)
        seen.append((role, payload))
        if role == "answer":
            return dict(answer="gold secret", support=[[0, 0], [1, 0]])
        if arm == "team":
            if len(seen) == 2:
                gate.set()
            await asyncio.wait_for(gate.wait(), 2)
        return dict(read=4)

    result = await h.solve(h.inputs(item()), arm, ask)
    assert len(seen) == calls
    assert [len(p["pages"]) for _, p in seen] == {
        "single": [4],
        "react": [2, 3, 4],
        "team": [2, 2, 4],
    }[arm]
    assert len(set(result["pages"])) == 4
    assert result["support"] == [["Alpha", 0], ["Beta", 0]]
    if arm != "single":
        assert result["pages"] == [1, 0, 4, 2]
        assert result["fallbacks"] == 1


async def test_invalid_or_unseen_citations_fail_closed():
    async def ask(role, payload):
        return dict(answer="gold secret", support=[[0, 0], [1, 0], [5, 0]])

    result = await h.solve(h.inputs(item()), "single", ask)
    assert not result["valid"] and result["answer"] == "" and result["support"] == []


async def test_http_budget_and_transport_audit(tmp_path):
    rows = h.sample([item(i) for i in range(24)])

    async def reply(request):
        data = json.loads(request.content)
        assert not any("gold secret" in m["content"] for m in data["messages"])
        msg = (
            dict(answer="gold secret", support=[[0, 0], [1, 0]])
            if data["max_tokens"] > 100
            else dict(read=4)
        )
        return httpx.Response(
            200,
            json=dict(
                model=h.MODEL,
                usage=dict(
                    prompt_tokens=10,
                    completion_tokens=3,
                    prompt_cache_hit_tokens=0,
                    prompt_cache_miss_tokens=10,
                ),
                choices=[dict(finish_reason="stop", message=dict(content=json.dumps(msg)))],
            ),
        )

    dest = tmp_path / "run"
    with pytest.raises(ValueError):
        await h.run(rows, dest, 167, "dummy", httpx.MockTransport(reply))
    await h.run(rows, dest, 168, "dummy", httpx.MockTransport(reply))
    assert len((dest / "requests.jsonl").read_text().splitlines()) == 336
    assert len((dest / "trials.jsonl").read_text().splitlines()) == 72
    from deep_research_agent import hotpot_report as rep

    result = rep.audit(rows, dest)
    assert result["summary"]["groups"]["team"]["tokens"] == 936
    assert "gold secret" not in json.dumps(result)
    assert "Alpha" not in json.dumps(result)
    assert json.loads((dest / "team.json").read_text())["answer"][rows[0]["id"]] == "gold secret"
    path = dest / "trials.jsonl"
    original = path.read_text()
    bad = json.loads(original.splitlines()[0])
    bad["pages"] = [0, 0, 0, 0]
    path.write_text(json.dumps(bad) + "\n" + original.split("\n", 1)[1])
    with pytest.raises(ValueError):
        rep.audit(rows, dest)
    with pytest.raises(FileExistsError):
        await h.run(rows, dest, 168, "dummy", httpx.MockTransport(reply))


def test_manifest_binds_question_set_and_prompts():
    rows = h.sample([item(i) for i in range(24)])
    spec = h.protocol(rows)
    assert spec["cap"] == 168 and len(spec["ids"]) == 24
    assert spec != h.protocol(rows[::-1])
    assert "gold secret" not in json.dumps(spec)


def trial_rows():
    cases = h.sample([item(i) for i in range(24)])
    rows = []
    for row, arm in h.schedule(cases):
        rows.append(
            dict(
                id=row["id"],
                arm=arm,
                kind=row["type"],
                ms=123,
                calls=h.COST[arm],
                prompt=50,
                output=10,
                valid=True,
                covered=True,
                fallbacks=0,
                em=1,
                sp_em=1,
                joint_em=1,
                f1=1.0,
                sp_recall=1.0,
                sp_f1=1.0,
                joint_f1=1.0,
            )
        )
    return cases, rows


def test_replay_cannot_drop_or_duplicate_trials():
    from deep_research_agent import hotpot_report as rep

    cases, rows = trial_rows()
    spec = h.protocol(cases)
    summary = rep.summarize(spec, rows)
    assert summary["groups"]["single"]["tokens"] == 1440
    assert summary["groups"]["team"]["passed"] == 24
    assert summary["pairs"]["team-react"]["wtl"] == [0, 24, 0]
    for broken in (
        rows[:-1],
        rows + rows[:1],
        [rows[1]] + rows[1:],
        [dict(rows[0], calls=3)] + rows[1:],
        [dict(rows[0], joint_f1=2)] + rows[1:],
        [dict(rows[0], covered=False)] + rows[1:],
    ):
        with pytest.raises(ValueError):
            rep.summarize(spec, broken)


def test_replay_keeps_pairs_and_bootstraps_by_type():
    from deep_research_agent import hotpot_report as rep

    cases, rows = trial_rows()
    for r in rows:
        if r["arm"] == "react" and r["kind"] == "bridge":
            r.update(em=0, joint_em=0, f1=0, joint_f1=0)
    result = rep.summarize(h.protocol(cases), rows)
    assert result["pairs"]["team-react"] == dict(delta=0.5, ci=[0.5, 0.5], wtl=[12, 12, 0])
    assert result["groups"]["react"]["bridge"] == 0
    assert result["groups"]["react"]["comparison"] == 1


def test_public_trace_shows_collisions_without_gold_text():
    from deep_research_agent import hotpot_report as rep

    row = item()
    trial = dict(choices=[4, 4], pages=[1, 0, 4, 2], support=[["Alpha", 0]])
    trace = rep.trace(row, trial)
    assert trace == dict(
        pages=[1, 0, 4, 2], choices=[4, 4], required=[[0, 0], [1, 0]], cited=[[0, 0]]
    )
    with pytest.raises(ValueError):
        rep.validate_trace(
            dict(trace, calls=3, covered=False, arm="team", fallbacks=1, sp_recall=0.5)
        )
    with pytest.raises(ValueError):
        rep.validate_trace(
            dict(trace, calls=3, covered=True, arm="team", fallbacks=0, sp_recall=0.5)
        )


def test_published_summary_rejects_tampering():
    from deep_research_agent import hotpot_report as rep
    from examples.hotpot import verify

    cases, rows = trial_rows()
    spec = h.protocol(cases)
    for r in rows:
        r.update(
            pages=[0, 1, 2, 3],
            choices=[] if r["arm"] == "single" else [2, 3],
            required=[[0, 0]],
            cited=[[0, 0]],
        )
    data = dict(protocol=spec, rows=rows, summary=rep.summarize(spec, rows))
    verify(spec, data)
    rows[0]["prompt"] += 1
    with pytest.raises(ValueError):
        verify(spec, data)
