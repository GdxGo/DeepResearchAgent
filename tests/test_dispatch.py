import asyncio
import json

import httpx
import pytest

from deep_research_agent import dispatch as d
from deep_research_agent import hotpot as h
from tests.test_hotpot import item


def case(i=0):
    row = item(i)
    row["context"]["title"] += ["Other", "New York", "James Doe", "Later"]
    row["context"]["sentences"] += [["other"], ["city"], ["person"], ["last"]]
    return row


def task():
    data = h.inputs(case())
    data["order"] = list(range(10))
    data["pages"][4]["sentences"] = [(0, "James Doe was elected.")]
    return data


def test_holdout_separate_and_counterbalanced():
    rows = [case(i) for i in range(60)]
    held = d.select(rows)
    assert held == d.select(rows[::-1]) and len(held) == 24
    assert not {c["id"] for c in held} & {c["id"] for c in h.sample(rows)}
    assert len(list(h.schedule(held, d.ARMS))) == 72
    assert d.protocol(held)["cap"] == 216
    with pytest.raises(ValueError):
        d.select(rows[:32])


def test_dynamic_follows_link_without_reading_unselected_body():
    data = task()
    data["pages"][2]["sentences"] = [(0, "New York")]
    old = d.allocate(data, "team", [4, 4])
    new = d.allocate(data, "dynamic", [4, 4])
    assert old["pages"] == [0, 1, 4, 2]
    assert new["pages"] == [0, 1, 4, 8]
    assert new["reasons"] == ["accept", "duplicate"]
    assert new["routes"] == ["worker", "link"]
    assert new["links"] == [None, 4]
    assert new["fallbacks"] == 1
    data["pages"][4]["sentences"] = [(0, "James Doerr")]
    assert d.allocate(data, "dynamic", [4, 4])["pages"] == [0, 1, 4, 2]


def test_preserve_valid_reservation_before_reassigning_invalid_slot():
    data = task()
    new = d.allocate(data, "dynamic", [0, 2])
    assert new["pages"] == [0, 1, 3, 2]
    assert new["reasons"] == ["seed", "accept"]
    assert d.allocate(data, "team", [0, 2])["pages"] == [0, 1, 2, 3]
    new = d.allocate(data, "dynamic", [None, 4])
    assert new["pages"] == [0, 1, 8, 4]
    assert new["links"] == [4, None]
    assert d.allocate(data, "dynamic", [4, 7])["pages"] == [0, 1, 4, 7]


@pytest.mark.parametrize("arm", d.ARMS)
async def test_parallel_contexts_and_budget(arm):
    requests = {}
    ready = asyncio.Event()

    async def ask(role, payload):
        assert "gold secret" not in json.dumps(payload)
        requests[role] = payload
        if role == "answer":
            return {"answer": "ok", "support": [[0, 0]]}
        if len(requests) == 2:
            ready.set()
        await asyncio.wait_for(ready.wait(), 2)
        return {"read": 4}

    result = await d.solve(task(), arm, ask)
    assert len(requests) == 3
    pools = [{p[0] for p in requests[role]["available"]} for role in ("entity", "relation")]
    assert set.union(*pools) == set(range(2, 10))
    if arm == "split":
        assert not set.intersection(*pools)
        assert result["pages"] == [0, 1, 4, 3]
        assert result["reasons"] == ["accept", "outside"]
    else:
        assert pools[0] == pools[1]
    assert [p["id"] for p in requests["answer"]["pages"]] == result["pages"]
    assert result["valid"]


@pytest.mark.parametrize("arm", d.ARMS)
def test_every_pair_of_bad_or_valid_choices_has_four_unique_pages(arm):
    data = task()
    for a in [None, True, -1, *range(11)]:
        for b in [None, False, -1, *range(11)]:
            pages = d.allocate(data, arm, [a, b])["pages"]
            assert len(set(pages)) == len(pages) == 4
            assert set(pages) <= set(range(10))


async def test_transport_enforces_cost_and_no_repeat(tmp_path):
    rows = d.select([case(i) for i in range(50)])

    async def reply(request):
        data = json.loads(request.content)
        assert "gold secret" not in str(data)
        msg = (
            {"answer": "gold secret", "support": [[0, 0], [1, 0]]}
            if data["max_tokens"] > 100
            else {"read": 4}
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
    args = ("dummy", httpx.MockTransport(reply))
    with pytest.raises(ValueError):
        await d.run(rows, dest, 217, *args)
    await d.run(rows, dest, 216, *args)
    assert len((dest / "requests.jsonl").read_text().splitlines()) == 432
    assert len((dest / "trials.jsonl").read_text().splitlines()) == 72
    with pytest.raises(FileExistsError):
        await d.run(rows, dest, 216, *args)


def test_exclude_incomplete_contexts_before_sampling():
    rows = [case(i) for i in range(60)]
    picked = d.select(rows)
    picked[0]["context"]["title"].pop()
    picked[0]["context"]["sentences"].pop()
    picked[1]["supporting_facts"]["sent_id"][0] = 99
    assert not d.eligible(picked[0]) and not d.eligible(picked[1])
    assert {r["id"] for r in d.select(rows)}.isdisjoint(r["id"] for r in picked[:2])
