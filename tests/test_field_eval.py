import asyncio
import json

import httpx
import pytest

from deep_research_agent.field_eval import (
    MODEL,
    URL,
    Dossier,
    Meter,
    cases,
    judge,
    material,
    plan,
    run,
)
from deep_research_agent.model_gateway import OpenAICompatibleResearchModel
from tests.test_evaluation import _report


def test_holdout_and_crossover():
    trials, manifest = plan(3, 2)
    assert manifest["max_requests"] == 96 and len(trials) == 12
    assert len(cases()) == 6
    assert not set(plan(3, 2, 3)[1]["cases"]) & set(manifest["cases"])
    with pytest.raises(ValueError):
        plan(3, 2, 4)
    for i in range(3):
        first = [p for r, c, p in trials if r == 1 and c.id == manifest["cases"][i]]
        second = [p for r, c, p in trials if r == 2 and c.id == manifest["cases"][i]]
        assert first == second[::-1] and len(set(first)) == 2
    with pytest.raises(ValueError):
        plan(3, 1)


async def test_budget_before_transport(tmp_path):
    for cap in (0, 95, 101):
        with pytest.raises(ValueError, match="cap"):
            await run(tmp_path / "blocked", 3, 2, cap)
    assert not (tmp_path / "blocked").exists()


async def test_meter_covers_sdk_and_judge(tmp_path):
    meter = Meter(tmp_path, 2)
    sent = []

    def respond(request):
        sent.append(request)
        plan_data = {"objective": "test", "subquestions": ["what?"]}
        verdict = {"facts": [True], "grounded": True, "citations": True, "rationale": "ok"}
        msg = json.dumps(plan_data if len(sent) == 1 else verdict)
        return httpx.Response(
            200,
            json={
                "id": "fixture",
                "object": "chat.completion",
                "created": 0,
                "model": MODEL,
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 3,
                    "total_tokens": 13,
                    "prompt_cache_hit_tokens": 2,
                    "prompt_cache_miss_tokens": 8,
                },
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": msg},
                    }
                ],
            },
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(respond),
        event_hooks={"request": [meter.before], "response": [meter.after]},
    ) as client:
        model = OpenAICompatibleResearchModel(
            api_key="private", model=MODEL, base_url=URL, http_async_client=client
        )
        meter.begin("trial", "research")
        assert (await model.create_plan("How does this work?")).usage.total_tokens == 13
        meter.begin("trial", "judge")
        assert (await judge(client, "private", {"checklist": ["what"]})).grounded
        meter.begin("next", "research")
        with pytest.raises(RuntimeError):
            await client.post(URL + "/chat/completions")
    assert len(sent) == meter.sent == 2
    ledger = meter.path.read_text(encoding="utf8")
    assert "private" not in ledger and "checklist" not in ledger
    assert [json.loads(x).get("hit") for x in ledger.splitlines()] == [None, 2, None, 2]


async def test_meter_blocks_concurrent_overruns(tmp_path):
    meter = Meter(tmp_path, 1)
    meter.begin("trial", "research")
    results = await asyncio.gather(
        *(meter.before(httpx.Request("POST", URL + "/chat/completions")) for _ in range(8)),
        return_exceptions=True,
    )
    assert meter.sent == 1 and sum(isinstance(r, RuntimeError) for r in results) == 7


async def test_case_isolation_and_blinding():
    case = cases()[0]
    corpus = Dossier(case.pages)
    sources = await corpus.search("unrelated", max_results=4)
    for i, s in enumerate(sources, 1):
        s.id = f"S{i}"
        s.content = await corpus.fetch_text(str(s.url))
    report = _report("Fact 1 [S1]. Fact 2 [S2].")
    report.sources = sources
    data, coverage, seen = material(case, report)
    assert coverage and seen == 3 and "profile" not in data and "run_id" not in data
    assert all("facts" not in vars(p) for p in corpus.pages.values())
    report.answer_markdown += " [S92]"
    assert not material(case, report)[1]
    report.answer_markdown = "Fact 1 [S1]. Fact 2 [S2]."
    report.sources[0].content = "wrong"
    assert not material(case, report)[1]


def bill(slot, **overrides):
    return dict(
        {
            "receive": slot,
            "model": MODEL,
            "status": 200,
            "prompt": 1000,
            "output": 100,
            "hit": 800,
            "miss": 200,
        },
        **overrides,
    )


def send(slot, utc="2026-12-27T13:45:00+00:00"):
    return dict(send=slot, utc=utc, role="research", trial="sample")


def test_response_order_and_cache_cost():
    from deep_research_agent.field_report import ledger, usage

    events = [send(1), send(2, "2026-12-28T02:10:00+00:00"), bill(2), bill(1)]
    data = usage(ledger(events, 2)[("sample", "research")])
    assert data["tokens"] == 2200 and data["peak_requests"] == 1
    assert data["usd"] == pytest.approx(3 * (800 * 0.003 + 200 * 0.15 + 100 * 0.60) / 1e6)


@pytest.mark.parametrize(
    "events",
    [
        [send(1)],
        [send(1), bill(1), bill(1)],
        [send(1), bill(1, miss=0)],
        [send(1), bill(1, hit=None)],
        [send(1), bill(1, status=429)],
        [send(2), bill(2)],
        [send(1), send(2), bill(1), bill(2)],
    ],
)
def test_incomplete_or_excess_usage_is_not_free(events):
    from deep_research_agent.field_report import ledger

    with pytest.raises(ValueError):
        ledger(events, 1)


@pytest.mark.parametrize(
    "text",
    [
        "{}",
        '{"facts":["false"],"grounded":true,"citations":true,"rationale":"x"}',
        '{"facts":[],"grounded":true,"citations":true,"rationale":"x"}',
    ],
)
async def test_judge_strict_schema_and_count(text):
    def respond(request):
        choice = dict(message=dict(content=text), finish_reason="stop")
        return httpx.Response(200, json={"choices": [choice]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        assert await judge(client, "fixture", {"checklist": ["x"]}) is None


def test_public_report_reconciles_without_credentials():
    from deep_research_agent.field_controls import controls
    from deep_research_agent.field_report import aggregate, published

    data = published()
    assert data["manifest"]["dataset_sha256"] == plan(3, 2)[1]["dataset_sha256"]
    assert data["manifest"]["judge_sha256"] == plan(3, 2)[1]["judge_sha256"]
    assert sum(t["requests"] for t in data["totals"].values()) == 93
    assert [r["name"] for r in data["controls"]] == [name for name, _, _ in controls()]
    assert "run_id" not in json.dumps(data) and "rationale" not in json.dumps(data)
    assert len(data["pairs"]) == 6
    with pytest.raises(ValueError, match="Incomplete"):
        aggregate(data["rows"][:-1])
    with pytest.raises(ValueError, match="Duplicate"):
        aggregate(data["rows"] + data["rows"][:1])
