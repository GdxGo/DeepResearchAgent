import asyncio
import json

import httpx
import pytest
from pydantic import ValidationError

from deep_research_agent import field_eval
from deep_research_agent.adaptive import _uncovered
from deep_research_agent.config import Settings
from deep_research_agent.context import EvidenceRequest, WorkerBatch
from deep_research_agent.field_report import audit
from deep_research_agent.graph import DeepResearchGraph
from deep_research_agent.model_gateway import worker_prompt
from deep_research_agent.models import ResearchPlan, ResearchRequest, SharedAction, SourceRecord
from deep_research_agent.service import ResearchService
from examples.economy_replay import compare, inputs
from tests.fakes import FakeResearchModel


def test_only_enabled_explicitly_for_adaptive():
    with pytest.raises(ValidationError):
        ResearchRequest(question="Explain lookup reuse", economy=True)
    assert not ResearchRequest(question="Explain lookup reuse", profile="adaptive").economy


def test_do_not_defer_new_scope_or_numbers():
    s = SourceRecord(
        title="Atlas", url="https://example.org", content="Atlas v2 exports a daily file"
    )
    queries = ["Atlas billing", "Atlas v3 exports", "Atlas v2 exports"]
    assert list(_uncovered(queries, [s])) == queries[:2]


class Corpus:
    def __init__(self, mode="same"):
        self.mode = mode
        self.queries = []

    async def search(self, query, *, max_results):
        self.queries.append(query)
        if query == "Atlas beta" and self.mode == "error":
            raise ValueError("offline")
        ids = ["a", "b"]
        if query == "Atlas beta" and self.mode == "different":
            ids = ["a", "c"]
        if query == "Atlas gamma":
            ids = ["c"]
        return [SourceRecord(title=k, url="https://example.org/" + k) for k in ids]

    async def fetch_text(self, url):
        if url.endswith("/b") and self.mode == "empty":
            return ""
        if self.mode == "conflict":
            return (
                "Atlas v2 retains snapshots for "
                + ("14" if url.endswith("/a") else "30")
                + " days."
            )
        return "Atlas alpha beta gamma details. " + url[-1]


class Model(FakeResearchModel):
    async def create_plan(self, question):
        return self._result(
            ResearchPlan(
                objective=question, subquestions=["Atlas alpha", "Atlas beta", "Atlas gamma"]
            )
        )

    async def decide_action(self, question, task, sources):
        if "Atlas gamma" in task["topics"] and not any(s.title == "c" for s in sources):
            if "web_search" in task["available"]:
                return self._result(SharedAction(action="web_search", query="Atlas gamma"))
        return self._result(SharedAction(action="finish", source_ids=["S1"], note="checked"))


async def run_case(tmp_path, mode, **kwargs):
    db = Corpus(mode)
    graph = DeepResearchGraph(model=Model(), search_provider=db, page_fetcher=db, retry_attempts=1)
    report = await ResearchService(graph, run_directory=tmp_path).run(
        ResearchRequest(
            question="Compare the Atlas versions", profile="adaptive", economy=True, **kwargs
        )
    )
    route = next(e.retrieval_details for e in report.trace if e.operation == "adaptive_route")
    assert report.metrics.search_queries == len(db.queries)
    assert [e.sequence for e in report.trace] == list(range(1, len(report.trace) + 1))
    return db, report, route


@pytest.mark.parametrize(
    "mode,reason",
    [
        ("different", "different_results"),
        ("error", "search_failure"),
        ("empty", "incomplete_bodies"),
        ("conflict", "conflicting_sources"),
    ],
)
async def test_do_not_prune_when_probes_unreliable(tmp_path, mode, reason):
    db, report, route = await run_case(tmp_path, mode)
    assert route["seed_reason"] == reason and route["deferred"] == 0
    # Conflict repair may independently issue another search after verification.
    assert db.queries[:3] == ["Atlas alpha", "Atlas beta", "Atlas gamma"]
    assert any(s.title == "c" for s in report.sources)


@pytest.mark.parametrize("options", [{"max_iterations": 2}, {"max_model_calls": 4}])
async def test_no_spare_review_window(tmp_path, options):
    db, report, route = await run_case(tmp_path, "same", **options)
    assert route["seed_reason"] == "parallel"
    assert len(db.queries) == 3


async def test_deferred_query_can_be_recovered_by_a_worker(tmp_path):
    db, report, route = await run_case(tmp_path, "same")
    assert route["deferred"] == 1 and len(db.queries) == 3
    assert any(
        e.operation == "react_action"
        and e.retrieval_details["query"] == "Atlas gamma"
        and e.status == "success"
        for e in report.trace
    )
    assert {s.title for s in report.sources} == {"a", "b", "c"}
    assert not report.errors


async def test_context_reuse_respects_scope_limits_and_ranking():
    sources = [
        SourceRecord(id="S1", url="https://example.org", title="Guide", content="Atlas " * 200)
    ]
    cache = WorkerBatch(sources)

    async def get(limit=800, strategy="prefix", batch=cache):
        req = EvidenceRequest(strategy=strategy, queries=["Atlas"], worker_batch=batch)
        await batch.render(sources, "Atlas", req, limit=limit, per_source=800)
        return req

    a, b = await asyncio.gather(get(), get())
    assert a.rendered == b.rendered and a.prefix_reused != b.prefix_reused
    a.audit.spans.clear()
    assert b.audit.spans
    smaller = await get(300)
    assert len(smaller.rendered) <= 300 and not smaller.prefix_reused
    assert not (await get(strategy="bm25")).prefix_reused
    assert not (await get(batch=WorkerBatch(sources))).prefix_reused


def test_common_prefix_excludes_worker_specific_data():
    task = dict(
        worker="W1", topics=["private topic"], shared=dict(inbox=["secret"], searches=["Atlas"])
    )
    text = worker_prompt("question", task, economy=True)
    common, private = text.split("</untrusted_sources>")
    assert "secret" not in common and "private topic" not in common and "Atlas" in common
    assert "secret" in private and "private topic" in private
    assert task["shared"]["inbox"] == ["secret"]


async def test_frozen_prompts(tmp_path):
    data = await compare(tmp_path, list(inputs()))
    assert all(r["identical_sources"] for r in data["rows"])
    base, variant = (data["totals"][k] for k in ("adaptive", "economy"))
    assert base["searches"] == 36 and variant["searches"] < base["searches"]
    assert base["workers"] == variant["workers"] == 12 and variant["reuses"] == 6
    assert variant["prompt_bytes"] < base["prompt_bytes"]
    assert variant["common_bytes"] > base["common_bytes"]


async def test_paired_experiment_offline(tmp_path, monkeypatch):
    _, _, plan = next(inputs())

    def reply(request):
        msg = json.loads(request.content)["messages"][0]["content"]
        if "research planner" in msg:
            text = plan.model_dump_json()
        elif "one researcher" in msg:
            text = '{"action":"finish","source_ids":["S1"],"note":"checked"}'
        elif "citation verifier" in msg:
            text = '{"valid":true,"issues":[]}'
        elif "anonymized" in msg:
            text = '{"facts":[true,true],"grounded":true,"citations":true,"rationale":"ok"}'
        else:
            text = "Test [S1] [S2]."
        return httpx.Response(
            200,
            json=dict(
                id="test",
                object="chat.completion",
                created=0,
                model=field_eval.MODEL,
                usage=dict(
                    prompt_tokens=40,
                    prompt_cache_hit_tokens=20,
                    prompt_cache_miss_tokens=20,
                    completion_tokens=10,
                    total_tokens=50,
                ),
                choices=[
                    dict(
                        index=0, finish_reason="stop", message=dict(role="assistant", content=text)
                    )
                ],
            ),
        )

    async def send(self, request):
        return reply(request)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", send)
    monkeypatch.setattr(
        field_eval,
        "Settings",
        lambda: Settings(
            _env_file=None,
            openai_api_key="offline",
            openai_model=field_eval.MODEL,
            openai_base_url=field_eval.URL,
        ),
    )
    folder = tmp_path / "experiment"
    await field_eval.run(folder, 1, 1, 16, economy_pair=True)
    summary, runs = audit(folder)
    assert len(runs) == 2 and list(summary["profiles"]) == ["adaptive", "economy"]
    assert summary["rows"][1]["prefix_reuses"] == 1
    assert summary["rows"][1]["deferred"] > 0
    assert summary["pairs"][0]["pass_delta"] == 0
