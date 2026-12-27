import json
from functools import partial

import aiosqlite
import httpx
import pytest
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic import ValidationError

from deep_research_agent import model_gateway
from deep_research_agent.graph import DeepResearchGraph
from deep_research_agent.models import ResearchPlan, ResearchRequest, WorkerAction
from deep_research_agent.service import ResearchService, checkpoint_serializer
from examples.multi_agent_demo import Corpus
from examples.react_team_demo import DemoWorker
from tests.fakes import FakePageFetcher, FakeResearchModel, FakeSearchProvider
from tests.test_mcp import catalog as catalog
from tests.test_mcp import db as db
from tests.test_mcp import remote_for, requires_db

QUESTION = "Compare retention and recovery for Atlas v2."


def request(**options):
    return ResearchRequest(question=QUESTION, profile="react_team", **options)


async def run(tmp_path, model, **options):
    graph = DeepResearchGraph(
        model=model, search_provider=FakeSearchProvider(), page_fetcher=FakePageFetcher()
    )
    return await ResearchService(graph, run_directory=tmp_path).run(request(**options))


async def test_real_gateway_json_action(monkeypatch):
    def capture(request):
        payload = json.loads(request.content)
        assert payload["response_format"]["type"] == "json_object"
        assert "worker" in payload["messages"][1]["content"]
        return httpx.Response(
            200,
            request=request,
            json={
                "id": "test",
                "model": "gpt-4.1-mini",
                "object": "chat.completion",
                "created": 0,
                "usage": {"prompt_tokens": 22, "completion_tokens": 7, "total_tokens": 29},
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": json.dumps({"action": "search_knowledge", "query": "v2"}),
                        },
                    }
                ],
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(capture)) as client:
        monkeypatch.setattr(
            model_gateway, "ChatOpenAI", partial(ChatOpenAI, http_async_client=client)
        )
        model = model_gateway.OpenAICompatibleResearchModel(api_key="test", model="gpt-4.1-mini")
        result = await model.decide_action(QUESTION, {"worker": "W1"}, [])
        assert result.output.query == "v2"
        assert result.usage.total_tokens == 29


async def test_resume_after_handoff(tmp_path):
    conn = aiosqlite.connect(tmp_path / "react.sqlite")
    graph = DeepResearchGraph(
        model=DemoWorker(),
        search_provider=Corpus(),
        page_fetcher=Corpus(),
        checkpointer=AsyncSqliteSaver(conn, serde=checkpoint_serializer()),
    )
    service = ResearchService(graph, run_directory=tmp_path, checkpoint_connection=conn)
    rounds = 0

    async def pause(step):
        nonlocal rounds
        if step == "react":
            rounds += 1
            if rounds == 2:
                raise InterruptedError

    req = request(max_iterations=4)
    try:
        with pytest.raises(InterruptedError):
            await service.run(req, run_id="react", progress_callback=pause)
        report = await service.run(req, run_id="react", resume=True)
        assert not report.errors
        assert report.metrics.model_calls == 9
        assert report.metrics.search_queries == 3
        assert report.metrics.token_usage.input_tokens == 90
        assert report.gap_analysis.enough_evidence and report.citation_assessment.valid
        assert [e.sequence for e in report.trace] == list(range(1, len(report.trace) + 1))
        items = [e.retrieval_details for e in report.trace if e.operation == "react_action"]
        assert [(i["worker_id"], i["action"]) for i in items if i["task_id"] == "W1"] == [
            ("W1", "web_search"),
            ("W1", "handoff"),
            ("W2", "web_search"),
            ("W2", "finish"),
        ]
        assert "48 hours" in report.answer_markdown
    finally:
        await conn.close()


@pytest.mark.parametrize(
    "args",
    [
        dict(action="unknown"),
        dict(action="get_evidence", ref="K1", start=0),
        dict(action="handoff", target="W1"),
        dict(action="finish", note="unsupported"),
        dict(action="web_search", query="  "),
        dict(action="search_knowledge", query="x", collection="y"),
    ],
)
def test_reject_malformed_args(args):
    with pytest.raises(ValidationError):
        WorkerAction(**args)


class Script(FakeResearchModel):
    def __init__(self, decide):
        super().__init__()
        self.decide = decide

    async def decide_action(self, question, task, sources):
        return self._result(WorkerAction(**self.decide(task)))


@pytest.mark.parametrize("limit", [1, 3, 4, 5, 6, 12])
async def test_budget_and_duplicate_stop(tmp_path, limit):
    model = Script(
        lambda t: dict(
            action="web_search", query="Atlas    v2" if t["task_id"] == "W1" else "atlas V2"
        )
    )
    report = await run(tmp_path, model, max_model_calls=limit, max_iterations=5)
    assert report.metrics.model_calls <= limit
    assert report.metrics.search_queries == (1 if limit >= 5 else 0)
    assert not report.gap_analysis.enough_evidence
    assert not report.citation_assessment.valid
    assert report.iterations <= 3


async def test_fake_sources_and_handoff_cycles_are_blocked(tmp_path):
    def decide(t):
        if t["round"] == 1:
            return dict(action="web_search", query="first")
        if t["task_id"] == "W2":
            return dict(action="finish", source_ids=["S999"], note="made up")
        return dict(action="handoff", target="W2" if t["worker"] == "W1" else "W1", note="check")

    report = await run(tmp_path, Script(decide), max_iterations=5, max_model_calls=15)
    accepted = [e for e in report.trace if e.operation == "react_action" and e.status == "success"]
    assert [e.output_summary for e in accepted] == ["web_search", "handoff"]
    assert not report.gap_analysis.enough_evidence
    assert not report.citation_assessment.valid


async def test_worker_failure_and_partial_synthesis(tmp_path):
    def decide(t):
        if t["worker"] == "W1":
            raise ValueError("isolated")
        if not t["history"]:
            return dict(action="web_search", query="evaluation")
        return dict(action="finish", source_ids=["S1"], note="found")

    report = await run(tmp_path, Script(decide))
    assert report.errors and report.gap_analysis.coverage_score == 0.5
    assert report.gap_analysis.missing_topics == ["official architecture"]
    assert report.metrics.model_calls == 6
    assert report.citation_assessment.valid


async def test_knowledge_only_no_release_never_searches_web(tmp_path):
    report = await run(
        tmp_path,
        Script(lambda _: dict(action="web_search", query="forbidden")),
        knowledge_only=True,
    )
    assert report.metrics.search_queries == 0
    assert not report.sources and not report.citation_assessment.valid
    assert all(e.operation != "web_search" for e in report.trace)


@requires_db
async def test_mcp_search_read_and_finish(catalog, tmp_path):
    class Local(FakeResearchModel):
        async def create_plan(self, question):
            return self._result(ResearchPlan(objective=question, subquestions=["喂食时间"]))

        async def decide_action(self, question, task, sources):
            assert "web_search" not in task["available"]
            if task["round"] == 1:
                action = WorkerAction(action="search_knowledge", query="小猫")
            elif task["round"] == 2:
                assert task["catalog"]["K1"]["source"] == "S1"
                action = WorkerAction(action="get_evidence", ref="K1")
            else:
                text = task["history"][-1]["observation"]["excerpt"]
                assert "八点" in text
                action = WorkerAction(action="finish", note=text, source_ids=["S1"])
            return self._result(action)

    backend = remote_for(catalog, tmp_path)
    async with backend.client:
        graph = DeepResearchGraph(
            model=Local(),
            knowledge=backend,
            snapshot_store=backend.store,
            search_provider=None,
            page_fetcher=FakePageFetcher(),
        )
        report = await ResearchService(graph, run_directory=tmp_path).run(
            ResearchRequest(
                question="小猫一般几点喂食呢？",
                profile="react_team",
                knowledge_only=True,
                collection="test",
                retrieval="bm25",
                max_search_queries=1,
            )
        )
    assert not report.errors
    assert report.index_version == catalog[1]["index_version"]
    assert report.gap_analysis.enough_evidence
    assert report.metrics.knowledge_queries == 1 and report.metrics.search_queries == 0
    calls = [c["tool"] for e in report.trace for c in e.retrieval_details.get("mcp_calls", [])]
    assert {"search_knowledge", "get_evidence"} <= set(calls)
    assert len(calls) == report.metrics.mcp_calls


async def test_tight_budget_consolidates_topics_and_reserves_final_calls(tmp_path):
    def decide(t):
        assert len(t["topics"]) == 2
        if not t["history"]:
            return dict(action="web_search", query="two topics")
        assert set(t["available"]) == {"abstain", "finish"}
        return dict(action="finish", note="combined", source_ids=["S1"])

    report = await run(tmp_path, Script(decide), max_model_calls=5)
    assert not report.errors
    assert report.gap_analysis.enough_evidence and report.citation_assessment.valid
    assert report.metrics.model_calls == 5
    assert report.plan.completion_criteria == ["two supported dimensions"]


@requires_db
@pytest.mark.parametrize("budget", [1, 2])
async def test_mixed_queries_share_one_limit(catalog, tmp_path, budget):
    def decide(t):
        if not t["history"]:
            if t["worker"] == "W1":
                return dict(action="search_knowledge", query="小猫")
            return dict(action="web_search", query="other")
        return dict(action="finish", source_ids=["S1"], note="supported")

    graph = DeepResearchGraph(
        model=Script(decide),
        knowledge=catalog[0],
        snapshot_store=catalog[0].store,
        search_provider=FakeSearchProvider(),
        page_fetcher=FakePageFetcher(),
    )
    report = await ResearchService(graph, run_directory=tmp_path).run(
        request(collection="test", retrieval="bm25", max_search_queries=budget)
    )
    assert not report.errors
    assert report.metrics.knowledge_queries == 1
    assert report.metrics.search_queries == budget - 1
    assert report.gap_analysis.enough_evidence


async def test_independent_steps_execute_concurrently(tmp_path):
    import asyncio

    ready = asyncio.Event()
    actors = set()

    class Parallel(FakeResearchModel):
        async def decide_action(self, question, task, sources):
            actors.add(task["worker"])
            if len(actors) == 2:
                ready.set()
            await asyncio.wait_for(ready.wait(), 2)
            return self._result(WorkerAction(action="abstain", note="unsolved"))

    report = await run(tmp_path, Parallel())
    assert not report.errors
    assert actors == {"W1", "W2"}
    assert not report.citation_assessment.valid
    assert report.iterations == 1
