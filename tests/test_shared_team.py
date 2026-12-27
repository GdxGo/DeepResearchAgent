import asyncio
import json
from functools import partial

import aiosqlite
import httpx
import pytest
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic import ValidationError

from deep_research_agent import model_gateway
from deep_research_agent.evaluation import EvaluationCase, score_report
from deep_research_agent.graph import DeepResearchGraph
from deep_research_agent.models import (
    PeerMessage,
    ResearchReport,
    ResearchRequest,
    SharedAction,
    SourceRecord,
    WorkerAction,
)
from deep_research_agent.service import ResearchService, checkpoint_serializer
from deep_research_agent.snapshots import Page, SnapshotStore
from deep_research_agent.team_memory import (
    acknowledge,
    conflict_issues,
    post,
    refresh,
    reopen,
    view,
)
from examples.shared_team_demo import QUESTION, DemoModel, Sources


def source(i, text, **kwargs):
    return SourceRecord(
        id=f"S{i}", url=f"https://example.org/{i}", title=str(i), content=text, **kwargs
    )


def request():
    return ResearchRequest(question=QUESTION, profile="shared_team")


def service(path, model=None, conn=None):
    corpus = Sources()
    graph = DeepResearchGraph(
        model=model or DemoModel(),
        search_provider=corpus,
        page_fetcher=corpus,
        snapshot_store=SnapshotStore(path / "snapshots"),
        checkpointer=AsyncSqliteSaver(conn, serde=checkpoint_serializer()) if conn else None,
    )
    return ResearchService(graph, run_directory=path, checkpoint_connection=conn)


@pytest.mark.parametrize(
    "left,right,expected",
    [
        ("未拆封商品七天内可以退款。", "未拆封商品7天内不可退款。", True),
        ("未拆封商品七天内可以退款。", "已拆封商品7天内不可退款。", False),
        ("未拆封商品可以退款。", "未拆封商品不可以退款？", False),
        ("未拆封商品可以退款。", "未拆封商品可能不可以退款。", False),
        ("未拆封商品可以退款。", "未拆封商品可以退款。", False),
        (
            "Atlas v2 retains snapshots for 30 days.",
            "Atlas v2 retains snapshots for 14 days.",
            True,
        ),
        (
            "Atlas v2 retains snapshots for 30 days.",
            "Atlas v3 retains snapshots for 14 days.",
            False,
        ),
        (
            "Atlas v2 retains snapshots for 30 days.",
            "Atlas v2 retains snapshots for 30.0 days.",
            False,
        ),
        (
            "Atlas v2 retains snapshots for 30 days.",
            "Atlas v2 retains snapshots for 30 hours.",
            False,
        ),
        ("专业版保留期限为15天。", "专业版保留期限为30天。", True),
        ("专业版保留期限为15天。", "专业版恢复时限为30天。", False),
    ],
)
def test_conservative_pairing(left, right, expected):
    board = refresh({}, [source(1, left), source(2, right)], None)
    assert bool(board["conflicts"]) is expected
    if expected:
        assert conflict_issues(board, {"S1"})[0].severity == "high"
        assert conflict_issues(board, {"S1", "S2"})[0].severity == "medium"
        assert not conflict_issues(board, {"S3"})


def test_snapshot_offsets_and_idempotence(tmp_path):
    store = SnapshotStore(tmp_path)
    text = "x" * 1300 + "。\n  未拆封商品可以退款。"
    key = store.save(Page(text=text))
    sources = [source(1, text[:512], snapshot_id=key), source(2, "未拆封商品禁止退款。")]
    board = refresh({}, sources, store)
    fact = board["conflicts"][0]["left"]
    assert text[fact["start"] : fact["end"]] == fact["quote"] == "未拆封商品可以退款"
    assert refresh(board, sources, store) == board
    (tmp_path / f"{key}.json").write_text("{}", encoding="utf8")
    assert not refresh({}, sources, store)["conflicts"]


def test_snippets_and_truncated_clauses_are_excluded():
    sources = [
        source(1, "商品不可以退款。"),
        source(2, "", snippet="商品可以退款。"),
        source(3, "商品可以退款", truncated_by=["characters"]),
    ]
    assert not refresh({}, sources, None)["conflicts"]


def test_message_delivery_scope_and_isolation():
    board = {}
    peers = {"W1", "W2", "W3"}
    m = PeerMessage(target="W2", text="Look again", source_ids=["S1"])
    assert post(board, m, "W1", peers, set(), 1) == "unknown message source"
    assert post(board, m, "W2", peers, {"S1"}, 1) == "invalid recipient"
    assert post(board, m, "W1", peers, {"S1"}, 1) is None
    assert post(board, m, "W1", peers, {"S1"}, 2) == "duplicate message"
    assert (
        post(board, PeerMessage(target="all", text="Compare dates"), "W2", peers, set(), 2) is None
    )
    incoming = view(board, "W2")["inbox"]
    assert [m["id"] for m in incoming] == ["M1"]
    assert [m["id"] for m in view(board, "W3")["inbox"]] == ["M2"]
    incoming[0]["text"] = "modified"
    assert board["messages"][0]["text"] == "Look again"
    acknowledge(board, "W2", incoming)
    acknowledge(board, "W2", incoming)
    assert board["messages"][0]["delivered"] == ["W2"]
    assert not view(board, "W2")["inbox"]


def test_reopen_only_once_and_only_with_budget():
    tasks = {"W1": {"status": "finished", "history": []}}
    board = refresh({}, [source(1, "商品可以退款。"), source(2, "商品禁止退款。")], None)
    board["findings"] = {"W1": {"source_ids": ["S1"]}}
    assert not reopen(board, tasks, 0, False)
    assert reopen(board, tasks, 0, True) == ["W1"]
    board["findings"] = {"W1": {"source_ids": ["S1"]}}
    assert not reopen(board, tasks, 0, True)


async def test_snapshot_after_sync_resumes_with_message_once(tmp_path):
    conn = aiosqlite.connect(tmp_path / "shared.sqlite")
    runner = service(tmp_path, conn=conn)
    count = 0

    async def pause(node):
        nonlocal count
        if node == "react":
            count += 1
            if count == 2:
                raise InterruptedError

    try:
        with pytest.raises(InterruptedError):
            await runner.run(request(), run_id="shared", progress_callback=pause)
        report = await runner.run(request(), run_id="shared", resume=True)
        assert report.citation_assessment.valid and not report.errors
        assert report.metrics.model_calls == 9 and report.metrics.search_queries == 3
        assert report.team_memory["messages"][0]["delivered"] == ["W1"]
        assert report.team_memory["findings"]["W1"]["source_ids"] == ["S1", "S3"]
        assert report.metrics.collaboration == dict(
            messages=1, deliveries=1, findings=2, conflicts=1, reopened=1
        )
        assert sum(e.operation == "team_message" for e in report.trace) == 1
        disk = ResearchReport.model_validate_json((tmp_path / "shared.json").read_bytes())
        assert disk.team_memory == report.team_memory
        case = EvaluationCase(id="atlas", question=QUESTION, category="test")
        assert score_report(case, request(), disk).collaboration == report.metrics.collaboration
    finally:
        await conn.close()


async def test_unilateral_answer_fails_verification(tmp_path):
    class OneSided(DemoModel):
        async def write_report(self, *args, **kwargs):
            return self._result("Retention is 30 days [S1].")

    report = await service(tmp_path, OneSided()).run(request())
    assert not report.citation_assessment.valid
    assert any(
        i.severity == "high" and i.citation_id == "S3" for i in report.citation_assessment.issues
    )


async def test_concurrent_runs_do_not_share_memory(tmp_path):
    runner = service(tmp_path)
    a, b = await asyncio.gather(runner.run(request()), runner.run(request()))
    assert a.run_id != b.run_id
    assert a.team_memory == b.team_memory
    a.team_memory["messages"].clear()
    assert len(b.team_memory["messages"]) == 1


async def test_gateway_message_schema_only_for_shared_mode(monkeypatch):
    payload = {
        "action": "web_search",
        "query": "atlas",
        "message": {"target": "all", "text": "check"},
    }
    with pytest.raises(ValidationError):
        WorkerAction(**payload)

    def capture(req):
        system = json.loads(req.content)["messages"][0]["content"]
        assert "PeerMessage" in system
        return httpx.Response(
            200,
            request=req,
            json={
                "id": "test",
                "model": "gpt-4.1-mini",
                "object": "chat.completion",
                "created": 0,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": json.dumps(payload)},
                    }
                ],
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(capture)) as client:
        monkeypatch.setattr(
            model_gateway, "ChatOpenAI", partial(ChatOpenAI, http_async_client=client)
        )
        model = model_gateway.OpenAICompatibleResearchModel(api_key="fake", model="gpt-4.1-mini")
        result = await model.decide_action(QUESTION, {"worker": "W1", "shared": {}}, [])
        assert result.output == SharedAction(**payload)
    assert result.usage.total_tokens == 0


async def test_next_round_delivers_message_and_finding_without_handoff(tmp_path):
    class Colleagues(DemoModel):
        async def decide_action(self, question, task, sources):
            who = task["worker"]
            board = task["shared"]
            if task["round"] == 1:
                action = SharedAction(action="web_search", query=task["topics"][0])
            elif task["round"] == 2:
                assert not board["findings"] and not board["inbox"]
                if who == "W1":
                    action = SharedAction(
                        action="finish",
                        source_ids=["S1"],
                        note="retention",
                        message=dict(target="W2", text="Check appendix", source_ids=["S1"]),
                    )
                else:
                    action = SharedAction(action="web_search", query="recovery")
            else:
                assert who == "W2" and task["previous_owner"] is None
                assert board["findings"][0]["note"] == "retention"
                assert board["inbox"][0]["text"] == "Check appendix"
                action = SharedAction(action="finish", note="recovery", source_ids=["S2"])
            return self._result(action)

        async def write_report(self, *args, **kwargs):
            return self._result("Retention 30 days [S1], recovery 48 hours [S2].")

    report = await service(tmp_path, Colleagues()).run(request())
    assert report.gap_analysis.enough_evidence and not report.errors
    assert report.metrics.collaboration["deliveries"] == 1
    assert report.metrics.collaboration["reopened"] == 0


async def test_other_profiles_do_not_publish_or_receive_messages(tmp_path):
    class NoBoard(DemoModel):
        async def decide_action(self, question, task, sources):
            assert "shared" not in task
            return self._result(WorkerAction(action="abstain", note="no data"))

    report = await service(tmp_path, NoBoard()).run(
        ResearchRequest(question=QUESTION, profile="react_team")
    )
    assert report.team_memory is None and not report.errors
    assert report.metrics.collaboration == {}
    assert not any(e.operation == "team_sync" for e in report.trace)
