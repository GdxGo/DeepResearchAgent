import asyncio
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import AIMessage

from deep_research_agent.knowledge.schemas import Collections
from deep_research_agent.mcp_integration.agent import ToolTask, run_tools
from deep_research_agent.mcp_integration.reliability import ToolFailure
from scripts.benchmark_tools import score


def invoke(name, **args):
    return AIMessage(content="", tool_calls=[dict(name=name, args=args, id="1")])


async def run(*messages, client=None, **limits):
    model = AsyncMock()
    model.ainvoke.side_effect = [*messages, AIMessage(content="done")]
    return await run_tools(client or AsyncMock(), model, ToolTask(question="hello", **limits))


@pytest.mark.parametrize(
    "attempt",
    [
        invoke("delete"),
        invoke("list_versions", collection="private"),
        invoke("search_knowledge", query="abc", top_k=6),
        invoke("search_knowledge", query="abc", index_version="a" * 64),
        invoke("get_evidence", ref=99),
        invoke("get_document", ref=1),
    ],
)
async def test_out_of_scope(attempt):
    client = AsyncMock()
    data = await run(attempt, client=client)
    assert data["steps"][0]["status"] == "invalid"
    client.call.assert_not_awaited()


async def test_duplicate_and_collection_filter():
    client = AsyncMock()
    client.call.return_value = Collections(collections=["private", "default"])
    model = AsyncMock()
    action = invoke("list_collections")
    model.ainvoke.side_effect = [action, action, AIMessage(content="done")]
    result = await run_tools(client, model, ToolTask(question="列出集合"))
    assert "private" not in str(model.ainvoke.call_args)
    assert result["steps"][-1]["status"] == "duplicate"
    client.call.assert_awaited_once()


async def test_retry_failed_step():
    client = AsyncMock()
    client.call.side_effect = [ToolFailure(), Collections(collections=["default"])]
    msg = invoke("list_collections")
    result = await run(msg, msg, client=client)
    assert [s["status"] for s in result["steps"]] == ["failed", "success"]


async def test_model_call_cap():
    result = await run(invoke("list_collections"), max_model_calls=1)
    assert result["stop"] == "budget" and result["model_calls"] == 1
    assert not result["steps"]


async def test_over_budget_batch():
    action = invoke("list_collections")
    action.tool_calls.append(dict(name="get_index_stats", args={}, id="2"))
    result = await run(action, max_tools=1)
    assert not result["steps"] and result["answer"] == "ABSTAIN"


async def test_timeout():
    model = AsyncMock()

    async def slow(messages):
        await asyncio.Event().wait()

    model.ainvoke.side_effect = slow
    with pytest.raises(TimeoutError):
        await run_tools(AsyncMock(), model, ToolTask(question="hi", timeout_seconds=0.03))


def test_wrong_params_and_answer_are_distinct():
    case = dict(
        id="p",
        category="parameter",
        expected=["search_knowledge"],
        params={"top_k": 2},
        answer="42",
    )
    result = dict(
        steps=[dict(tool="search_knowledge", params={"top_k": 1}, status="success")],
        stop="final",
        answer="42",
        tokens=1,
        model_calls=2,
    )
    row = score(case, result, ["q"], True)
    assert row["selection"] and row["answer_match"] and not row["parameters"] and not row["passed"]
    result["steps"][0]["params"]["top_k"] = 2
    result["answer"] = "41"
    row = score(case, result, ["q"], True)
    assert row["selection"] and not row["answer_match"] and row["parameters"] and not row["passed"]


async def test_chat_wire_contract(monkeypatch):
    import json

    import httpx2 as httpx

    from deep_research_agent.config import Settings
    from deep_research_agent.mcp_integration.agent import tool_model

    async def send(self, request, **kwargs):
        body = json.loads(request.content)
        assert len(body["tools"]) == 6 and body["thinking"]["type"] == "disabled"
        assert body.get("max_completion_tokens") == 350 or body.get("max_tokens") == 350
        final = body["messages"][-1]["role"] == "tool"
        if final:
            assert body["messages"][-1]["tool_call_id"] == "id-1"
            message = dict(role="assistant", content="default")
        else:
            function = dict(name="list_collections", arguments="{}")
            message = dict(
                role="assistant",
                content=None,
                tool_calls=[dict(id="id-1", type="function", function=function)],
            )
        return httpx.Response(
            200,
            request=request,
            json=dict(
                id="mock",
                created=1,
                object="chat.completion",
                model="offline",
                choices=[
                    dict(index=0, message=message, finish_reason="stop" if final else "tool_calls")
                ],
            ),
        )

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    settings = Settings(
        _env_file=None,
        openai_api_key="test-only",
        openai_model="offline",
        openai_base_url="https://api.deepseek.com",
    )
    client = AsyncMock()
    client.call.return_value = Collections(collections=["default"])
    report = await run_tools(client, tool_model(settings), ToolTask(question="集合列表"))
    assert report["model_calls"] == 2 and report["answer"] == "default"
    client.call.assert_awaited_once_with("list_collections")
