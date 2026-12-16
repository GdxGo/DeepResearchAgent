import asyncio
import socket
from unittest.mock import AsyncMock

import httpx
import pytest
import uvicorn
from mcp.types import CallToolResult

from deep_research_agent.config import Settings
from deep_research_agent.knowledge.backend import record_calls
from deep_research_agent.knowledge.schemas import Collections
from deep_research_agent.mcp_integration.client import KnowledgeClient
from deep_research_agent.mcp_integration.http import check_url, create_app
from deep_research_agent.mcp_integration.reliability import (
    Circuit,
    CircuitOpen,
    ToolFailure,
    TransientFailure,
)

TOKEN = "x" * 40


@pytest.mark.parametrize(
    "url",
    [
        "http://remote/mcp",
        "http://user@localhost/mcp",
        "ftp://localhost",
        "https://test/mcp?token=1",
        "https://test/mcp#x",
    ],
)
def test_unsafe_endpoint(url):
    with pytest.raises(ValueError):
        check_url(url)


@pytest.mark.parametrize("token", ["", "abc", "a " * 20])
def test_token_required(token):
    with pytest.raises(ValueError):
        create_app(Settings(mcp_token=token), AsyncMock())


async def test_http_policies():
    backend = AsyncMock()
    app = create_app(Settings(mcp_token=TOKEN), backend)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url="http://127.0.0.1:8001"
        ) as http,
    ):
        assert (await http.get("/health")).status_code == 200
        backend.list_collections.side_effect = RuntimeError("sensitive")
        error = await http.get("/health")
        assert error.status_code == 503 and "sensitive" not in error.text
        assert (await http.post("/mcp")).status_code == 401
        http.headers["Authorization"] = "Bearer wrong"
        assert (await http.post("/mcp")).status_code == 401
        http.headers["Authorization"] = "Bearer " + TOKEN
        assert (
            await http.post("/mcp", json={}, headers={"Host": "outside:8001"})
        ).status_code == 421
        assert (
            await http.post("/mcp", json={}, headers={"Origin": "https://outside"})
        ).status_code == 403
    backend.close.assert_awaited_once()


async def test_loopback_sdk_roundtrip():
    backend = AsyncMock()
    backend.list_collections.return_value = Collections(collections=["default"])
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}/mcp"
        settings = Settings(
            kb_backend="mcp_http", mcp_token=TOKEN, mcp_url=url, mcp_timeout_seconds=5
        )
        ready = asyncio.Event()

        class TestServer(uvicorn.Server):
            async def startup(self, sockets=None):
                await super().startup(sockets)
                ready.set()

        server = TestServer(
            uvicorn.Config(create_app(settings, backend), log_level="error", ws="none")
        )
        runner = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            async with asyncio.timeout(5):
                await ready.wait()
            async with KnowledgeClient(settings) as client:
                assert len(client.tools) == 6
                assert (await client.call("list_collections")).collections == ["default"]
            denied = KnowledgeClient(
                Settings(
                    kb_backend="mcp_http", mcp_token="y" * 40, mcp_url=url, mcp_timeout_seconds=3
                )
            )
            try:
                with pytest.raises(ToolFailure), record_calls() as trace:
                    await denied.call("list_collections")
                assert denied._blocked and trace[0]["retry_count"] == 0
            finally:
                await denied.close()
        finally:
            server.should_exit = True
            await runner


def test_half_open_has_one_probe():
    now = [1]
    breaker = Circuit(1, 5, clock=lambda: now[0])
    breaker.finish(breaker.enter(), True)
    with pytest.raises(CircuitOpen):
        breaker.enter()
    now[0] += 5
    assert breaker.enter()
    with pytest.raises(CircuitOpen):
        breaker.enter()
    breaker.finish(True, False)
    assert not breaker.enter()


async def test_transient_once_and_telemetry():
    client = KnowledgeClient(Settings(kb_backend="mcp_stdio", mcp_max_retries=1))
    response = CallToolResult(
        content=[], structuredContent={"collections": ["sensitive"]}, _meta={"server_ms": 1}
    )
    client._invoke = AsyncMock(side_effect=[TransientFailure(), response])
    with record_calls() as calls:
        await client.call("list_collections")
    (event,) = calls
    assert event["retry_count"] == 1 and event["status"] == "success" and event["server_ms"] == 1
    assert event["response_bytes"] > 0 and "sensitive" not in str(calls)


async def test_permanent_failure_not_retried():
    client = KnowledgeClient(Settings(kb_backend="mcp_stdio"))
    client._invoke = AsyncMock(side_effect=ToolFailure())
    with pytest.raises(ToolFailure):
        await client.call("list_collections")
    client._invoke.assert_awaited_once()
    assert client.circuit.failures == 0


async def test_timeout_opens_breaker():
    client = KnowledgeClient(
        Settings(kb_backend="mcp_stdio", mcp_failure_threshold=1, mcp_timeout_seconds=0.02)
    )

    async def block(*args):
        await asyncio.Event().wait()

    client._invoke = AsyncMock(side_effect=block)
    with pytest.raises(TimeoutError):
        await client.call("list_collections")
    with pytest.raises(CircuitOpen):
        await client.call("list_collections")
    client._invoke.assert_awaited_once()


async def test_cancel_releases_slot():
    client = KnowledgeClient(Settings(kb_backend="mcp_stdio", mcp_max_concurrency=1))
    entered = asyncio.Event()

    async def wait(*args):
        entered.set()
        await asyncio.Event().wait()

    client._invoke = wait
    task = asyncio.create_task(client.call("list_collections"))
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not client.slots.locked() and not client.circuit.failures
