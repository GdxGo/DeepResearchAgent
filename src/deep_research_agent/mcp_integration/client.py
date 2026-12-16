"""Shared STDIO or Streamable HTTP session. One owner task manages AnyIO scopes."""

import asyncio
import json
import os
import sys
from contextlib import asynccontextmanager
from time import perf_counter

import anyio
import httpx
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.exceptions import McpError
from mcp.types import CONNECTION_CLOSED, PaginatedRequestParams

from deep_research_agent.config import Settings
from deep_research_agent.knowledge.backend import record_tool

from .http import bearer, check_url
from .reliability import Circuit, ToolFailure, TransientFailure
from .tools import TOOLS


def _permanent(exc):
    if isinstance(exc, BaseExceptionGroup):
        return any(_permanent(e) for e in exc.exceptions)
    return isinstance(exc, ToolFailure) or (
        isinstance(exc, httpx.HTTPStatusError)
        and 400 <= exc.response.status_code < 500
        and exc.response.status_code not in (408, 429)
    )


def parameters(settings: Settings):
    # SDK forwards only its platform defaults. Let the server read its own .env in cwd.
    env = {k: v for k, v in os.environ.items() if k.startswith("DRA_KB_") and k != "DRA_KB_BACKEND"}
    env.update(DRA_MCP_COLLECTIONS=settings.mcp_collections, HF_HUB_OFFLINE="1", PYTHONUTF8="1")
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "deep_research_agent.mcp_server"],
        cwd=str(settings.mcp_server_root.resolve()),
        env=env,
    )


class KnowledgeClient:
    def __init__(self, settings: Settings, *, server=None):
        self.backend = "mcp_http" if settings.kb_backend == "mcp_http" else "mcp_stdio"
        self.server = None
        if self.backend == "mcp_http":
            check_url(settings.mcp_url)
            self.url = settings.mcp_url
            self._auth = bearer(settings)
        else:
            self.server = server or parameters(settings)
        self.retries = settings.mcp_max_retries
        self.circuit = Circuit(settings.mcp_failure_threshold, settings.mcp_reset_seconds)
        self._lock = asyncio.Lock()
        self._blocked = False
        self._closed = False
        self.timeout = settings.mcp_timeout_seconds
        self.slots = asyncio.Semaphore(settings.mcp_max_concurrency)
        self.tools = {}
        self._session = None
        self._task = None
        self._stop = asyncio.Event()
        self._ready = asyncio.Event()

    @asynccontextmanager
    async def _streams(self):
        if self.server is not None:
            async with stdio_client(self.server) as streams:
                yield streams
            return

        async def classify(response):
            if 400 <= response.status_code < 500 and response.status_code not in (408, 429):
                self._blocked = True

        async with httpx.AsyncClient(
            headers={"Authorization": self._auth},
            timeout=self.timeout,
            trust_env=False,
            follow_redirects=False,
            event_hooks={"response": [classify]},
        ) as http:
            async with streamable_http_client(
                self.url, http_client=http, terminate_on_close=False
            ) as streams:
                yield streams[:2]

    async def _own(self):
        try:
            async with self._streams() as streams, ClientSession(*streams) as session:
                async with asyncio.timeout(self.timeout):
                    await session.initialize()
                    tools = {}
                    cursor = None
                    while True:
                        page = await session.list_tools(
                            params=PaginatedRequestParams(cursor=cursor)
                        )
                        tools.update({t.name: t for t in page.tools})
                        cursor = page.nextCursor
                        if not cursor:
                            break
                    for name, spec in TOOLS.items():
                        tool = tools.get(name)
                        if (
                            not tool
                            or not tool.outputSchema
                            or not tool.annotations
                            or not tool.annotations.readOnlyHint
                        ):
                            raise ToolFailure("Missing read-only tool or output schema")
                        expected = spec.request.model_json_schema()
                        if (
                            tool.inputSchema.get("properties", {}) != expected["properties"]
                            or set(tool.inputSchema.get("required", []))
                            != set(expected.get("required", []))
                            or tool.inputSchema.get("additionalProperties") is not False
                        ):
                            raise ToolFailure("Incompatible tool contract")
                    self.tools = tools
                    self._session = session
                    self._ready.set()
                await self._stop.wait()
        except Exception as exc:
            self._blocked = self._blocked or _permanent(exc)
        finally:
            self._session = None
            self._ready.set()

    async def connect(self):
        async with self._lock:
            if self._closed or self._blocked:
                raise ToolFailure("MCP client closed or denied")
            if self._task is None or self._task.done():
                self._stop = asyncio.Event()
                self._ready = asyncio.Event()
                self._task = asyncio.create_task(self._own(), name=self.backend)
            async with asyncio.timeout(self.timeout):
                await self._ready.wait()
            if self._blocked:
                raise ToolFailure("MCP access denied or incompatible contract")
            if self._session is None:
                raise TransientFailure("MCP connection unavailable")
            return self._session

    async def _disconnect(self, session):
        async with self._lock:
            if session is self._session and self._task:
                self._stop.set()
                if not self._ready.is_set():
                    self._task.cancel()
                await asyncio.gather(self._task, return_exceptions=True)

    async def _invoke(self, name, payload):
        session = await self.connect()
        try:
            result = await session.call_tool(name, payload)
        except (
            McpError,
            httpx.TransportError,
            anyio.ClosedResourceError,
            anyio.BrokenResourceError,
            OSError,
        ) as exc:
            if isinstance(exc, McpError) and exc.error.code != CONNECTION_CLOSED:
                raise ToolFailure("MCP protocol rejected request") from None
            await self._disconnect(session)
            if self._blocked:
                raise ToolFailure("MCP authorization rejected") from None
            raise TransientFailure("MCP connection lost") from None
        if result.isError or result.structuredContent is None:
            if result.content and getattr(result.content[0], "text", "") == "transient":
                raise TransientFailure("Knowledge service temporarily unavailable")
            raise ToolFailure(f"{name} rejected by knowledge server")
        return result

    async def call(self, name: str, **arguments):
        start = perf_counter()
        status = "error"
        info = dict(
            transport=self.backend.removeprefix("mcp_"),
            retry_count=0,
            request_bytes=0,
            response_bytes=0,
            server_ms=None,
        )
        probe = None
        try:
            spec = TOOLS[name]
            payload = spec.request.model_validate(arguments).model_dump(mode="json")
            info["request_bytes"] = len(json.dumps(payload, ensure_ascii=False).encode())
            async with asyncio.timeout(self.timeout), self.slots:
                info["queue_ms"] = round((perf_counter() - start) * 1000, 3)
                probe = self.circuit.enter()
                for attempt in range(self.retries + 1):
                    info["retry_count"] = attempt
                    try:
                        result = await self._invoke(name, payload)
                        break
                    except TransientFailure:
                        if attempt == self.retries or probe:
                            raise
                        await asyncio.sleep(0.1 * 2**attempt)
                response = spec.response.model_validate(result.structuredContent)
                info["response_bytes"] = len(response.model_dump_json().encode())
                elapsed = (result.meta or {}).get("server_ms")
                if isinstance(elapsed, (int, float)) and 0 <= elapsed <= 1e8:
                    info["server_ms"] = elapsed
                if name == "search_knowledge":
                    info.update(
                        cache_hits=response.details.get("cache_hits", 0),
                        fallback=bool(response.details.get("fallback")),
                        result_count=len(response.hits),
                    )
                status = "success"
                return response
        except BaseException as exc:
            info["error_type"] = type(exc).__name__
            raise
        finally:
            if probe is not None:
                failed = info.get("error_type") in {"TimeoutError", "TransientFailure"}
                if status == "success" or failed or probe:
                    self.circuit.finish(probe, failed or status != "success")
            record_tool(name, (perf_counter() - start) * 1000, status, **info)

    async def close(self):
        self._closed = True
        await self._disconnect(self._session)

    async def __aenter__(self):
        try:
            await self.connect()
        except BaseException:
            await self.close()
            raise
        return self

    async def __aexit__(self, *exc):
        await self.close()
