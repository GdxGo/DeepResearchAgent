"""Local Streamable HTTP endpoint, shared by the CLI and the Docker service."""

import secrets
from contextlib import asynccontextmanager
from urllib.parse import urlsplit

from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.server.transport_security import TransportSecuritySettings
from starlette.applications import Starlette
from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.routing import Route

from deep_research_agent.config import Settings
from deep_research_agent.knowledge.direct import DirectKnowledgeBackend
from deep_research_agent.knowledge.schemas import Empty


def bearer(settings: Settings):
    token = settings.mcp_token.get_secret_value()
    if len(token) < 32 or not token.isascii() or not token.isprintable() or " " in token:
        raise ValueError("DRA_MCP_TOKEN requires at least 32 printable ASCII characters, no spaces")
    return "Bearer " + token


def check_url(url):
    parts = urlsplit(url)
    if (
        not parts.hostname
        or parts.username is not None
        or parts.query
        or parts.fragment
        or parts.scheme not in {"http", "https"}
        or (
            parts.scheme == "http"
            and parts.hostname not in {"127.0.0.1", "localhost", "::1", "knowledge-mcp"}
        )
    ):
        raise ValueError("Use loopback, the local Compose service, or HTTPS for MCP")


class ProtectedEndpoint:
    def __init__(self, manager, secret):
        self.manager = manager
        self.secret = secret.encode()

    async def __call__(self, scope, receive, send):
        values = Headers(scope=scope).getlist("authorization")
        if len(values) != 1 or not secrets.compare_digest(values[0].encode(), self.secret):
            response = JSONResponse(
                {"error": "unauthorized"}, 401, headers={"WWW-Authenticate": "Bearer"}
            )
            return await response(scope, receive, send)
        return await self.manager.handle_request(scope, receive, send)


def create_app(settings: Settings, backend=None):
    from deep_research_agent.mcp_server import build_server

    token = bearer(settings)
    backend = backend or DirectKnowledgeBackend.from_settings(settings, scoped=True)
    security = TransportSecuritySettings(
        allowed_hosts=["localhost:*", "127.0.0.1:*", "[::1]:*", "knowledge-mcp:8001"],
        allowed_origins=["http://localhost:*", "http://127.0.0.1:*", "http://[::1]:*"],
    )
    manager = StreamableHTTPSessionManager(
        build_server(backend),
        stateless=True,
        json_response=True,
        security_settings=security,
        max_request_body_size=262144,
    )

    @asynccontextmanager
    async def lifespan(app):
        try:
            async with manager.run():
                yield
        finally:
            await backend.close()

    async def health(request):
        try:
            await backend.list_collections(Empty())
        except Exception:
            return JSONResponse({"status": "unavailable"}, 503)
        return JSONResponse({"status": "ok"})

    return Starlette(
        lifespan=lifespan,
        routes=[
            Route("/health", health),
            Route("/mcp", ProtectedEndpoint(manager, token), methods=["GET", "POST", "DELETE"]),
        ],
    )
