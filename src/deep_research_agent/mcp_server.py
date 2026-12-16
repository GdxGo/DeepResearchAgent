"""Standard input/output is reserved for the protocol. No model or web credentials required."""

import argparse
import asyncio
import json
import sys
from contextlib import suppress
from importlib import import_module
from time import perf_counter

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import CallToolResult, TextContent, Tool, ToolAnnotations
from pydantic import ValidationError
from sqlalchemy.exc import OperationalError

from deep_research_agent.config import Settings
from deep_research_agent.knowledge.direct import DirectKnowledgeBackend
from deep_research_agent.mcp_integration.tools import TOOLS


def build_server(backend: DirectKnowledgeBackend):
    app = Server("DeepResearchKnowledge")
    definitions = [
        Tool(
            name=name,
            description=spec.description,
            inputSchema=spec.request.model_json_schema(),
            outputSchema=spec.response.model_json_schema(mode="serialization"),
            annotations=ToolAnnotations(
                readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False
            ),
        )
        for name, spec in TOOLS.items()
    ]

    @app.list_tools()
    async def list_tools():
        return definitions

    @app.call_tool(validate_input=False)
    async def call_tool(name, arguments):
        # Pydantic also checks cross-field constraints. Do not echo validation input or DB errors.
        start = perf_counter()
        try:
            spec = TOOLS[name]
            request = spec.request.model_validate(arguments)
            handler = backend.search if name == "search_knowledge" else getattr(backend, name)
            result = await handler(request)
            data = spec.response.model_validate(result).model_dump(mode="json")
            return CallToolResult(
                structuredContent=data,
                content=[TextContent(type="text", text=json.dumps(data, ensure_ascii=False))],
                _meta={"server_ms": round((perf_counter() - start) * 1000, 3)},
            )
        except ValidationError:
            code = "invalid_arguments"
        except (PermissionError, LookupError, FileNotFoundError):
            code = "unavailable"
        except ValueError:
            code = "invalid_version_or_range"
        except (TimeoutError, OperationalError):
            code = "transient"
        except Exception:
            code = "knowledge_error"
        return CallToolResult(isError=True, content=[TextContent(type="text", text=code)])

    return app


async def serve():
    # On Windows, loading the BLAS DLL after the SDK starts its blocking stdin
    # reader can stall the first E5 call. Load before starting the transport.
    if sys.platform == "win32":
        with suppress(ImportError, OSError):
            import_module("scipy.linalg")
    settings = Settings()
    backend = DirectKnowledgeBackend.from_settings(settings, scoped=True)
    app = build_server(backend)
    try:
        async with stdio_server() as (read, write):
            await app.run(read, write, app.create_initialization_options())
    finally:
        await backend.close()


def main():
    parser = argparse.ArgumentParser(description="Read-only knowledge MCP")
    parser.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()
    if args.transport == "http":
        import uvicorn

        from deep_research_agent.mcp_integration.http import create_app

        uvicorn.run(create_app(Settings()), host=args.host, port=args.port, access_log=False)
    else:
        asyncio.run(serve())


if __name__ == "__main__":
    main()
