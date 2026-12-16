"""An independent LLM routing experiment; normal research keeps deterministic routing."""

import argparse
import asyncio
import json

from deep_research_agent.config import Settings
from deep_research_agent.mcp_integration.agent import ToolTask, run_tools, tool_model
from deep_research_agent.mcp_integration.client import KnowledgeClient


async def run(args):
    settings = Settings(kb_backend=args.backend)
    model = tool_model(settings)
    task = ToolTask(question=args.question, collection=args.collection, max_tools=args.max_tools)
    async with KnowledgeClient(settings) as client:
        return await run_tools(client, model, task)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--collection", default="default")
    parser.add_argument("--backend", choices=("mcp_http", "mcp_stdio"), default="mcp_stdio")
    parser.add_argument("--max-tools", type=int, default=4)
    result = asyncio.run(run(parser.parse_args()))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
