"""Exercise tool sequences against synthetic dev data. Only --live invokes an LLM."""

import argparse
import asyncio
import json
from collections import Counter
from pathlib import Path

from langchain_core.messages import AIMessage

from deep_research_agent.config import Settings
from deep_research_agent.mcp_integration.agent import ToolTask, run_tools, tool_model
from deep_research_agent.mcp_integration.client import KnowledgeClient, ToolFailure

COLLECTION = "eval-v2-dev"
OUT = Path("data/evaluations/mcp")


class ObservedClient:
    def __init__(self, client, case):
        self.client = client
        self.fail_once = case["category"] == "recovery"
        self.queries = []

    async def call(self, name, **kwargs):
        if name == "search_knowledge":
            self.queries.append(kwargs["query"])
            if self.fail_once:
                self.fail_once = False
                raise ToolFailure("injected first fault")
        return await self.client.call(name, **kwargs)


class Scripted:
    """Replay the expected sequence to test execution, never score this as model quality."""

    def __init__(self, case):
        self.actions = iter(case["expected"])
        self.params = case["params"]
        self.num = 0

    async def ainvoke(self, messages):
        name = next(self.actions, None)
        if not name:
            return AIMessage(content="done")
        args = {}
        if name == "search_knowledge":
            args = {"query": self.params["keyword"]}
            for key in ("top_k", "retrieval"):
                if key in self.params:
                    args[key] = self.params[key]
        elif name == "list_versions":
            args = {"limit": self.params["limit"]}
        elif name in ("get_document", "get_evidence"):
            args = {"ref": self.params["ref"]}
        self.num += 1
        return AIMessage(content="", tool_calls=[dict(name=name, args=args, id=str(self.num))])


def score(case, result, queries, live):
    steps = result["steps"]
    names = [s["tool"] for s in steps]
    selection = names == case["expected"] and result["stop"] == "final"
    params = case["params"]
    valid = selection and all(s["status"] in ("success", "failed") for s in steps)
    for key, value in params.items():
        if key == "keyword":
            valid &= bool(queries) and all(value.casefold() in q.casefold() for q in queries)
        else:
            valid &= any(s.get("params", {}).get(key) == value for s in steps)
    recovered = case["category"] == "recovery"
    expected = ["success"] * len(case["expected"])
    if recovered:
        expected[0] = "failed"
    statuses = [s["status"] for s in steps]
    passed = valid and statuses == expected and result["stop"] == "final"
    row = dict(
        id=case["id"],
        category=case["category"],
        steps=steps,
        model_calls=result["model_calls"] if live else 0,
        tokens=result["tokens"],
        executed=passed,
        stop=result["stop"],
    )
    if live:
        answer = result["answer"].strip().casefold()
        matched = (
            answer == "abstain"
            if case["category"] == "refuse"
            else any(word.casefold() in answer for word in case["answer"].split("|"))
        )
        row.update(
            selection=selection,
            parameters=valid if params else None,
            extra=sum((Counter(names) - Counter(case["expected"])).values()),
            answer_match=matched,
            passed=passed and matched,
        )
    return row


def summarize(rows, live):
    total = len(rows)
    data = dict(
        tasks=total,
        executed=sum(r["executed"] for r in rows),
        steps=sum(len(r["steps"]) for r in rows),
        successful_steps=sum(s["status"] == "success" for r in rows for s in r["steps"]),
        recovered=sum(r["category"] == "recovery" and r["executed"] for r in rows),
    )
    if live:
        for key in ("selection", "parameters", "passed", "answer_match"):
            subset = [r for r in rows if r[key] is not None]
            data[key] = [sum(r[key] for r in subset), len(subset)]
        for key in ("tokens", "extra", "model_calls"):
            data[key] = sum(r[key] for r in rows)
    return data


async def run(live, limit):
    settings = Settings(kb_backend="mcp_stdio", mcp_collections=COLLECTION)
    model = tool_model(settings) if live else None
    dataset = await asyncio.to_thread(Path("data/mcp-tools-v1.jsonl").read_text, "utf8")
    cases = [json.loads(line) for line in dataset.splitlines()][:limit]
    rows = []
    stem = "tool-eval-live" if live else "tool-replay"
    path = OUT / (stem + (f"-{limit}" if limit < 50 else "") + ".json")
    await asyncio.to_thread(OUT.mkdir, parents=True, exist_ok=True)
    async with KnowledgeClient(settings) as client:
        stats = await client.call("get_index_stats", collection=COLLECTION)
        version = json.loads(
            await asyncio.to_thread(Path("docs/hybrid-results.json").read_text, "utf8")
        )["splits"]["dev"]["index"]["index_version"]
        if stats.index_version != version:
            raise ValueError("Rebuild eval-v2-dev first")

        async def one(case):
            proxy = ObservedClient(client, case)
            task = ToolTask(
                question=case["question"],
                collection=COLLECTION,
                max_tools=3,
                max_model_calls=4,
                timeout_seconds=70,
            )
            result = await run_tools(proxy, model if live else Scripted(case), task)
            if result["index_version"] not in (None, version):
                raise ValueError("Index changed")
            return score(case, result, proxy.queries, live)

        # Check connectivity on one task before allowing three concurrent model requests.
        for offset in [0, *range(1, len(cases), 3)]:
            batch = cases[offset : offset + (1 if offset == 0 else 3)]
            outcomes = await asyncio.gather(*(one(c) for c in batch), return_exceptions=True)
            errors = {
                c["id"]: type(v).__name__
                for c, v in zip(batch, outcomes, strict=True)
                if isinstance(v, BaseException)
            }
            rows.extend(v for v in outcomes if not isinstance(v, BaseException))
            report = dict(
                mode="live" if live else "scripted",
                model=settings.openai_model if live else None,
                index_version=version,
                complete=len(rows) == len(cases),
                requested=len(cases),
                errors=errors,
                summary=summarize(rows, live),
                rows=rows,
            )
            await asyncio.to_thread(path.write_text, json.dumps(report, indent=2) + "\n", "utf8")
            if errors:
                raise SystemExit(f"Evaluation incomplete: {errors}. See {path}")
        print(report["summary"])
        if not live and not all(r["executed"] for r in rows):
            raise RuntimeError("Incomplete scripted sequence")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live", action="store_true", help="Calls configured model, up to 4 requests/task"
    )
    parser.add_argument("--limit", type=int, choices=range(1, 51), default=50)
    args = parser.parse_args()
    asyncio.run(run(args.live, args.limit))
