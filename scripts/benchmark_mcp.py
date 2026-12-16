"""Compare direct and STDIO on pinned eval-v2 corpora. No downloads or publication."""

import asyncio
import json
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from benchmark_hybrid import ARMS, measure, p95, summarize

from deep_research_agent.config import Settings
from deep_research_agent.knowledge.backend import record_calls
from deep_research_agent.knowledge.dataset import DATA, corpus
from deep_research_agent.knowledge.direct import DirectKnowledgeBackend
from deep_research_agent.knowledge.schemas import SearchRequest
from deep_research_agent.service import knowledge_resources
from deep_research_agent.snapshots import digest


async def compare(cache):
    settings = Settings(
        kb_backend="mcp_stdio", mcp_cache_dir=cache, mcp_collections="eval-v2-dev,eval-v2-holdout"
    )
    direct = DirectKnowledgeBackend.from_settings(settings)
    remote, store = knowledge_resources(settings)
    assert store.directory.resolve() != direct.store.directory.resolve()
    baseline = json.loads(
        await asyncio.to_thread(Path("docs/hybrid-results.json").read_text, "utf8")
    )
    assert baseline["dataset"] == digest(DATA.read_text("utf8"))
    summary = dict(sdk=version("mcp"), dataset=baseline["dataset"], splits={})
    records = []
    calls = Counter()
    try:
        for split in ("dev", "holdout"):
            pages, cases = corpus(split)
            index = baseline["splits"][split]["index"]
            scope = dict(collection=index["collection"], index_version=index["index_version"])
            # Fail loudly if the named fixture was changed, even if an older release still exists.
            if (
                not await direct.pin(scope["collection"])
                == await remote.pin(scope["collection"])
                == scope["index_version"]
            ):
                raise RuntimeError("Rebuild eval-v2 fixtures with benchmark_hybrid.py --requests 0")
            stats = {}
            for arm in "CDE":
                rows = []
                durations = []
                for case in cases:
                    request = SearchRequest(
                        **scope, query=case["question"], retrieval=ARMS[arm][1], top_k=10
                    )
                    local = await direct.search(request)
                    start = perf_counter()
                    with record_calls() as tools:
                        actual = await remote.search(request)
                    durations.append((perf_counter() - start) * 1000)
                    calls.update(t["tool"] for t in tools)
                    assert tools and all(t["status"] == "success" for t in tools)
                    expected = measure(case, arm, pages, None, index, direct.store, result=local)
                    row = measure(case, arm, pages, None, index, store, result=actual)
                    if (
                        expected != row
                        or local.index_version != actual.index_version
                        or [h.span for h in local.hits] != [h.span for h in actual.hits]
                    ):
                        raise ValueError(f"Mismatch: {split}/{case['id']}/{arm}")
                    rows.append(row)
                    records.append(
                        dict(
                            split=split,
                            arm=arm,
                            id=case["id"],
                            top5=row["top5"],
                            trace=tools,
                            matched=True,
                        )
                    )
                stats[arm] = dict(**summarize(rows), p95_stdio_ms=round(p95(durations), 2))
                print(split, arm, len(rows), "matched", flush=True)
            summary["splits"][split] = dict(**scope, results=stats)
        assert len(records) == 180 and calls["search_knowledge"] == 180
        summary.update(matched=len(records), search_phase_tools=dict(calls))
    finally:
        await remote.close()
        await direct.close()
    return summary, records


def main():
    output = Path("data/evaluations/mcp")
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as d:
        summary, records = asyncio.run(compare(Path(d)))
    for name, obj in [("parity", summary), ("calls", records)]:
        (output / f"{name}.json").write_text(json.dumps(obj, indent=2) + "\n", encoding="utf8")
    print(output.resolve(), summary["search_phase_tools"])


if __name__ == "__main__":
    main()
