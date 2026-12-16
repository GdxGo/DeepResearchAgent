"""Compare direct, STDIO and loopback HTTP in separate processes. Only reads eval-v2-dev."""

import argparse
import asyncio
import json
import math
import os
import secrets
import socket
import subprocess
import sys
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from time import perf_counter

import httpx
import psutil

from deep_research_agent.config import Settings
from deep_research_agent.knowledge.backend import record_calls
from deep_research_agent.knowledge.dataset import corpus
from deep_research_agent.knowledge.schemas import SearchRequest
from deep_research_agent.service import knowledge_resources

OUTPUT = Path("data/evaluations/mcp/load")
MODES = ("direct", "mcp_stdio", "mcp_http")


@asynccontextmanager
async def local_http():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "deep_research_agent.mcp_server",
        "--transport",
        "http",
        "--port",
        str(port),
        stdout=asyncio.subprocess.DEVNULL,
    )
    try:
        async with httpx.AsyncClient(trust_env=False) as http:
            async with asyncio.timeout(50):
                while proc.returncode is None:
                    try:
                        if (await http.get(url + "/health")).status_code == 200:
                            break
                    except httpx.TransportError:
                        pass
                    await asyncio.sleep(0.2)
                else:
                    raise RuntimeError("MCP HTTP did not start")
        yield url + "/mcp"
    finally:
        if proc.returncode is None:
            proc.terminate()
        await proc.wait()


def memory_mb():
    root = psutil.Process()
    return round(
        sum(p.memory_info().rss for p in [root, *root.children(recursive=True)]) / 2**20, 1
    )


async def bench(backend, cache, mode, cases, scope, count):
    async def search(case):
        req = SearchRequest(**scope, query=case["question"], retrieval="hybrid", top_k=10)
        result = await backend.search(req)
        if (
            result.index_version != scope["index_version"]
            or result.strategy != "hybrid"
            or result.details.get("fallback")
        ):
            raise RuntimeError("unexpected retrieval mode")
        return [h.span.chunk_id for h in result.hits[:5]], result.details["cache_hits"]

    start = perf_counter()
    if await backend.pin(scope["collection"]) != scope["index_version"]:
        raise RuntimeError("Rebuild eval-v2-dev first")
    ready = perf_counter()
    reference = {}
    for i, case in enumerate(cases):
        reference[case["id"]] = (await search(case))[0]
        if not i:
            first = perf_counter()
    rows = []
    for concurrency in [1, 4, 8, 16]:
        jobs = iter(cases[i % len(cases)] for i in range(count))
        latency = []
        overhead = []
        errors = Counter()
        retries = 0

        async def worker(jobs=jobs, overhead=overhead, latency=latency, errors=errors):
            nonlocal retries
            for case in jobs:
                t = perf_counter()
                try:
                    with record_calls() as calls:
                        ids, hits = await search(case)
                    duration = (perf_counter() - t) * 1000
                    if ids != reference[case["id"]] or hits != int(cache):
                        raise ValueError("result or cache mismatch")
                    if mode != "direct":
                        if len(calls) != 1 or calls[0]["status"] != "success":
                            raise RuntimeError("unexpected tool count")
                        overhead.append(duration - calls[0]["server_ms"])
                        retries += calls[0]["retry_count"]
                    latency.append(duration)
                except Exception as exc:
                    errors[type(exc).__name__] += 1

        begin = perf_counter()
        await asyncio.gather(*(worker() for _ in range(concurrency)))
        duration = perf_counter() - begin
        if not latency:
            raise RuntimeError(f"No successful calls: {errors}")
        row = dict(
            mode=mode,
            cached=cache,
            concurrency=concurrency,
            n=count,
            errors=dict(errors),
            success=len(latency),
            retry_count=retries,
            rss_mib=memory_mb(),
            qps=round(len(latency) / duration, 2),
            p50_ms=round(median(latency), 2),
            p95_ms=round(sorted(latency)[math.ceil(0.95 * len(latency)) - 1], 2),
            outside_handler_ms=round(mean(overhead), 2) if overhead else None,
        )
        print(mode, cache, concurrency, row["qps"], row["p95_ms"], row["errors"], flush=True)
        rows.append(row)
    return dict(
        mode=mode,
        cached=cache,
        reference=reference,
        rows=rows,
        startup_pin_ms=round((ready - start) * 1000, 1),
        first_search_ms=round((first - ready) * 1000, 1),
    )


async def run(mode, cache, directory, n, scope):
    settings = Settings(kb_backend=mode, mcp_cache_dir=directory)

    async def sample():
        backend, _ = knowledge_resources(settings)
        try:
            return await bench(backend, cache, mode, corpus("dev")[1], scope, n)
        finally:
            await backend.close()

    if mode == "mcp_http":
        async with local_http() as url:
            settings.mcp_url = url
            return await sample()
    return await sample()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=int, default=120)
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--cached", action="store_true")
    args = parser.parse_args()
    if args.requests < 1:
        parser.error("Expected positive requests")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    index = json.loads(Path("docs/hybrid-results.json").read_text("utf8"))["splits"]["dev"]["index"]
    scope = {k: index[k] for k in ("collection", "index_version")}
    if args.mode:
        os.environ.update(
            HF_HUB_OFFLINE="1",
            DRA_MCP_TOKEN=secrets.token_urlsafe(32),
            DRA_MCP_COLLECTIONS=scope["collection"],
            DRA_KB_QUERY_CACHE="128" if args.cached else "0",
        )
        with TemporaryDirectory() as temp:
            report = asyncio.run(run(args.mode, args.cached, Path(temp), args.requests, scope))
        (OUTPUT / f"{args.mode}-{int(args.cached)}.json").write_text(json.dumps(report), "utf8")
        return
    results = []
    for mode in MODES:
        for cache in (0, 1):
            cmd = [sys.executable, __file__, "--mode", mode, "--requests", str(args.requests)]
            subprocess.run(cmd + (["--cached"] if cache else []), check=True)
            data = json.loads((OUTPUT / f"{mode}-{cache}.json").read_text("utf8"))
            ids = data.pop("reference")
            if not results:
                reference = ids
            if reference != ids:
                raise RuntimeError("Different top 5 between transports")
            results.append(data)
    result = dict(**scope, runs=results, requests=24 * args.requests, top5_equal=True)
    (OUTPUT / "summary.json").write_text(json.dumps(result, indent=2) + "\n", "utf8")
    if any(row["errors"] for run in results for row in run["rows"]):
        raise RuntimeError("Failed calls in benchmark")


if __name__ == "__main__":
    main()
