"""Fixed-corpus BM25 microbenchmark. No provider traffic or LangGraph scheduling."""

import json
import math
import platform
import tempfile
import tracemalloc
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from deep_research_agent.context import EvidenceRequest, RankingCache, build_context
from deep_research_agent.models import SourceRecord
from deep_research_agent.replay import load_cases
from deep_research_agent.replay_eval import covers
from deep_research_agent.snapshots import SnapshotStore

OUTPUT = Path("data/evaluations/replay")


def prepare(case, store):
    sources = []
    for i, d in enumerate(case["documents"], 1):
        key = store.save(d["page"]) if d["page"].text else None
        sources.append(
            SourceRecord(
                id=f"S{i}", url=d["url"], title=d["title"], snippet=d["snippet"], snapshot_id=key
            )
        )
    return case, sources


def sample(item, store, cache=None, **params):
    case, sources = item
    request = EvidenceRequest("bm25", case["queries"], store, cache=cache)
    rendered = build_context(
        sources, case["question"], request, limit=14_000, per_source=4000, **params
    )
    return rendered, request.audit


def sweep(items, store):
    results = []
    configs = [(n, 0, True) for n in (256, 384, 512, 1024)] + [
        (384, 32, True),
        (384, 64, True),
        (384, 64, False),
    ]
    for size, overlap, structure in configs:
        times = []
        recalls = []
        visible = []
        for item in items:
            _, audit = sample(item, store, size=size, overlap=overlap, structural=structure)
            gold = item[0]["gold_evidence"]
            times.append(audit.timings_ms["total"])
            if gold:
                recalls.append(mean(covers(audit.top5, g) for g in gold))
                visible.append(mean(covers(audit.spans, g) for g in gold))
        results.append(
            dict(
                size=size,
                overlap=overlap,
                structure=structure,
                recall5=mean(recalls),
                visible=mean(visible),
                median_ms=median(times),
            )
        )
    return results


def load(items, store, concurrency, warm):
    caches = [RankingCache() for _ in items]
    reference = [sample(item, store, caches[i])[0] for i, item in enumerate(items)]

    def one(index):
        i = index % len(items)
        started = perf_counter()
        try:
            text, audit = sample(items[i], store, caches[i] if warm else None)
            error = None if text == reference[i] and audit.cache_hit == warm else "context mismatch"
            return (perf_counter() - started) * 1000, error, audit.timings_ms
        except Exception as e:
            return (perf_counter() - started) * 1000, type(e).__name__, {}

    n = 9 * len(items)

    # At most one outstanding call per worker. The wall clock covers all workers.
    def worker(i):
        return [one(k) for k in range(i, n, concurrency)]

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        list(pool.map(one, range(len(items) * 2)))
        start = perf_counter()
        results = [r for batch in pool.map(worker, range(concurrency)) for r in batch]
        wall = perf_counter() - start
        # Isolate allocation tracing from timed samples.
        tracemalloc.start()
        list(pool.map(one, range(max(len(items), concurrency * 2))))
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    times = sorted(r[0] for r in results)
    errors = Counter(r[1] for r in results if r[1])
    return dict(
        cache="warm" if warm else "cold",
        concurrency=concurrency,
        n=n,
        p50_ms=median(times),
        p95_ms=times[math.ceil(n * 0.95) - 1],
        qps=n / wall,
        errors=dict(errors),
        error_rate=sum(errors.values()) / n,
        peak_python_mib=peak / 1024**2,
        mean_ms={
            key: mean(r[2].get(key, 0) for r in results)
            for key in ("load", "chunking", "retrieval", "total")
        },
    )


def curve(rows):
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="920" height="340" '
        'viewBox="0 0 920 340" font-family="sans-serif" fill="#253952">',
        '<rect width="100%" height="100%" fill="white"/>',
    ]
    for origin, metric, label in [
        (70, "qps", "Throughput (requests/s)"),
        (535, "p95_ms", "P95 (ms)"),
    ]:
        maximum = max(r[metric] for r in rows) * 1.08
        svg.append(f'<text x="{origin}" y="32" font-weight="bold">{label}</text>')
        for tick in range(5):
            y = 260 - tick * 50
            svg.append(
                f'<path d="M{origin} {y}h320" stroke="#dbe2ec"/>'
                f'<text text-anchor="end" x="{origin - 7}" y="{y + 5}">'
                f"{maximum * tick / 4:.1f}</text>"
            )
        for mode, color in [("cold", "#bc5909"), ("warm", "#027670")]:
            points = []
            for i, row in enumerate(r for r in rows if r["cache"] == mode):
                x = origin + i * 104
                y = 260 - 200 * row[metric] / maximum
                points.append(f"{x},{y:.1f}")
                svg.append(f'<circle cx="{x}" cy="{y}" r="4" fill="{color}"/>')
                if mode == "cold":
                    svg.append(f'<text x="{x - 5}" y="282">{row["concurrency"]}</text>')
            svg.append(
                f'<polyline points="{" ".join(points)}" stroke="{color}" '
                'stroke-width="3" fill="none"/>'
            )
    svg.append(
        '<text x="240" y="320">Concurrency</text>'
        '<text x="455" y="320" fill="#bc5909">Cold ranking</text>'
        '<text x="610" y="320" fill="#027670">Cached ranking</text></svg>'
    )
    return "\n".join(svg)


def main():
    with tempfile.TemporaryDirectory() as directory:
        store = SnapshotStore(Path(directory))
        items = [prepare(case, store) for case in load_cases()]
        ablations = sweep(items, store)
        rows = [load(items, store, c, warm) for warm in (False, True) for c in (1, 4, 8, 16)]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    result = dict(
        python=platform.python_version(), platform=platform.system(), ablations=ablations, load=rows
    )
    (OUTPUT / "load.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    (OUTPUT / "load.svg").write_text(curve(rows), encoding="utf8")
    print(OUTPUT.resolve())
    if any(row["errors"] for row in rows):
        raise SystemExit("Retrieval benchmark had errors")


if __name__ == "__main__":
    main()
