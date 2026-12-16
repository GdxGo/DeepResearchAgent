"""Run from repository root. No remote LLMs, downloads or live web searches."""

import argparse
import asyncio
import json
import math
import platform
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from benchmark_retrieval import curve

from deep_research_agent.config import Settings
from deep_research_agent.context import EvidenceRequest, build_context
from deep_research_agent.knowledge.database import engine
from deep_research_agent.knowledge.dataset import DATA, corpus
from deep_research_agent.knowledge.embeddings import E5
from deep_research_agent.knowledge.hybrid import KnowledgeReader
from deep_research_agent.knowledge.indexing import publish
from deep_research_agent.models import SourceRecord
from deep_research_agent.replay import extract
from deep_research_agent.replay_eval import GROUPS, covers
from deep_research_agent.retrieval import terms
from deep_research_agent.snapshots import SnapshotStore, digest

ARMS = {**GROUPS, "D": (120_000, "dense"), "E": (120_000, "hybrid")}


def measure(case, arm, pages, reader, index, store, *, result=None):
    query = case["question"]
    limit, strategy = ARMS[arm]
    req = EvidenceRequest(strategy, [query], store, limit)
    if strategy == "prefix":
        tokens = set(terms(query))
        ordered = sorted(pages, key=lambda p: (-len(tokens.intersection(terms(p.title))), p.doc_id))
        sources = [
            SourceRecord(url=p.url, title=p.title, snapshot_id=p.page.version) for p in ordered[:10]
        ]
    else:
        if result is None:
            result = reader.for_graph(
                index["collection"], index["index_version"], [query], strategy, store
            )
        if result.strategy != strategy or result.details.get("fallback"):
            raise ValueError(f"Unexpected degradation on {case['id']} {arm}")
        sources = result.sources
        ids = {str(src.url): f"S{i}" for i, src in enumerate(sources, 1)}
        req.knowledge_spans = [
            h.span.model_copy(update={"source_id": ids[h.url], "text": ""}) for h in result.hits
        ]
    for i, s in enumerate(sources, 1):
        s.id = f"S{i}"
    rendered = build_context(sources, query, req, limit=14000, per_source=4000)
    audit = req.audit
    for span in audit.spans:
        if (
            store.load(span.snapshot_id).text[span.start : span.end] != span.text
            or span.text not in rendered
        ):
            raise ValueError("Unreproducible evidence")
    answer = extract([query], rendered)
    gold = case["gold_evidence"]
    first = next(
        (i for i in range(1, len(audit.top5) + 1) if any(covers(audit.top5[:i], g) for g in gold)),
        0,
    )
    return dict(
        id=case["id"],
        category=case["category"],
        arm=arm,
        recall5=mean(int(covers(audit.top5, g)) for g in gold) if gold else None,
        rr5=(1 / first if first else 0) if gold else None,
        visible=mean(int(covers(audit.spans, g)) for g in gold) if gold else None,
        answer_hit=int(all(g["quote"] in answer for g in gold)) if gold else None,
        false_answer=None if gold else int("[S" in answer),
        characters=len(rendered),
        top5=[s.chunk_id for s in audit.top5],
        answer=answer,
    )


def summarize(rows):
    stats = {"n": len(rows)}
    for metric in ("recall5", "rr5", "visible", "answer_hit", "false_answer", "characters"):
        values = [r[metric] for r in rows if r[metric] is not None]
        if values:
            stats[metric] = round(mean(values), 5)
    return stats


def p95(values):
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


async def load(db, model, index, cases, reference, warm, c, n, settings):
    reader = KnowledgeReader(
        db,
        model,
        workers=settings.kb_workers,
        cache_size=128 if warm else 0,
        timeout=settings.kb_timeout_seconds,
    )

    def args(case):
        return (
            reader.search,
            index["collection"],
            index["index_version"],
            [case["question"]],
            "hybrid",
        )

    for case in cases if warm else cases[:1]:
        await reader.bounded(*args(case))
    durations = []
    components = []
    failures = []
    jobs = iter(cases[i % len(cases)] for i in range(n))

    async def worker():
        for case in jobs:
            start = perf_counter()
            try:
                result = await reader.bounded(*args(case))
                elapsed = (perf_counter() - start) * 1000
                if (
                    result.strategy != "hybrid"
                    or result.details["cache_hits"] != int(warm)
                    or [h.span.chunk_id for h in result.hits[:5]] != reference[case["id"]]
                ):
                    raise RuntimeError("Incorrect result")
                durations.append(elapsed)
                times = result.details["timings_ms"]
                components.append({**times, "overhead_queue": elapsed - times["total"]})
            except Exception as exc:
                failures.append(type(exc).__name__)

    start = perf_counter()
    await asyncio.gather(*(worker() for _ in range(c)))
    elapsed = perf_counter() - start
    if not durations:
        raise RuntimeError(f"All requests failed: {set(failures)}")
    return dict(
        cache="warm" if warm else "cold",
        concurrency=c,
        requests=n,
        qps=round(len(durations) / elapsed, 2),
        p50_ms=round(median(durations), 2),
        p95_ms=round(p95(durations), 2),
        errors=len(failures),
        error_rate=len(failures) / n,
        causes=sorted(set(failures)),
        mean_ms={k: round(mean(row[k] for row in components), 3) for k in components[0]},
    )


async def run(db, settings, n, output):
    store = SnapshotStore(settings.snapshot_directory)
    model = E5(settings.kb_model_dir)
    output.mkdir(parents=True, exist_ok=True)
    report = dict(
        dataset=digest(DATA.read_text("utf8")),
        python=platform.python_version(),
        platform=platform.system(),
        workers=settings.kb_workers,
        requests_per_cell=n,
        splits={},
        performance=[],
    )
    reader = KnowledgeReader(db, model, cache_size=0)
    for split in ("dev", "holdout"):
        pages, cases = corpus(split)
        index = publish(
            db,
            pages,
            store,
            model,
            collection="eval-v2-" + split,
            batch_size=settings.kb_batch_size,
            replace=True,
        )
        rows = [measure(case, arm, pages, reader, index, store) for case in cases for arm in ARMS]
        summary = {arm: summarize([r for r in rows if r["arm"] == arm]) for arm in ARMS}
        groups = {
            cat: {
                arm: summarize([r for r in rows if r["arm"] == arm and r["category"] == cat])
                for arm in ARMS
            }
            for cat in sorted({c["category"] for c in cases})
        }
        report["splits"][split] = dict(index=index, summary=summary, groups=groups)
        (output / f"{split}.json").write_text(
            json.dumps(dict(cases=cases, rows=rows), ensure_ascii=False, indent=2), "utf8"
        )
        print(split, summary, flush=True)
        if split == "dev":
            bench_index, bench_cases = index, cases
            reference = {r["id"]: r["top5"] for r in rows if r["arm"] == "E"}
    if n:
        for warm in (False, True):
            for c in (1, 4, 8, 16):
                row = await load(
                    db, model, bench_index, bench_cases, reference, warm, c, n, settings
                )
                report["performance"].append(row)
                print(row, flush=True)
        svg = (
            curve(report["performance"])
            .replace("Cold ranking", "Uncached E5")
            .replace("Cached ranking", "Cached E5")
        )
        (output / "hybrid-load.svg").write_text(svg, "utf8")
    (output / "hybrid-results.json").write_text(json.dumps(report, indent=2) + "\n", "utf8")
    if any(row["errors"] for row in report["performance"]):
        raise RuntimeError("Load integrity check failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--requests", type=int, default=120, help="Per concurrency/cache cell. 0 skips load tests."
    )
    parser.add_argument("--output", type=Path, default=Path("data/evaluations/hybrid"))
    args = parser.parse_args()
    if args.requests < 0:
        parser.error("Expected non-negative request count")
    settings = Settings()
    db = engine(settings)
    try:
        asyncio.run(run(db, settings, args.requests, args.output))
    finally:
        db.dispose()


if __name__ == "__main__":
    main()
