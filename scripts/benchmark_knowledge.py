"""Compare two exact retrieval paths on one immutable corpus and identical queries."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from sqlalchemy.orm import Session

from deep_research_agent.config import Settings
from deep_research_agent.knowledge.database import engine
from deep_research_agent.knowledge.dense import bm25_search, dense_search, lexical_corpus
from deep_research_agent.knowledge.embeddings import E5
from deep_research_agent.knowledge.repository import resolve_index, stats
from deep_research_agent.replay import DEFAULT_DATA, load_cases
from deep_research_agent.replay_eval import covers
from deep_research_agent.snapshots import SnapshotStore, digest


def measure(cases, search, store):
    durations = []
    rows = []
    for case in cases:
        question = case["question"]
        started = perf_counter()
        hits = search(question)
        durations.append((perf_counter() - started) * 1000)
        spans = [h.span for h in hits]
        for s in spans:
            if store.load(s.snapshot_id).text[s.start : s.end] != s.text:
                raise RuntimeError("Cannot reproduce chunk from immutable snapshot")
        gold = case["gold_evidence"]
        first = next(
            (k for k in range(1, len(spans) + 1) if any(covers(spans[:k], item) for item in gold)),
            None,
        )
        rows.append(
            dict(
                id=case["id"],
                question=question,
                elapsed_ms=round(durations[-1], 3),
                top5=[
                    dict(
                        title=h.title,
                        chunk_id=h.span.chunk_id,
                        start=h.span.start,
                        end=h.span.end,
                        similarity=h.similarity,
                    )
                    for h in hits
                ],
                recall5=mean(int(covers(spans, g)) for g in gold) if gold else None,
                rr5=(1 / first if first else 0) if gold else None,
            )
        )
    valid = [r for r in rows if r["recall5"] is not None]
    return dict(
        recall5=mean(r["recall5"] for r in valid),
        mrr5=mean(r["rr5"] for r in valid),
        median_ms=median(durations),
        p95_ms=sorted(durations)[math.ceil(0.95 * len(durations)) - 1],
        rows=rows,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--collection", default="default")
    args = parser.parse_args()
    settings = Settings()
    store = SnapshotStore(settings.snapshot_directory)
    model = E5(settings.kb_model_dir)
    cases = load_cases()
    expected = {
        (d["doc_id"], d["snapshot_id"]) for c in cases for d in c["documents"] if d["page"].text
    }
    db = engine(settings)
    with Session(db) as session:
        release = resolve_index(session, args.collection)
        corpus = lexical_corpus(session, release)
        info = stats(session, release)
        if {(h.span.doc_id, h.span.snapshot_id) for h in corpus} != expected or info[
            "documents"
        ] != sum(len(c["documents"]) for c in cases):
            raise ValueError("This benchmark requires the unmodified v1 corpus")

        def dense(q):
            return dense_search(session, release, model, q)

        def bm25(q):
            return bm25_search(corpus, q)

        for method in (dense, bm25):
            method("warmup")
        # Diagnostic translations reuse labeled documents. They are not a held-out set.
        translations = {
            "short-01": "How many bits does the TPMI field use?",
            "short-02": "How does --no-commit affect the staging area?",
            "tail-01": "When may the client try again after E470?",
            "tail-02": "What signal quality does MCS 27 require?",
            "section-01": "When does the nightly backup start and what makes it skip a run?",
            "section-02": "How many records can be processed together and what is rolled back?",
            "compare-01": "Compare the probe intervals for the eastern and western regions.",
            "compare-02": "How many requests can run simultaneously by default at each station?",
            "version-01": "When does a login expire under v2.1?",
            "version-02": "How long can archives be kept according to R8?",
        }
        translated = [{**c, "question": translations[c["id"]]} for c in cases if c["answerable"]]
        result = dict(
            index=info,
            dataset_sha256=digest((DEFAULT_DATA / "cases.json").read_text("utf8")),
            bm25=measure(cases, bm25, store),
            dense=measure(cases, dense, store),
            bm25_en=measure(translated, bm25, store),
            dense_en=measure(translated, dense, store),
        )
    db.dispose()
    output = Path("data/evaluations/knowledge/baseline.json")
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
    for mode in ("bm25", "dense", "bm25_en", "dense_en"):
        print(mode, {k: v for k, v in result[mode].items() if k != "rows"})
    print(output.resolve())


if __name__ == "__main__":
    main()
