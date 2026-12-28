"""BEIR test split adapter. Only the scoring stage receives relevance grades."""

import csv
import hashlib
import io
import json
import math
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .chunking import Chunk, count_tokens
from .knowledge.dense import Hit
from .knowledge.embeddings import ENCODER_ID, checked
from .knowledge.fusion import fuse
from .models import EvidenceSpan
from .retrieval import BM25Index

ARMS = ("bm25", "e5", "rrf")


@dataclass
class Dataset:
    documents: dict[str, str]
    queries: dict[str, str]
    labels: dict[str, dict[str, int]]


def read_archive(path: Path, checksum: str) -> Dataset:
    """Read named files in memory, without extracting paths from the archive."""
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != checksum:
        raise ValueError(f"{path.name} checksum mismatch")
    with zipfile.ZipFile(io.BytesIO(raw)) as files:

        def records(name):
            values = {}
            for line in files.read(f"{path.stem}/{name}.jsonl").splitlines():
                record = json.loads(line)
                key = record["_id"]
                value = "\n".join(
                    part.strip()
                    for part in (record.get("title", ""), record["text"])
                    if part.strip()
                )
                if not key or not value or key in values:
                    raise ValueError(f"empty or duplicate {name} record")
                values[key] = value
            return dict(sorted(values.items()))

        docs = records("corpus")
        queries = records("queries")
        labels = {}
        lines = files.read(f"{path.stem}/qrels/test.tsv").decode("utf8").splitlines()
        rows = csv.reader(lines, delimiter="\t")
        if next(rows, None) != ["query-id", "corpus-id", "score"]:
            raise ValueError("invalid test qrels header")
        for q, d, g in rows:
            if q not in queries or d not in docs or int(g) < 0 or d in labels.get(q, {}):
                raise ValueError("invalid or duplicate test qrel")
            labels.setdefault(q, {})[d] = int(g)
        if not labels or not all(any(row.values()) for row in labels.values()):
            raise ValueError("no positive test labels")
        return Dataset(docs, {q: queries[q] for q in sorted(labels)}, labels)


def embeddings(data: Dataset, directory: Path, model) -> np.ndarray:
    texts = [f"passage: {s}" for s in data.documents.values()]
    texts.extend(f"query: {s}" for s in data.queries.values())
    key = hashlib.sha256(
        json.dumps([ENCODER_ID, 512, texts], ensure_ascii=False).encode()
    ).hexdigest()
    path = directory / f"{key}.npy"
    if path.exists():
        return checked(np.load(path, allow_pickle=False), len(texts))
    # SentenceTransformer sorts batches by length and truncates at the model window.
    values = checked(
        model.encode(
            texts,
            batch_size=16,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ),
        len(texts),
    )
    temp = path.with_suffix(".tmp.npy")
    np.save(temp, values, allow_pickle=False)
    temp.replace(path)
    return checked(values, len(texts))


def rank_all(documents, queries, vectors, *, depth=100, k=60):
    """Score the very same candidate universe with all three methods."""
    n = len(documents)
    vectors = checked(vectors, n + len(queries))
    hits = {}
    for key, text in documents.items():
        span = EvidenceSpan(
            source_id=key,
            doc_id=key,
            chunk_id=key,
            snapshot_id="beir-v1",
            start=0,
            end=len(text),
            text=text,
            token_count=count_tokens(text),
            chunker_version="document",
        )
        hits[key] = Hit("", "", span)
    candidates = list(hits.values())
    index = BM25Index([Chunk(h.span) for h in candidates])
    similarities = vectors[n:] @ vectors[:n].T
    results = {}
    for (qid, query), scores in zip(queries.items(), similarities, strict=True):
        lexical = [hits[c.span.doc_id] for c in index.rank(query, []).ordered[:depth]]
        dense = [candidates[i] for i in np.argsort(-scores, kind="stable")[:depth]]
        hybrid = fuse(lexical, dense, k=k, limit=10)
        results[qid] = {
            name: [hit.span.doc_id for hit in ranked[:10]]
            for name, ranked in zip(ARMS, (lexical, dense, hybrid), strict=True)
        }
    return results


def grade(data: Dataset, ranks: dict) -> list[dict]:
    if ranks.keys() != data.queries.keys():
        raise ValueError("incomplete test run")
    rows = []
    for qid, arms in ranks.items():
        if set(arms) != set(ARMS):
            raise ValueError("incomplete comparison")
        labels = data.labels[qid]
        if not set(labels.values()) <= {0, 1, 2}:
            raise ValueError("unknown grade")
        row = {"id": qid, "counts": [list(labels.values()).count(i) for i in (1, 2)]}
        for name, ids in arms.items():
            if len(ids) != len(set(ids)) or any(d not in data.documents for d in ids):
                raise ValueError("invalid ranking")
            row[name] = [labels.get(d, 0) for d in ids]
        rows.append(row)
    return rows


def metrics(grades, counts):
    """Linear gain matches trec_eval ndcg_cut. Positive grades count for recall and RR."""
    if (
        len(grades) > 10
        or len(counts) != 2
        or any(type(x) is not int or x < 0 for x in counts)
        or not sum(counts)
        or any(type(g) is not int or g not in (0, 1, 2) for g in grades)
        or any(grades.count(i) > n for i, n in enumerate(counts, 1))
    ):
        raise ValueError("inconsistent relevance trace")
    ideal = ([2] * min(counts[1], 10) + [1] * min(counts[0], 10))[:10]

    def dcg(items):
        return sum(g / math.log2(i + 2) for i, g in enumerate(items))

    ranks = [i for i, g in enumerate(grades, 1) if g]
    return [
        dcg(grades) / dcg(ideal),
        len(ranks) / sum(counts),
        1 / ranks[0] if ranks else 0,
        int(bool(ranks)),
    ]


def summarize(rows, *, draws=10000, seed=1601):
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("empty or duplicate query")
    scores = {a: np.array([metrics(r[a], r["counts"]) for r in rows]) for a in ARMS}
    means = {a: values.mean(axis=0).round(6).tolist() for a, values in scores.items()}
    pairs = np.random.default_rng(seed).integers(len(rows), size=(draws, len(rows)))
    contrasts = {}
    for left, right in (("rrf", "bm25"), ("rrf", "e5"), ("e5", "bm25")):
        delta = scores[left][:, 0] - scores[right][:, 0]
        ci = np.percentile(delta[pairs].mean(axis=1), [2.5, 97.5])
        sign = np.sign(delta.round(12))
        contrasts[f"{left}-{right}"] = {
            "delta": round(float(delta.mean()), 6),
            "ci": ci.round(6).tolist(),
            "wtl": [int(sum(sign == x)) for x in (1, 0, -1)],
        }
    return {"metrics": means, "contrasts": contrasts}
