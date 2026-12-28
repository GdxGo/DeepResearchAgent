"""Optional independent check of the local top-10 runs against original BEIR qrels."""

import csv
import hashlib
import json
import math
import zipfile
from pathlib import Path

ROOT = Path("data/evaluations/beir-v1")


def trec_scores(rankings, arm):
    return {q: {doc: 10 - i for i, doc in enumerate(row[arm])} for q, row in rankings.items()}


def main():
    import pytrec_eval

    result = json.loads((ROOT / "results.json").read_text(encoding="utf8"))
    spec = json.loads(Path("data/benchmarks/beir-v1.json").read_text(encoding="utf8"))
    for name, meta in spec["datasets"].items():
        archive = ROOT / f"{name}.zip"
        if hashlib.sha256(archive.read_bytes()).hexdigest() != meta["sha256"]:
            raise ValueError("wrong BEIR archive")
        qrels = {}
        with zipfile.ZipFile(archive) as f:
            lines = f.read(f"{name}/qrels/test.tsv").decode().splitlines()
            for q, d, g in csv.reader(lines[1:], delimiter="\t"):
                qrels.setdefault(q, {})[d] = int(g)
        ranks = json.loads((ROOT / f"{name}-rankings.json").read_text(encoding="utf8"))
        local = json.loads((ROOT / f"{name}-scores.json").read_text(encoding="utf8"))
        dataset = result["datasets"][name]
        rows = {r["id"]: r for r in dataset["rows"]}
        if ranks.keys() != qrels.keys() or rows.keys() != qrels.keys():
            raise ValueError("missing queries")
        evaluator = pytrec_eval.RelevanceEvaluator(
            qrels, {"ndcg_cut.10", "recall.10", "recip_rank"}
        )
        for arm in spec["arms"]:
            scores = evaluator.evaluate(trec_scores(ranks, arm))
            totals = [0.0] * 4
            for q, actual in ranks.items():
                grades = [qrels[q].get(d, 0) for d in actual[arm]]
                if len(grades) > 10 or grades != rows[q][arm]:
                    raise ValueError(f"{name}/{q}: bad relevance trace")
                ref = scores[q]
                values = [
                    ref["ndcg_cut_10"],
                    ref["recall_10"],
                    ref["recip_rank"],
                    float(ref["recip_rank"] > 0),
                ]
                totals = [x + y for x, y in zip(totals, values, strict=True)]

                if not all(
                    math.isclose(a, b, abs_tol=1e-12, rel_tol=0)
                    for a, b in zip(local[q][arm], values, strict=True)
                ):
                    raise ValueError(f"{name}/{q}/{arm}: per-query score mismatch")
            means = [round(v / len(qrels), 6) for v in totals]
            if means != dataset["summary"]["metrics"][arm]:
                raise ValueError(f"{name}: {arm} differs from trec_eval {means}")
            print(name, arm, len(qrels), means)


if __name__ == "__main__":
    main()
