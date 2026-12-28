"""Frozen BEIR comparisons. No network unless --download is explicit."""

import argparse
import hashlib
import json
from pathlib import Path

import httpx

from deep_research_agent import beir
from deep_research_agent.knowledge.embeddings import E5, ENCODER_ID

SPEC = Path("data/benchmarks/beir-v1.json")
OUTPUT = Path("data/evaluations/beir-v1")
BASELINE = Path("docs/beir-v1-results.json")
URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/"


def protocol():
    spec = json.loads(SPEC.read_text(encoding="utf8"))
    if spec["encoder"] != ENCODER_ID or spec["arms"] != list(beir.ARMS) or spec["split"] != "test":
        raise ValueError("unexpected protocol")
    return spec


def fetch(directory, name, checksum, download=None):
    path = directory / f"{name}.zip"
    if path.exists():
        raw = path.read_bytes()
    elif download is not None:
        raw = download(URL + path.name)
    else:
        response = httpx.get(URL + path.name, timeout=90, follow_redirects=True)
        response.raise_for_status()
        raw = response.content
    if hashlib.sha256(raw).hexdigest() != checksum:
        raise ValueError(f"{name} checksum mismatch")
    if not path.exists():
        path.write_bytes(raw)


def report(spec, traces):
    if traces.keys() != spec["datasets"].keys():
        raise ValueError("dataset mismatch")
    result = {"protocol": spec, "datasets": {}}
    for name, meta in spec["datasets"].items():
        rows = traces[name]
        if (
            len(rows) != meta["queries"]
            or sum(sum(r["counts"]) for r in rows) != meta["positive_pairs"]
        ):
            raise ValueError(f"{name} test split mismatch")
        cfg = spec["bootstrap"]
        result["datasets"][name] = {
            "summary": beir.summarize(rows, draws=cfg["draws"], seed=cfg["seed"]),
            "rows": rows,
        }
    return result


def verify(spec, result):
    traces = {name: part["rows"] for name, part in result["datasets"].items()}
    if result != report(spec, traces):
        raise ValueError("frozen report does not match relevance traces")


def run(spec, directory, model):
    if model.max_seq_length != spec["max_tokens"]:
        raise ValueError("unexpected E5 window")
    traces = {}
    for name, meta in spec["datasets"].items():
        data = beir.read_archive(directory / f"{name}.zip", meta["sha256"])
        if len(data.documents) != meta["documents"]:
            raise ValueError("corpus size mismatch")
        print(
            f"{name}: encoding {len(data.documents)} docs + {len(data.queries)} queries", flush=True
        )
        matrix = beir.embeddings(data, directory, model)
        rankings = beir.rank_all(
            data.documents, data.queries, matrix, depth=spec["candidate_depth"], k=spec["rrf_k"]
        )
        traces[name] = beir.grade(data, rankings)
        scores = {
            row["id"]: {arm: beir.metrics(row[arm], row["counts"]) for arm in beir.ARMS}
            for row in traces[name]
        }
        (directory / f"{name}-scores.json").write_text(json.dumps(scores), encoding="utf8")
        (directory / f"{name}-rankings.json").write_text(json.dumps(rankings), encoding="utf8")
    return report(spec, traces)


def dashboard(result):
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    payload = json.dumps(result, separators=(",", ":")).replace("<", "\\u003c")
    return template.replace("__BEIR_DATA__", payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--download", action="store_true", help="fetch two BEIR archives")
    group.add_argument("--run", action="store_true", help="use local archives and E5")
    group.add_argument("--baseline", action="store_true", help="recompute from published traces")
    parser.add_argument("--models", type=Path, default=Path("data/models"))
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True, parents=True)
    spec = protocol()
    if args.download:
        for name, meta in spec["datasets"].items():
            fetch(OUTPUT, name, meta["sha256"])
            print(f"verified {name}.zip")
        return
    if args.run:
        result = run(spec, OUTPUT, E5(args.models).model)
        (OUTPUT / "results.json").write_text(
            json.dumps(result, separators=(",", ":")) + "\n", encoding="utf8"
        )
    else:
        result = json.loads(BASELINE.read_text(encoding="utf8"))
    verify(spec, result)
    (OUTPUT / "index.html").write_text(dashboard(result), encoding="utf8")
    for name, item in result["datasets"].items():
        print(name, json.dumps(item["summary"]))


if __name__ == "__main__":
    main()
