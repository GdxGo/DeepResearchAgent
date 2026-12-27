"""Export saved ResearchReport JSON files as a private local replay."""

import argparse
import json
from pathlib import Path

from deep_research_agent.models import ResearchReport
from deep_research_agent.studio import project, render


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--benchmark", type=Path, help="Engineering v2 comparison.json")
    parser.add_argument("--out", type=Path, default=Path("data/evaluations/studio/replay.html"))
    args = parser.parse_args()
    if args.out.suffix.lower() != ".html":
        parser.error("Choose an HTML output path")
    runs = [project(ResearchReport.model_validate_json(p.read_bytes())) for p in args.reports]
    matrix = json.loads(args.benchmark.read_bytes()) if args.benchmark else None
    if args.benchmark and (
        not isinstance(matrix, dict)
        or matrix.get("policy") != "offline-extractor"
        or not matrix.get("profiles")
    ):
        parser.error("Expected an engineering-v2 comparison.json")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(render(runs, matrix), encoding="utf8", newline="\n")
    print(args.out)


if __name__ == "__main__":
    main()
