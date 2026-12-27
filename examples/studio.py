"""Build a portable demo using only scripted fixtures and the checked-in baseline."""

import asyncio
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from deep_research_agent.engineering_bench import DATA, execute, load
from deep_research_agent.graph import DeepResearchGraph
from deep_research_agent.models import ResearchReport, ResearchRequest
from deep_research_agent.service import ResearchService
from deep_research_agent.studio import project, render
from examples import adaptive_demo, react_team_demo, shared_team_demo


def load_baseline():
    matrix = json.loads(Path("docs/engineering-v2-results.json").read_bytes())
    if matrix["dataset_sha256"] != hashlib.sha256(DATA.read_bytes()).hexdigest():
        raise ValueError("Benchmark dataset changed. Refresh the baseline first.")
    return matrix


async def build(directory):
    matrix = await asyncio.to_thread(load_baseline)
    runs = []
    for demo, model, corpus, profile, title in (
        (
            shared_team_demo,
            shared_team_demo.DemoModel(),
            shared_team_demo.Sources(),
            "shared_team",
            "Atlas v2 快照保留期争议",
        ),
        (
            react_team_demo,
            react_team_demo.DemoWorker(),
            react_team_demo.Corpus(),
            "react_team",
            "Atlas v2 恢复窗口交接",
        ),
    ):
        graph = DeepResearchGraph(model=model, search_provider=corpus, page_fetcher=corpus)
        service = ResearchService(graph, run_directory=directory)
        report = await service.run(
            ResearchRequest(question=demo.QUESTION, profile=profile, max_iterations=4)
        )
        runs.append(project(report, title))
    gap = await adaptive_demo.example(directory, "gap", "adaptive")
    runs.append(project(gap, "Atlas v2 自适应补查"))
    row = next(r for r in load() if r["id"] == "py-division-follow")
    for profile in ("shared_team", "adaptive"):
        for mode in ("standard", "tight"):
            budget = matrix[mode + "_budget"]
            result = await execute(row, profile, directory, budget)
            report = ResearchReport.model_validate_json(
                (directory / "runs" / f"{result.run_id}.json").read_bytes()
            )
            title = f"追查附录 · {profile} · 上限 {budget['max_model_calls']} 次"
            runs.append(
                dict(
                    **project(report, title),
                    mode=mode,
                    passed=result.passed,
                    failure=result.diagnosis.primary,
                    case=row["id"],
                )
            )
    return runs, matrix


def main():
    with TemporaryDirectory() as temp:
        runs, matrix = asyncio.run(build(Path(temp)))
    target = Path("data/evaluations/studio/index.html")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render(runs, matrix, demo=True), encoding="utf8", newline="\n")
    print(target.resolve())


if __name__ == "__main__":
    main()
