"""Deterministic control-flow tests. No external models or network."""

import argparse
import asyncio
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from deep_research_agent.context import build_context
from deep_research_agent.graph import DeepResearchGraph
from deep_research_agent.holdout import Library, review, worker_plan
from deep_research_agent.models import (
    CitationAssessment,
    ResearchPlan,
    ResearchRequest,
    SharedAction,
)
from deep_research_agent.service import ResearchService
from deep_research_agent.studio import project, render
from deep_research_agent.worker_recovery import diagnostics
from tests.fakes import FakeResearchModel


class Worker(FakeResearchModel):
    supports_retrieval = True

    def __init__(self, mode):
        super().__init__()
        self.mode = mode

    async def create_plan(self, question):
        return self._result(
            ResearchPlan(
                objective=question, subquestions=["查当期开放细则", "确认适用条件", "复核备份记录"]
            )
        )

    async def decide_action(self, question, task, sources, *, evidence):
        build_context(
            sources, question, evidence, limit=10 if self.mode == "hidden" else 2000, per_source=320
        )
        ids = ["S4"]
        key = task["task_id"]
        feedback = task.get("correction")
        if self.mode == "mixed" and not (
            feedback and feedback["blocked"] == ["S3"] and "S4" in feedback["allowed"]
        ):
            ids = ["S1", "S3", "S4"]
        if key == "W1" and self.mode == "fail" and task["worker"] == "W1":
            raise RuntimeError("worker offline")
        if self.mode == "duplicate" and key == "W1" and not feedback:
            return self._result(SharedAction(action="web_search", query="查当期开放细则"))
        if self.mode == "timeout" and key == "W1" and not feedback:
            return self._result(SharedAction(action="web_search", query="missing"))
        if self.mode == "unknown":
            ids = ["S700"]
        return self._result(SharedAction(action="finish", source_ids=ids, note="见备份说明。"))

    async def write_report(self, question, plan, sources, gap_analysis, *, evidence, **kwargs):
        build_context(sources, question, evidence, limit=2000, per_source=320)
        return self._result(sources[3].content + " [S4]。")

    async def verify_citations(self, question, report, sources, *, evidence):
        return self._result(CitationAssessment(valid=True))


def fixture(path, case, mode, enabled, budget=9, conn=None):
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    from deep_research_agent.service import checkpoint_serializer

    class Unavailable(Library):
        async def fetch_text(self, url):
            if mode == "missing" and url.endswith("-3"):
                return ""
            return await super().fetch_text(url)

        async def search(self, query, *, max_results):
            if query == "missing":
                raise TimeoutError("simulated")
            return await super().search(query, max_results=max_results)

    corpus = Unavailable(case.pages, case.fault)
    graph = DeepResearchGraph(
        model=Worker(mode),
        search_provider=corpus,
        page_fetcher=corpus,
        reference_catalog=corpus.catalog,
        retry_attempts=1,
        checkpointer=AsyncSqliteSaver(conn, serde=checkpoint_serializer()) if conn else None,
    )
    return ResearchService(graph, run_directory=path, checkpoint_connection=conn), ResearchRequest(
        question=case.question,
        profile="adaptive",
        worker_recovery=enabled,
        answer_repair=True,
        max_model_calls=budget,
        max_iterations=4,
        max_reference_hops=2,
    )


OUT = Path("data/evaluations/workers-v1-offline")
EXPECTED = Path("docs/workers-v1-offline.json")
MODES = ("clean", "mixed", "fail", "duplicate", "timeout", "unknown", "missing")


async def measure(directory):
    trials, meta = worker_plan()
    runs = []
    matrix = {}
    for mode in MODES:
        totals = {arm: Counter() for arm in meta["profiles"]}
        for _, case, arm in trials:
            service, request = fixture(directory, case, mode, arm == "recovery")
            report = await service.run(request)
            stats = diagnostics(report)
            evidence = review(case, report)
            if (
                report.metrics.model_calls > 9
                or report.metrics.search_queries > 10
                or not evidence["fault_triggered"]
                or evidence["all_required"] != (mode != "missing")
            ):
                raise ValueError(f"Unexpected budget or retrieval: {mode}/{case.id}")
            passed = (
                stats["refused"]
                if mode == "missing"
                else report.citation_assessment.valid
                and all(f in report.answer_markdown for f in case.facts)
            )
            totals[arm].update(stats)
            totals[arm].update(
                dict(
                    false_refusals=int(stats["refused"] and mode != "missing"),
                    correct_refusals=int(stats["refused"] and mode == "missing"),
                    passed=int(passed),
                    calls=report.metrics.model_calls,
                    searches=report.metrics.search_queries,
                )
            )
            runs.append(
                dict(
                    **project(report, f"{case.id} · {mode} · {arm}"),
                    case=case.id,
                    arm=arm,
                    mode=mode,
                    passed=passed,
                )
            )
        matrix[mode] = totals
    return dict(
        policy="worker-fixtures",
        dataset_sha256=meta["dataset_sha256"],
        cases=meta["cases"],
        matrix=matrix,
    ), runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        result, runs = asyncio.run(measure(Path(tmp)))
    if args.check and json.loads(EXPECTED.read_bytes()) != result:
        raise ValueError("Worker recovery matrix changed")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf8", newline="\n"
    )
    (OUT / "index.html").write_text(render(runs, result, demo=True), encoding="utf8", newline="\n")
    print(len(runs), "offline runs", OUT)


if __name__ == "__main__":
    main()
