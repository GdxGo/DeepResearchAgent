"""Fault-injected answer corrections over local documents. Never contacts a provider."""

import argparse
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from deep_research_agent.context import build_context
from deep_research_agent.field_eval import material
from deep_research_agent.graph import DeepResearchGraph
from deep_research_agent.holdout import Library, repair_plan, review
from deep_research_agent.models import CitationAssessment, ResearchPlan, ResearchRequest
from deep_research_agent.service import ResearchService
from deep_research_agent.studio import project, render
from tests.fakes import FakeResearchModel

OUT = Path("data/evaluations/repair-v1-offline")
EXPECTED = Path("docs/repair-v1-offline.json")
MODES = ("clean", "outage", "unknown", "bad", "error", "tight")


class FaultWriter(FakeResearchModel):
    """Repeatable drafts. This measures control flow, not model reasoning."""

    supports_retrieval = True

    def __init__(self, mode):
        super().__init__()
        self.mode = mode

    async def create_plan(self, question):
        return self._result(ResearchPlan(objective=question, subquestions=[question[:5]]))

    async def write_report(
        self, question, plan, sources, gap_analysis, *, evidence, repair_issues=()
    ):
        build_context(sources, question, evidence, limit=2400, per_source=420)
        backup = next(s for s in sources if "核对记录。" in s.content)
        answer = f"{backup.content} [{backup.id}]。"
        if repair_issues:
            if self.mode == "error":
                raise RuntimeError("Simulated correction failure")
            if self.mode == "bad":
                return self._result("仅提供导览 [S1]。")
            return self._result(answer)
        if self.mode != "clean":
            failed = next(s.id for s in sources if s.fetch_status in ("error", "empty"))
            answer += f"原件无法访问 [{'S99' if self.mode == 'unknown' else failed}]。"
        return self._result(answer)

    async def verify_citations(self, question, report, sources, *, evidence):
        # Deliberately permissive to isolate host checks.
        return self._result(CitationAssessment(valid=True))


async def trial(case, mode, arm, path):
    corpus = Library(case.pages, case.fault)
    graph = DeepResearchGraph(
        model=FaultWriter(mode),
        search_provider=corpus,
        page_fetcher=corpus,
        reference_catalog=corpus.catalog,
        retry_attempts=1,
    )
    budget = 4 if mode == "tight" else 5
    report = await ResearchService(graph, run_directory=path, search_credits_per_query=0).run(
        ResearchRequest(
            question=case.question,
            profile="adaptive",
            answer_repair=arm == "repair",
            max_iterations=1,
            max_search_queries=3,
            max_reference_hops=2,
            max_model_calls=budget,
        )
    )
    if (
        not review(case, report)["fault_triggered"]
        or report.metrics.model_calls > budget
        or report.metrics.search_queries != 3
        or report.metrics.collaboration["reference_fallbacks"] != 1
    ):
        raise ValueError(f"Unexpected retrieval or budget: {case.id}/{arm}/{mode}")
    _, coverage, _ = material(case, report)
    passed = (
        coverage
        and report.citation_assessment.valid
        and all(f in report.answer_markdown for f in case.facts)
    )
    return dict(
        **project(report, f"{case.id} · {mode} · {arm}"),
        case=case.id,
        mode=mode,
        arm=arm,
        passed=passed,
        outcome=report.metrics.supervision.get("repair_outcome", "off"),
    )


async def measure(directory):
    trials, meta = repair_plan()
    runs = []
    matrix = {}
    for mode in MODES:
        paired = {}
        for _, case, arm in trials:
            row = await trial(case, mode, arm, directory)
            paired.setdefault(case.id, {})[arm] = row
            runs.append(row)
        matrix[mode] = dict(
            before=sum(p["catalog"]["passed"] for p in paired.values()),
            after=sum(p["repair"]["passed"] for p in paired.values()),
            extra_calls=sum(p["repair"]["calls"] - p["catalog"]["calls"] for p in paired.values()),
            outcomes=[p["repair"]["outcome"] for p in paired.values()],
        )
    return dict(
        policy="repair-fixtures",
        dataset_sha256=meta["dataset_sha256"],
        cases=meta["cases"],
        matrix=matrix,
    ), runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    with TemporaryDirectory() as temp:
        result, runs = asyncio.run(measure(Path(temp)))
    if args.check and json.loads(EXPECTED.read_bytes()) != result:
        raise ValueError("Repair regression changed")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf8", newline="\n"
    )
    (OUT / "index.html").write_text(render(runs, result, demo=True), encoding="utf8", newline="\n")
    print(len(runs), "offline runs", OUT)


if __name__ == "__main__":
    main()
