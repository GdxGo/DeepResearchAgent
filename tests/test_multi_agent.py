import asyncio

import aiosqlite
import pytest
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from deep_research_agent.graph import DeepResearchGraph
from deep_research_agent.models import GapAnalysis, ResearchPlan, ResearchRequest
from deep_research_agent.service import ResearchService, checkpoint_serializer
from tests.fakes import FakePageFetcher, FakeResearchModel, FakeSearchProvider


async def run(tmp_path, model, **kwargs):
    graph = DeepResearchGraph(
        model=model, search_provider=FakeSearchProvider(), page_fetcher=FakePageFetcher()
    )
    return await ResearchService(graph, run_directory=tmp_path).run(
        ResearchRequest(
            question="Compare architecture and evaluation.", profile="multi_agent", **kwargs
        )
    )


class SplitModel(FakeResearchModel):
    def __init__(self):
        super().__init__()
        self.assignments = []
        self.both_running = asyncio.Event()

    async def analyze_gaps(self, question, plan, sources, iteration):
        (topic,) = plan.subquestions
        self.assignments.append((topic, iteration))
        if len(self.assignments) == 2:
            self.both_running.set()
        await asyncio.wait_for(self.both_running.wait(), timeout=2)
        needs_more = topic == "evaluation approach" and iteration == 1
        return self._result(
            GapAnalysis(
                enough_evidence=not needs_more,
                coverage_score=0 if needs_more else 1,
                follow_up_queries=["official architecture", "fresh data", " Fresh   DATA "]
                if needs_more
                else [],
            )
        )


async def test_resume_after_merge(tmp_path):
    model = SplitModel()
    request = ResearchRequest(
        question="Compare architecture and evaluation.", profile="multi_agent"
    )
    conn = aiosqlite.connect(tmp_path / "team.sqlite")
    graph = DeepResearchGraph(
        model=model,
        search_provider=FakeSearchProvider(),
        page_fetcher=FakePageFetcher(),
        checkpointer=AsyncSqliteSaver(conn, serde=checkpoint_serializer()),
    )
    service = ResearchService(graph, run_directory=tmp_path, checkpoint_connection=conn)

    async def pause(node):
        if node == "analyze":
            raise InterruptedError("simulate stop after merge")

    try:
        with pytest.raises(InterruptedError):
            await service.run(request, run_id="team", progress_callback=pause)
        report = await service.run(request, run_id="team", resume=True)
        assert report.gap_analysis.enough_evidence
        assert model.assignments.count(("official architecture", 1)) == 1
        assert ("official architecture", 2) not in model.assignments
        assert len(model.assignments) == 3
    finally:
        await conn.close()


async def test_worker_fanout_and_selective_revisit(tmp_path):
    model = SplitModel()
    report = await run(tmp_path, model)
    assert not report.errors
    assert sorted(model.assignments) == [
        ("evaluation approach", 1),
        ("evaluation approach", 2),
        ("official architecture", 1),
    ]
    assert [e.input_summary for e in report.trace if e.category == "search"] == [
        "official architecture",
        "evaluation approach",
        "fresh data",
    ]
    assert report.gap_analysis.enough_evidence
    assert report.metrics.model_calls == 6
    assert report.metrics.token_usage.input_tokens == 60
    assert [e.sequence for e in report.trace] == list(range(1, len(report.trace) + 1))
    assert report.citation_assessment.valid
    assert [
        e.retrieval_details["worker_id"] for e in report.trace if e.operation == "worker_review"
    ] == ["W1", "W2", "W2"]


@pytest.mark.parametrize("limit", [1, 2, 3, 4, 5, 6])
async def test_budget(tmp_path, limit):
    report = await run(
        tmp_path, FakeResearchModel(require_second_round=True), max_model_calls=limit
    )
    assert report.metrics.model_calls <= limit
    if limit >= 3:
        assert report.citation_assessment.valid
        assert (
            len(
                [e for e in report.trace if e.category == "model" and e.operation == "write_report"]
            )
            == 1
        )
    if limit == 4:
        assert any(e.operation == "analyze_gaps" for e in report.trace)


async def test_worker_failure_is_not_coverage(tmp_path):
    class Partial(FakeResearchModel):
        async def analyze_gaps(self, question, plan, sources, iteration):
            if "evaluation approach" in plan.subquestions:
                raise ValueError("unavailable")
            return await super().analyze_gaps(question, plan, sources, iteration)

    report = await run(tmp_path, Partial())
    assert report.errors
    assert report.metrics.model_calls == 5
    assert not report.gap_analysis.enough_evidence
    assert report.gap_analysis.coverage_score == 0.5
    assert "evaluation approach" in report.gap_analysis.missing_topics
    assert report.citation_assessment.valid


async def test_retrieval_scope_and_single_topic_fallback(tmp_path):
    class Reader(FakeResearchModel):
        supports_retrieval = True

        def __init__(self):
            super().__init__()
            self.requests = []

        async def analyze_gaps(self, question, plan, sources, iteration, *, evidence):
            self.requests.append(evidence)
            return await super().analyze_gaps(question, plan, sources, iteration)

        async def write_report(self, question, plan, sources, gap_analysis, *, evidence):
            return await super().write_report(question, plan, sources, gap_analysis)

        async def verify_citations(self, question, report, sources, *, evidence):
            return await super().verify_citations(question, report, sources)

    reader = Reader()
    report = await run(tmp_path, reader, retrieval="bm25")
    assert not report.errors
    a, b = reader.requests
    assert a.queries == ["official architecture"]
    assert b.queries == ["evaluation approach"]
    assert a.cache is not b.cache

    class Narrow(FakeResearchModel):
        async def create_plan(self, question):
            return self._result(ResearchPlan(objective=question, subquestions=["single"]))

    narrow = await run(tmp_path, Narrow())
    assert narrow.metrics.model_calls == 4
    assert not any(e.operation == "worker_review" for e in narrow.trace)
    assert any(e.operation == "verify_citations" for e in narrow.trace)


async def test_team_keeps_targeted_citation_repair(tmp_path):
    from tests.test_graph import RevertRepairModel, RevertRepairSearch

    graph = DeepResearchGraph(
        model=RevertRepairModel(fail_rewrite=False),
        search_provider=RevertRepairSearch(has_official_source=True),
        page_fetcher=FakePageFetcher(),
    )
    report = await ResearchService(graph, run_directory=tmp_path).run(
        ResearchRequest(
            question="Explain git revert --no-commit.",
            profile="multi_agent",
            max_model_calls=7,
            max_iterations=2,
        )
    )
    assert report.citation_assessment.valid
    assert report.metrics.model_calls == 7
    assert "[S2]" in report.answer_markdown
    assert sum(e.operation == "worker_review" for e in report.trace) == 2


async def test_fair_merge_and_all_topics_assigned(tmp_path):
    class Wide(FakeResearchModel):
        async def create_plan(self, question):
            return self._result(
                ResearchPlan(objective=question, subquestions=[f"topic{i}" for i in range(8)])
            )

        async def analyze_gaps(self, question, plan, sources, iteration):
            key = plan.subquestions[0]
            return self._result(
                GapAnalysis(
                    enough_evidence=False,
                    coverage_score=0.4,
                    follow_up_queries=[key + "-a", key + "-b"],
                )
            )

    report = await run(tmp_path, Wide(), max_search_queries=11, max_iterations=2)
    workers = [
        e.retrieval_details
        for e in report.trace
        if e.operation == "worker_review" and e.retrieval_details["round"] == 1
    ]
    assert len(workers) == 4
    assert sorted(q for w in workers for q in w["topics"]) == [f"topic{i}" for i in range(8)]
    assert [e.input_summary for e in report.trace if e.category == "search"][8:] == [
        "topic0-a",
        "topic1-a",
        "topic2-a",
    ]
