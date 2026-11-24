import pytest

from deep_research_agent.graph import DeepResearchGraph
from deep_research_agent.models import (
    CitationAssessment,
    CitationIssue,
    ResearchRequest,
    SourceRecord,
)
from deep_research_agent.service import ResearchService
from tests.fakes import (
    FailingPageFetcher,
    FakePageFetcher,
    FakeResearchModel,
    FakeSearchProvider,
    FlakySearchProvider,
)

_REPAIR_QUERY = "git revert --no-commit site:git-scm.com/docs"


class RevertRepairSearch(FakeSearchProvider):
    def __init__(self, *, has_official_source):
        self.has_official_source = has_official_source

    async def search(self, query, *, max_results):
        if query == _REPAIR_QUERY and self.has_official_source:
            return [
                SourceRecord(
                    title="Official git-revert manual",
                    url="https://git-scm.com/docs/git-revert",
                    snippet="--no-commit changes the index and working tree without a commit.",
                )
            ]
        return [SourceRecord(title="Third-party tutorial", url="https://example.com/revert")]


class RevertRepairModel(FakeResearchModel):
    def __init__(self, *, fail_rewrite):
        super().__init__()
        self.fail_rewrite = fail_rewrite

    async def write_report(self, question, plan, sources, gap_analysis, *, repair_issues=()):
        official = next((source for source in sources if source.url.host == "git-scm.com"), None)
        if not official:
            return self._result("Git revert creates a new commit [S1].")
        if self.fail_rewrite:
            raise RuntimeError("Simulated second write failure")
        assert any("official" in issue.reason for issue in repair_issues)
        return self._result(
            f"--no-commit applies inverse changes without committing [{official.id}]."
        )

    async def verify_citations(self, question, report, sources):
        if "[S2]" in report:
            return self._result(CitationAssessment(valid=True))
        return self._result(
            CitationAssessment(
                valid=False,
                issues=[
                    CitationIssue(
                        claim="Git revert creates a new commit",
                        citation_id="S1",
                        reason="Use the official manual and cover --no-commit.",
                        severity="high",
                        repair_query=_REPAIR_QUERY,
                    )
                ],
            )
        )


@pytest.mark.parametrize(
    ("max_iterations", "max_model_calls", "has_official_source", "fail_rewrite", "expected"),
    [
        (1, 6, True, False, (1, 4, False)),
        (2, 5, True, False, (1, 4, False)),
        (2, 6, False, False, (2, 4, False)),
        (2, 6, True, True, (2, 5, False)),
        (2, 6, True, False, (2, 6, True)),
    ],
)
async def test_citation_repair_uses_same_first_round_and_only_rewrites_with_new_evidence(
    tmp_path, max_iterations, max_model_calls, has_official_source, fail_rewrite, expected
):
    graph = DeepResearchGraph(
        model=RevertRepairModel(fail_rewrite=fail_rewrite),
        search_provider=RevertRepairSearch(has_official_source=has_official_source),
        page_fetcher=FakePageFetcher(),
    )
    report = await ResearchService(graph, run_directory=tmp_path).run(
        ResearchRequest(
            question="Explain git revert --no-commit with official documentation.",
            max_iterations=max_iterations,
            max_model_calls=max_model_calls,
            max_search_queries=3,
        )
    )

    assert (
        report.iterations,
        report.metrics.model_calls,
        report.citation_assessment.valid,
    ) == expected
    queries = [event.input_summary for event in report.trace if event.operation == "web_search"]
    assert queries == ["official architecture", "evaluation approach"] + (
        [_REPAIR_QUERY] if report.iterations == 2 else []
    )
    assert sum(event.operation == "analyze_gaps" for event in report.trace) == 1
    assert any(event.operation == "citation_repair" for event in report.trace)
    if report.citation_assessment.valid:
        assert "--no-commit" in report.answer_markdown and "[S2]" in report.answer_markdown
        assert report.sources[1].url.host == "git-scm.com"
    else:
        assert report.answer_markdown == "Git revert creates a new commit [S1]."
        assert report.citation_assessment.issues[0].citation_id == "S1"


async def test_research_run_collects_sources_and_persists_report(tmp_path):
    graph = DeepResearchGraph(
        model=FakeResearchModel(),
        search_provider=FakeSearchProvider(),
        page_fetcher=FakePageFetcher(),
    )
    service = ResearchService(graph, run_directory=tmp_path)

    report = await service.run(
        ResearchRequest(question="Compare two agent orchestration approaches")
    )

    assert report.citation_assessment.valid is True
    assert report.iterations == 1
    assert len(report.sources) == 2
    assert report.sources[0].id == "S1"
    assert report.metrics.model_calls == 4
    assert report.metrics.search_queries == 2
    assert report.metrics.search_credits == 4
    assert report.metrics.pages_fetched == 2
    assert report.metrics.sources_collected == 2
    assert report.metrics.token_usage.input_tokens == 40
    assert report.metrics.token_usage.output_tokens == 20
    assert [event.sequence for event in report.trace] == list(range(1, len(report.trace) + 1))
    assert {event.category for event in report.trace} >= {"model", "search", "fetch"}
    assert (tmp_path / f"{report.run_id}.json").exists()

    persisted = await service.load(report.run_id)
    assert persisted is not None
    assert persisted.metrics == report.metrics
    assert persisted.trace == report.trace


async def test_gap_analysis_triggers_a_bounded_second_round(tmp_path):
    graph = DeepResearchGraph(
        model=FakeResearchModel(require_second_round=True),
        search_provider=FakeSearchProvider(),
        page_fetcher=FakePageFetcher(),
    )
    service = ResearchService(graph, run_directory=tmp_path)

    report = await service.run(
        ResearchRequest(
            question="Research reliability patterns for autonomous agents",
            max_iterations=2,
        )
    )

    assert report.iterations == 2
    assert len(report.sources) == 3


async def test_search_budget_truncates_planned_queries(tmp_path):
    graph = DeepResearchGraph(
        model=FakeResearchModel(),
        search_provider=FakeSearchProvider(),
        page_fetcher=FakePageFetcher(),
    )
    service = ResearchService(graph, run_directory=tmp_path)

    report = await service.run(
        ResearchRequest(
            question="Compare agent orchestration with a strict search budget",
            max_search_queries=1,
        )
    )

    assert report.metrics.search_queries == 1
    assert len(report.sources) == 1
    budget_events = [event for event in report.trace if event.operation == "search_budget"]
    assert len(budget_events) == 1
    assert budget_events[0].status == "skipped"


async def test_transient_search_failure_is_retried(tmp_path):
    search = FlakySearchProvider()
    graph = DeepResearchGraph(
        model=FakeResearchModel(),
        search_provider=search,
        page_fetcher=FakePageFetcher(),
        retry_base_delay_seconds=0,
    )
    service = ResearchService(graph, run_directory=tmp_path)

    report = await service.run(
        ResearchRequest(
            question="Explain retry behavior in research agents",
            max_search_queries=1,
        )
    )

    search_event = next(event for event in report.trace if event.category == "search")
    assert search.calls == 2
    assert search_event.status == "success"
    assert search_event.attempt_count == 2
    assert report.errors == []


async def test_model_failure_produces_inspectable_fallback_report(tmp_path):
    graph = DeepResearchGraph(
        model=FakeResearchModel(fail_operation="write_report"),
        search_provider=FakeSearchProvider(),
        page_fetcher=FakePageFetcher(),
    )
    service = ResearchService(graph, run_directory=tmp_path)

    report = await service.run(
        ResearchRequest(question="Explain graceful failure in research agents")
    )

    assert "could not be generated" in report.answer_markdown
    assert report.citation_assessment.valid is False
    assert any("write_report failed" in error for error in report.errors)
    assert any(
        event.operation == "write_report" and event.status == "error" for event in report.trace
    )


async def test_non_retryable_fetch_failure_is_counted_accurately(tmp_path):
    fetcher = FailingPageFetcher()
    graph = DeepResearchGraph(
        model=FakeResearchModel(),
        search_provider=FakeSearchProvider(),
        page_fetcher=fetcher,
        retry_base_delay_seconds=0,
    )
    service = ResearchService(graph, run_directory=tmp_path)

    report = await service.run(
        ResearchRequest(
            question="Explain page extraction failure accounting",
            max_search_queries=1,
        )
    )

    fetch_event = next(event for event in report.trace if event.category == "fetch")
    assert fetcher.calls == 1
    assert fetch_event.status == "error"
    assert fetch_event.attempt_count == 1
    assert report.metrics.pages_fetched == 0
    assert len(report.errors) == 1


async def test_one_shot_profile_skips_planning_analysis_and_semantic_verification(
    tmp_path,
):
    graph = DeepResearchGraph(
        model=FakeResearchModel(),
        search_provider=FakeSearchProvider(),
        page_fetcher=FakePageFetcher(),
    )
    service = ResearchService(graph, run_directory=tmp_path)

    report = await service.run(
        ResearchRequest(
            question="Explain a one-shot research baseline with evidence",
            profile="one_shot",
            max_model_calls=1,
            max_search_queries=1,
        )
    )

    assert report.profile == "one_shot"
    assert report.metrics.model_calls == 1
    assert report.metrics.search_queries == 1
    assert report.citation_assessment.valid is True
    assert {event.operation for event in report.trace}.isdisjoint(
        {"create_plan", "analyze_gaps", "verify_citations"}
    )
    assert any(
        event.operation == "semantic_citation_verification" and event.status == "skipped"
        for event in report.trace
    )


async def test_no_verification_profile_preserves_research_loop_but_skips_judge(tmp_path):
    graph = DeepResearchGraph(
        model=FakeResearchModel(),
        search_provider=FakeSearchProvider(),
        page_fetcher=FakePageFetcher(),
    )
    service = ResearchService(graph, run_directory=tmp_path)

    report = await service.run(
        ResearchRequest(
            question="Explain a verifier ablation with cited evidence",
            profile="no_verification",
            max_model_calls=3,
        )
    )

    assert report.profile == "no_verification"
    assert report.metrics.model_calls == 3
    assert any(event.operation == "analyze_gaps" for event in report.trace)
    assert not any(event.operation == "verify_citations" for event in report.trace)


async def test_context_and_output_limits_are_aggregated_from_model_trace(tmp_path):
    graph = DeepResearchGraph(
        model=FakeResearchModel(
            evidence_context_characters=100,
            output_token_limit=4,
            output_tokens=5,
        ),
        search_provider=FakeSearchProvider(),
        page_fetcher=FakePageFetcher(),
    )
    service = ResearchService(graph, run_directory=tmp_path)

    report = await service.run(
        ResearchRequest(question="Measure model context and output budget adherence")
    )

    assert report.metrics.model_calls == 4
    assert report.metrics.evidence_context_characters == 400
    assert report.metrics.output_token_limit_total == 16
    assert report.metrics.output_token_budget_adherence is False


async def test_verifier_valid_flag_is_normalized_from_issue_severity(tmp_path):
    graph = DeepResearchGraph(
        model=FakeResearchModel(verification_valid=False),
        search_provider=FakeSearchProvider(),
        page_fetcher=FakePageFetcher(),
    )
    service = ResearchService(graph, run_directory=tmp_path)

    report = await service.run(
        ResearchRequest(question="Normalize an inconsistent verifier response")
    )

    assert report.citation_assessment.issues == []
    assert report.citation_assessment.valid is True
