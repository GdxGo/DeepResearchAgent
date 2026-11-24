import json

import pytest

from deep_research_agent.evaluation import (
    EvaluationCase,
    EvaluationRunner,
    build_ablation_report,
    load_evaluation_cases,
    persist_ablation_report,
    persist_experiment,
    score_report,
)
from deep_research_agent.graph import DeepResearchGraph
from deep_research_agent.models import (
    CitationAssessment,
    GapAnalysis,
    ResearchPlan,
    ResearchReport,
    ResearchRequest,
    RunMetrics,
    SourceRecord,
    TokenUsage,
)
from deep_research_agent.service import ResearchService
from tests.fakes import FakePageFetcher, FakeResearchModel, FakeSearchProvider


def _report(answer: str, *, citation_valid: bool = True) -> ResearchReport:
    return ResearchReport(
        run_id="test-run",
        question="Compare?",
        answer_markdown=answer,
        plan=ResearchPlan(objective="Evaluate", subquestions=["evaluation"]),
        sources=[
            SourceRecord(
                id="S1",
                title="Primary documentation",
                url="https://docs.example.com/agent",
                content="Substantive primary evidence.",
            )
        ],
        iterations=1,
        gap_analysis=GapAnalysis(enough_evidence=True, coverage_score=1),
        citation_assessment=CitationAssessment(valid=citation_valid),
        metrics=RunMetrics(
            elapsed_ms=1_500,
            model_calls=4,
            search_queries=1,
            search_credits=2,
            pages_fetched=1,
            sources_collected=1,
            token_usage=TokenUsage(input_tokens=100, output_tokens=50),
            evidence_context_characters=500,
            output_token_limit_total=1_000,
            output_token_budget_adherence=True,
        ),
    )


def test_score_report_calculates_quality_and_budget_metrics():
    case = EvaluationCase(
        id="case-1",
        category="comparison",
        question="Compare state management and testing approaches.",
        required_topics=["state management", "testing"],
    )
    request = ResearchRequest(
        question=case.question,
        max_iterations=1,
        max_search_queries=1,
        max_total_sources=1,
        max_model_calls=4,
    )
    report = _report(
        "State management is explicit and inspectable [S1].\n\n"
        "Testing uses deterministic collaborators [S1]."
    )

    result = score_report(case, request, report)

    assert result.passed is True
    assert result.quality_score == 1
    assert result.lexical_topic_coverage == 1
    assert result.citation_id_precision == 1
    assert result.citation_coverage_proxy == 1
    assert result.hard_budget_adherence is True
    assert result.total_tokens == 150
    assert result.deterministic_quality_proxy == 1
    assert result.evidence_context_characters == 500
    assert result.output_token_budget_adherence is True


def test_score_report_rejects_unknown_citations_and_missing_topics():
    case = EvaluationCase(
        id="case-2",
        category="citation",
        question="Explain trajectory and failure diagnosis.",
        required_topics=["trajectory", "failure diagnosis"],
    )
    request = ResearchRequest(question=case.question)
    report = _report(
        "Trajectory data is useful [S1]. Another unsupported statement appears [S9].",
        citation_valid=False,
    )

    result = score_report(case, request, report)

    assert result.passed is False
    assert result.lexical_topic_coverage == 0.5
    assert result.citation_id_precision == 0.5
    assert "failure diagnosis" in result.missing_topics
    assert "Citation verifier rejected the report." in result.failure_reasons


def test_dataset_loader_reports_duplicate_ids(tmp_path):
    dataset = tmp_path / "cases.jsonl"
    line = {
        "id": "duplicate",
        "category": "test",
        "question": "A sufficiently long evaluation question?",
        "required_topics": [],
    }
    dataset.write_text(
        f"{json.dumps(line)}\n{json.dumps(line)}\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Duplicate evaluation case ID on line 2"):
        load_evaluation_cases(dataset)


async def test_runner_persists_reproducible_json_and_safe_html(tmp_path, monkeypatch):
    dataset = tmp_path / "cases.jsonl"
    dataset.write_text(
        json.dumps(
            {
                "id": "<unsafe-case>",
                "category": "test",
                "question": "Explain state management and testing with evidence.",
                "required_topics": ["state management", "testing"],
            }
        ),
        encoding="utf-8",
    )
    cases = load_evaluation_cases(dataset)
    graph = DeepResearchGraph(
        model=FakeResearchModel(),
        search_provider=FakeSearchProvider(),
        page_fetcher=FakePageFetcher(),
    )
    service = ResearchService(graph, run_directory=tmp_path / "runs")
    runner = EvaluationRunner(service)
    request_config = {
        "max_iterations": 1,
        "max_results_per_query": 2,
        "max_search_queries": 2,
        "max_total_sources": 2,
        "max_model_calls": 4,
        "max_elapsed_seconds": 60,
    }
    monkeypatch.chdir(tmp_path)

    experiment = await runner.run(
        cases,
        dataset_path=dataset,
        request_config=request_config,
        model="fake-model",
        model_base_url=None,
    )
    json_path, html_path = persist_experiment(experiment, tmp_path / "evaluations")

    assert experiment.summary.case_count == 1
    assert experiment.summary.passed_cases == 1
    assert experiment.manifest.dataset_sha256
    assert experiment.manifest.request_config == request_config
    assert json_path.exists()
    rendered_html = html_path.read_text(encoding="utf-8")
    assert "&lt;unsafe-case&gt;" in rendered_html
    assert "<unsafe-case>" not in rendered_html
    persisted = json.loads(json_path.read_text(encoding="utf-8"))
    assert persisted["summary"]["success_rate"] == 1


async def test_controlled_ablation_compares_profiles_with_identical_budgets(tmp_path, monkeypatch):
    dataset = tmp_path / "cases.jsonl"
    dataset.write_text(
        json.dumps(
            {
                "id": "ablation-case",
                "category": "test",
                "question": "Explain state management and testing with cited evidence.",
                "required_topics": ["state management", "testing"],
            }
        ),
        encoding="utf-8",
    )
    graph = DeepResearchGraph(
        model=FakeResearchModel(),
        search_provider=FakeSearchProvider(),
        page_fetcher=FakePageFetcher(),
    )
    runner = EvaluationRunner(ResearchService(graph, run_directory=tmp_path / "runs"))
    common_config = {
        "max_iterations": 1,
        "max_results_per_query": 2,
        "max_search_queries": 2,
        "max_total_sources": 2,
        "max_model_calls": 4,
        "max_elapsed_seconds": 60,
    }
    monkeypatch.chdir(tmp_path)
    reports = []
    for profile in ["full", "no_verification", "one_shot"]:
        reports.append(
            await runner.run(
                load_evaluation_cases(dataset),
                dataset_path=dataset,
                request_config={**common_config, "profile": profile},
                model="fake-model",
                model_base_url=None,
            )
        )

    comparison = build_ablation_report(reports)
    json_path, html_path = persist_ablation_report(comparison, tmp_path / "evaluations")

    variants = {variant.profile: variant for variant in comparison.variants}
    assert variants["full"].model_call_reduction_vs_baseline == 0
    assert variants["no_verification"].model_call_reduction_vs_baseline == 0.25
    assert variants["one_shot"].model_call_reduction_vs_baseline == 0.75
    assert json_path.exists()
    assert "one_shot" in html_path.read_text(encoding="utf-8")
