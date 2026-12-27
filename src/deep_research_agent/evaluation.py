"""Reproducible evaluation metrics and experiment reporting."""

import asyncio
import hashlib
import html
import json
import platform
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean, median
from typing import cast
from urllib.parse import urlsplit
from uuid import uuid4

from pydantic import BaseModel, Field

from deep_research_agent.diagnostics import Diagnosis, diagnose, efficiency, paired
from deep_research_agent.models import (
    REACT_PROFILES,
    ResearchProfile,
    ResearchReport,
    ResearchRequest,
)
from deep_research_agent.service import ResearchService

_CITATION_PATTERN = re.compile(r"\[(S\d+)\]")
_SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?。！？])\s+|\n+")


class EvaluationCase(BaseModel):
    """One versioned question and its deterministic evaluation expectations."""

    id: str = Field(min_length=1)
    category: str = Field(min_length=1)
    question: str = Field(min_length=8)
    required_topics: list[str] = Field(default_factory=list)


class CaseEvaluation(BaseModel):
    """Metrics for one case; proxy metrics are named explicitly."""

    case_id: str
    category: str
    question: str
    run_id: str | None = None
    passed: bool = False
    diagnosis: Diagnosis = Field(default_factory=Diagnosis)
    usage_complete: bool = False
    failure_reasons: list[str] = Field(default_factory=list)
    answer_present: bool = False
    lexical_topic_coverage: float = Field(default=0.0, ge=0, le=1)
    covered_topics: list[str] = Field(default_factory=list)
    missing_topics: list[str] = Field(default_factory=list)
    citation_id_precision: float = Field(default=0.0, ge=0, le=1)
    citation_coverage_proxy: float = Field(default=0.0, ge=0, le=1)
    citation_verifier_passed: bool = False
    semantic_verification_performed: bool = True
    collaboration: dict[str, int] = Field(default_factory=dict)
    supervision: dict = Field(default_factory=dict)
    fetch_counts: dict[str, int] = Field(default_factory=dict)
    availability_counts: dict[str, int] = Field(default_factory=dict)
    fetch_success_rate: float = 0
    source_content_rate: float = Field(default=0.0, ge=0, le=1)
    source_domain_diversity: float = Field(default=0.0, ge=0, le=1)
    hard_budget_adherence: bool = False
    soft_time_budget_met: bool = False
    quality_score: float = Field(default=0.0, ge=0, le=1)
    deterministic_quality_proxy: float = Field(default=0.0, ge=0, le=1)
    error_count: int = Field(default=0, ge=0)
    trace_error_count: int = Field(default=0, ge=0)
    elapsed_ms: int = Field(default=0, ge=0)
    model_calls: int = Field(default=0, ge=0)
    search_queries: int = Field(default=0, ge=0)
    search_credits: int = Field(default=0, ge=0)
    sources_collected: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    estimated_model_cost_usd: float | None = Field(default=None, ge=0)
    evidence_context_characters: int = Field(default=0, ge=0)
    output_token_budget_adherence: bool = True


class EvaluationSummary(BaseModel):
    """Aggregate metrics suitable for experiment comparison."""

    efficiency: dict = Field(default_factory=dict)
    case_count: int = Field(ge=0)
    passed_cases: int = Field(ge=0)
    success_rate: float = Field(ge=0, le=1)
    mean_quality_score: float = Field(ge=0, le=1)
    mean_deterministic_quality_proxy: float = Field(ge=0, le=1)
    mean_lexical_topic_coverage: float = Field(ge=0, le=1)
    mean_citation_id_precision: float = Field(ge=0, le=1)
    mean_citation_coverage_proxy: float = Field(ge=0, le=1)
    citation_verifier_pass_rate: float = Field(ge=0, le=1)
    mean_source_content_rate: float = Field(ge=0, le=1)
    mean_sources_collected: float = Field(ge=0)
    hard_budget_adherence_rate: float = Field(ge=0, le=1)
    soft_time_budget_rate: float = Field(ge=0, le=1)
    median_elapsed_ms: int = Field(ge=0)
    p95_elapsed_ms: int = Field(ge=0)
    mean_total_tokens: float = Field(ge=0)
    total_model_calls: int = Field(ge=0)
    total_search_queries: int = Field(ge=0)
    total_search_credits: int = Field(ge=0)
    total_estimated_model_cost_usd: float | None = Field(default=None, ge=0)
    mean_evidence_context_characters: float = Field(ge=0)
    output_token_budget_adherence_rate: float = Field(ge=0, le=1)


class ExperimentManifest(BaseModel):
    """Configuration fingerprint required to reproduce an experiment."""

    schema_version: str = "1.0"
    experiment_id: str
    profile: ResearchProfile
    created_at: datetime
    dataset_path: str
    dataset_sha256: str
    model: str
    model_base_url: str | None = None
    model_runtime_config: dict[str, object] = Field(default_factory=dict)
    request_config: dict[str, object]
    pass_threshold: float
    python_version: str
    platform: str
    git_commit: str | None = None
    git_dirty: bool | None = None


class ExperimentReport(BaseModel):
    """Persisted benchmark artifact with manifest, aggregate, and case results."""

    manifest: ExperimentManifest
    summary: EvaluationSummary
    cases: list[CaseEvaluation]


class VariantComparison(BaseModel):
    """Comparable quality proxies and efficiency deltas for one run profile."""

    profile: ResearchProfile
    experiment_id: str
    success_rate: float = Field(ge=0, le=1)
    mean_deterministic_quality_proxy: float = Field(ge=0, le=1)
    mean_citation_coverage_proxy: float = Field(ge=0, le=1)
    mean_total_tokens: float = Field(ge=0)
    mean_evidence_context_characters: float = Field(ge=0)
    p95_elapsed_ms: int = Field(ge=0)
    total_model_calls: int = Field(ge=0)
    token_reduction_vs_baseline: float
    context_reduction_vs_baseline: float
    latency_reduction_vs_baseline: float
    model_call_reduction_vs_baseline: float
    quality_delta_vs_baseline: float
    paired_outcomes: dict = Field(default_factory=dict)
    efficiency: dict = Field(default_factory=dict)


class AblationReport(BaseModel):
    """Controlled comparison of profiles sharing a dataset and budgets."""

    schema_version: str = "1.0"
    comparison_id: str
    created_at: datetime
    dataset_sha256: str
    baseline_profile: ResearchProfile
    variants: list[VariantComparison]


class EvaluationRunner:
    """Run dataset cases sequentially to keep provider usage predictable."""

    def __init__(self, service: ResearchService) -> None:
        self._service = service

    async def run(
        self,
        cases: list[EvaluationCase],
        *,
        dataset_path: Path,
        request_config: dict[str, object],
        model: str,
        model_base_url: str | None,
        model_runtime_config: dict[str, object] | None = None,
        pass_threshold: float = 0.7,
    ) -> ExperimentReport:
        if not 0 <= pass_threshold <= 1:
            raise ValueError("pass_threshold must be between 0 and 1")
        results: list[CaseEvaluation] = []
        for case in cases:
            request = ResearchRequest(question=case.question, **request_config)
            try:
                research_report = await self._service.run(request)
                result = score_report(
                    case,
                    request,
                    research_report,
                    pass_threshold=pass_threshold,
                )
            except Exception as exc:  # Preserve a failed case instead of losing the experiment.
                result = CaseEvaluation(
                    case_id=case.id,
                    category=case.category,
                    question=case.question,
                    failure_reasons=[f"Run failed: {type(exc).__name__}."],
                    diagnosis=Diagnosis(primary="execution"),
                    semantic_verification_performed=False,
                )
            results.append(result)

        resolved_dataset, dataset_hash, git_state = await asyncio.gather(
            asyncio.to_thread(dataset_path.resolve),
            asyncio.to_thread(_sha256, dataset_path),
            asyncio.to_thread(_git_state, Path.cwd()),
        )
        commit, dirty = git_state
        manifest = ExperimentManifest(
            experiment_id=_experiment_id(),
            profile=cast(ResearchProfile, request_config.get("profile", "full")),
            created_at=datetime.now(UTC),
            dataset_path=str(resolved_dataset),
            dataset_sha256=dataset_hash,
            model=model,
            model_base_url=model_base_url,
            model_runtime_config=model_runtime_config or {},
            request_config=request_config,
            pass_threshold=pass_threshold,
            python_version=sys.version.split()[0],
            platform=platform.platform(),
            git_commit=commit,
            git_dirty=dirty,
        )
        return ExperimentReport(
            manifest=manifest,
            summary=summarize(results),
            cases=results,
        )


def load_evaluation_cases(path: Path) -> list[EvaluationCase]:
    """Load JSON Lines cases and report the exact malformed line."""

    cases: list[EvaluationCase] = []
    seen_ids: set[str] = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            case = EvaluationCase.model_validate_json(line)
        except Exception as exc:
            raise ValueError(f"Invalid evaluation case on line {line_number}: {exc}") from exc
        if case.id in seen_ids:
            raise ValueError(f"Duplicate evaluation case ID on line {line_number}: {case.id}")
        seen_ids.add(case.id)
        cases.append(case)
    if not cases:
        raise ValueError(f"Evaluation dataset is empty: {path}")
    return cases


def score_report(
    case: EvaluationCase,
    request: ResearchRequest,
    report: ResearchReport,
    *,
    pass_threshold: float = 0.7,
) -> CaseEvaluation:
    """Calculate deterministic metrics without making another model call."""

    answer = report.answer_markdown.strip()
    normalized_answer = answer.casefold()
    covered_topics = [
        topic for topic in case.required_topics if topic.casefold() in normalized_answer
    ]
    missing_topics = [
        topic for topic in case.required_topics if topic.casefold() not in normalized_answer
    ]
    topic_coverage = (
        _ratio(len(covered_topics), len(case.required_topics)) if case.required_topics else 1.0
    )

    cited_ids = set(_CITATION_PATTERN.findall(answer))
    known_ids = {source.id for source in report.sources}
    citation_precision = _ratio(len(cited_ids & known_ids), len(cited_ids))

    claim_units = _substantive_units(answer)
    cited_units = sum(bool(_CITATION_PATTERN.search(unit)) for unit in claim_units)
    citation_coverage = _ratio(cited_units, len(claim_units))

    source_count = len(report.sources)
    content_count = sum(source.availability == "body" for source in report.sources)
    domains = {
        hostname for source in report.sources if (hostname := urlsplit(str(source.url)).hostname)
    }
    source_content_rate = _ratio(content_count, source_count)
    source_domain_diversity = _ratio(len(domains), source_count)

    metrics = report.metrics
    hard_budget_adherence = (
        metrics.model_calls <= request.max_model_calls
        and metrics.search_queries
        + (metrics.knowledge_queries if report.profile in REACT_PROFILES else 0)
        <= request.max_search_queries
        and metrics.sources_collected <= request.max_total_sources
        and report.iterations <= request.max_iterations
    )
    soft_time_budget_met = metrics.elapsed_ms <= request.max_elapsed_seconds * 1_000
    citation_verifier_passed = report.citation_assessment.valid
    semantic_verification_performed = any(
        e.category == "model" and e.operation == "verify_citations" and e.status == "success"
        for e in report.trace
    )
    answer_present = bool(answer)
    quality_score = round(
        0.35 * topic_coverage
        + 0.20 * citation_precision
        + 0.20 * citation_coverage
        + 0.15 * float(citation_verifier_passed)
        + 0.10 * source_content_rate,
        4,
    )
    deterministic_quality_proxy = round(
        0.40 * topic_coverage
        + 0.25 * citation_precision
        + 0.25 * citation_coverage
        + 0.10 * source_content_rate,
        4,
    )

    failure_reasons: list[str] = []
    if not answer_present:
        failure_reasons.append("Answer is empty.")
    if not citation_verifier_passed:
        failure_reasons.append("Citation verifier rejected the report.")
    if not hard_budget_adherence:
        failure_reasons.append("A hard execution budget was exceeded.")
    if quality_score < pass_threshold:
        failure_reasons.append(
            f"Quality score {quality_score:.3f} is below threshold {pass_threshold:.3f}."
        )

    passed = (
        answer_present
        and citation_verifier_passed
        and hard_budget_adherence
        and quality_score >= pass_threshold
    )
    return CaseEvaluation(
        case_id=case.id,
        category=case.category,
        question=case.question,
        run_id=report.run_id,
        passed=passed,
        diagnosis=diagnose(
            report, passed=passed, budget_ok=hard_budget_adherence, missing=bool(missing_topics)
        ),
        usage_complete=bool(
            metrics.model_calls
            and metrics.token_usage.total_tokens
            and sum(e.category == "model" and e.usage.total_tokens > 0 for e in report.trace)
            == metrics.model_calls
        ),
        failure_reasons=failure_reasons,
        answer_present=answer_present,
        lexical_topic_coverage=topic_coverage,
        covered_topics=covered_topics,
        missing_topics=missing_topics,
        citation_id_precision=citation_precision,
        citation_coverage_proxy=citation_coverage,
        citation_verifier_passed=citation_verifier_passed,
        semantic_verification_performed=semantic_verification_performed,
        collaboration=metrics.collaboration,
        supervision=metrics.supervision,
        fetch_counts=report.metrics.fetch_counts,
        availability_counts=report.metrics.availability_counts,
        fetch_success_rate=report.metrics.fetch_success_rate,
        source_content_rate=source_content_rate,
        source_domain_diversity=source_domain_diversity,
        hard_budget_adherence=hard_budget_adherence,
        soft_time_budget_met=soft_time_budget_met,
        quality_score=quality_score,
        deterministic_quality_proxy=deterministic_quality_proxy,
        error_count=len(report.errors),
        trace_error_count=sum(event.status == "error" for event in report.trace),
        elapsed_ms=metrics.elapsed_ms,
        model_calls=metrics.model_calls,
        search_queries=metrics.search_queries,
        search_credits=metrics.search_credits,
        sources_collected=metrics.sources_collected,
        total_tokens=metrics.token_usage.total_tokens,
        estimated_model_cost_usd=metrics.estimated_model_cost_usd,
        evidence_context_characters=metrics.evidence_context_characters,
        output_token_budget_adherence=metrics.output_token_budget_adherence,
    )


def summarize(cases: list[CaseEvaluation]) -> EvaluationSummary:
    """Aggregate case results with stable empty-set behavior."""

    if not cases:
        return EvaluationSummary(
            case_count=0,
            passed_cases=0,
            success_rate=0,
            mean_quality_score=0,
            mean_deterministic_quality_proxy=0,
            mean_lexical_topic_coverage=0,
            mean_citation_id_precision=0,
            mean_citation_coverage_proxy=0,
            citation_verifier_pass_rate=0,
            mean_source_content_rate=0,
            mean_sources_collected=0,
            hard_budget_adherence_rate=0,
            soft_time_budget_rate=0,
            median_elapsed_ms=0,
            p95_elapsed_ms=0,
            mean_total_tokens=0,
            total_model_calls=0,
            total_search_queries=0,
            total_search_credits=0,
            mean_evidence_context_characters=0,
            output_token_budget_adherence_rate=0,
        )

    costs = [
        case.estimated_model_cost_usd for case in cases if case.estimated_model_cost_usd is not None
    ]
    return EvaluationSummary(
        case_count=len(cases),
        efficiency=efficiency(cases),
        passed_cases=sum(case.passed for case in cases),
        success_rate=_average_booleans(case.passed for case in cases),
        mean_quality_score=mean(case.quality_score for case in cases),
        mean_deterministic_quality_proxy=mean(case.deterministic_quality_proxy for case in cases),
        mean_lexical_topic_coverage=mean(case.lexical_topic_coverage for case in cases),
        mean_citation_id_precision=mean(case.citation_id_precision for case in cases),
        mean_citation_coverage_proxy=mean(case.citation_coverage_proxy for case in cases),
        citation_verifier_pass_rate=_average_booleans(
            case.citation_verifier_passed for case in cases
        ),
        mean_source_content_rate=mean(case.source_content_rate for case in cases),
        mean_sources_collected=mean(case.sources_collected for case in cases),
        hard_budget_adherence_rate=_average_booleans(case.hard_budget_adherence for case in cases),
        soft_time_budget_rate=_average_booleans(case.soft_time_budget_met for case in cases),
        median_elapsed_ms=round(median(case.elapsed_ms for case in cases)),
        p95_elapsed_ms=_percentile([case.elapsed_ms for case in cases], 0.95),
        mean_total_tokens=mean(case.total_tokens for case in cases),
        total_model_calls=sum(case.model_calls for case in cases),
        total_search_queries=sum(case.search_queries for case in cases),
        total_search_credits=sum(case.search_credits for case in cases),
        total_estimated_model_cost_usd=round(sum(costs), 8)
        if len(costs) == len(cases) and all(c.usage_complete for c in cases)
        else None,
        mean_evidence_context_characters=mean(case.evidence_context_characters for case in cases),
        output_token_budget_adherence_rate=_average_booleans(
            case.output_token_budget_adherence for case in cases
        ),
    )


def persist_experiment(report: ExperimentReport, output_directory: Path) -> tuple[Path, Path]:
    """Atomically persist machine-readable JSON and a standalone HTML report."""

    output_directory.mkdir(parents=True, exist_ok=True)
    stem = report.manifest.experiment_id
    json_path = output_directory / f"{stem}.json"
    html_path = output_directory / f"{stem}.html"
    _atomic_write(
        json_path,
        json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2),
    )
    _atomic_write(html_path, render_html_report(report))
    return json_path, html_path


def build_ablation_report(
    reports: list[ExperimentReport],
    *,
    baseline_profile: ResearchProfile = "full",
) -> AblationReport:
    """Validate and compare experiments that differ only by run profile."""

    if len(reports) < 2:
        raise ValueError("At least two experiment reports are required for comparison.")
    hashes = {report.manifest.dataset_sha256 for report in reports}
    if len(hashes) != 1:
        raise ValueError("Cannot compare experiments from different dataset versions.")
    case_sequences = {tuple(case.case_id for case in report.cases) for report in reports}
    if len(case_sequences) != 1:
        raise ValueError("Cannot compare experiments with different selected cases.")
    model_fingerprints = {
        json.dumps(
            {
                "model": report.manifest.model,
                "base_url": report.manifest.model_base_url,
                "runtime": report.manifest.model_runtime_config,
            },
            sort_keys=True,
        )
        for report in reports
    }
    if len(model_fingerprints) != 1:
        raise ValueError("Cannot compare experiments with different model configurations.")
    normalized_configs = {
        json.dumps(
            {
                key: value
                for key, value in report.manifest.request_config.items()
                if key != "profile"
            },
            sort_keys=True,
        )
        for report in reports
    }
    if len(normalized_configs) != 1:
        raise ValueError("Cannot compare experiments with different execution budgets.")
    if len({report.manifest.pass_threshold for report in reports}) > 1:
        raise ValueError("Cannot compare experiments with different pass thresholds.")
    by_profile = {report.manifest.profile: report for report in reports}
    if len(by_profile) != len(reports):
        raise ValueError("Each comparison profile must appear exactly once.")
    if baseline_profile not in by_profile:
        raise ValueError(f"Baseline profile is unavailable: {baseline_profile}")

    baseline = by_profile[baseline_profile].summary
    variants = [
        _compare_variant(report, baseline).model_copy(
            update={
                "paired_outcomes": paired(by_profile[baseline_profile].cases, report.cases),
                "efficiency": efficiency(report.cases),
            }
        )
        for report in sorted(reports, key=lambda item: item.manifest.profile)
    ]
    return AblationReport(
        comparison_id=f"ablation-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{uuid4().hex[:8]}",
        created_at=datetime.now(UTC),
        dataset_sha256=next(iter(hashes)),
        baseline_profile=baseline_profile,
        variants=variants,
    )


def persist_ablation_report(report: AblationReport, output_directory: Path) -> tuple[Path, Path]:
    """Persist a controlled-comparison report as JSON and standalone HTML."""

    output_directory.mkdir(parents=True, exist_ok=True)
    json_path = output_directory / f"{report.comparison_id}.json"
    html_path = output_directory / f"{report.comparison_id}.html"
    _atomic_write(
        json_path,
        json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2),
    )
    _atomic_write(html_path, render_ablation_html(report))
    return json_path, html_path


def render_ablation_html(report: AblationReport) -> str:
    """Render the efficiency/quality trade-off table for an ablation matrix."""

    rows = "".join(
        "<tr>"
        f"<td>{html.escape(item.profile)}</td>"
        f"<td>{item.mean_deterministic_quality_proxy:.3f}</td>"
        f"<td>{item.quality_delta_vs_baseline:+.3f}</td>"
        f"<td>{item.mean_total_tokens:,.0f}</td>"
        f"<td>{item.token_reduction_vs_baseline:+.1%}</td>"
        f"<td>{item.mean_evidence_context_characters:,.0f}</td>"
        f"<td>{item.context_reduction_vs_baseline:+.1%}</td>"
        f"<td>{item.p95_elapsed_ms / 1000:.1f}s</td>"
        f"<td>{item.latency_reduction_vs_baseline:+.1%}</td>"
        f"<td>{item.total_model_calls}</td>"
        f"<td>{len(item.paired_outcomes.get('improved', []))}</td>"
        f"<td>{len(item.paired_outcomes.get('regressed', []))}</td>"
        f"<td>{_number(item.efficiency.get('tokens_per_pass'))}</td>"
        f"<td>{_number(item.efficiency.get('model_usd_per_pass'), 6)}</td>"
        "</tr>"
        for item in report.variants
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ablation comparison — {html.escape(report.comparison_id)}</title>
<style>
body {{ font-family: system-ui,sans-serif; background:#f4f6f8; color:#17202a; }}
main {{ max-width:1200px; margin:0 auto; padding:32px 20px; }}
.panel {{ background:white; border:1px solid #e4e7ec; border-radius:10px; overflow:auto; }}
table {{ border-collapse:collapse; width:100%; }}
th,td {{ padding:10px; border-bottom:1px solid #eee; text-align:right; }}
th:first-child,td:first-child {{ text-align:left; }} th {{ background:#fafafa; }}
.muted {{ color:#667085; }}
</style></head><body><main>
<h1>Controlled ablation comparison</h1>
<p class="muted">
Baseline: {html.escape(report.baseline_profile)}.
Positive reduction means fewer resources than baseline.
</p>
<section class="panel"><table><thead><tr>
<th>Profile</th><th>Quality proxy</th><th>Quality Δ</th><th>Tokens</th>
<th>Token reduction</th><th>Context chars</th><th>Context reduction</th>
<th>P95 latency</th><th>Latency reduction</th><th>Model calls</th>
<th>New passes</th><th>Regressions</th><th>Tokens/pass</th><th>Model USD/pass</th>
</tr></thead><tbody>{rows}</tbody></table></section>
<p class="muted">
Quality uses deterministic proxies so all profiles are compared
on the same observable criteria.
</p>
</main></body></html>"""


def render_html_report(report: ExperimentReport) -> str:
    """Render a dependency-free report that is safe to open locally."""

    summary = report.summary
    cards = [
        ("Success rate", _percent(summary.success_rate)),
        ("Mean quality", f"{summary.mean_quality_score:.3f}"),
        ("Verifier pass", _percent(summary.citation_verifier_pass_rate)),
        ("Topic coverage", _percent(summary.mean_lexical_topic_coverage)),
        ("P95 latency", f"{summary.p95_elapsed_ms / 1000:.1f}s"),
        ("Mean tokens", f"{summary.mean_total_tokens:,.0f}"),
    ]
    card_html = "".join(
        '<div class="card">'
        f"<span>{html.escape(label)}</span>"
        f"<strong>{html.escape(value)}</strong>"
        "</div>"
        for label, value in cards
    )
    rows = "".join(_case_row(case) for case in report.cases)
    manifest_json = html.escape(
        json.dumps(report.manifest.model_dump(mode="json"), ensure_ascii=False, indent=2)
    )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Deep Research Evaluation — {html.escape(report.manifest.experiment_id)}</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 0; background: #f4f6f8; color: #17202a; }}
main {{ max-width: 1180px; margin: 0 auto; padding: 32px 20px; }}
h1 {{ margin-bottom: 4px; }} .muted {{ color: #667085; }}
.cards {{
  display: grid; grid-template-columns: repeat(auto-fit,minmax(150px,1fr));
  gap: 12px; margin: 24px 0;
}}
.card {{ background: white; border: 1px solid #e4e7ec; border-radius: 10px; padding: 14px; }}
.card span {{ display: block; color: #667085; font-size: 13px; }}
.card strong {{ font-size: 24px; }}
.panel {{
  background: white; border: 1px solid #e4e7ec; border-radius: 10px;
  overflow-x: auto; margin-top: 18px;
}}
table {{ border-collapse: collapse; width: 100%; }}
th, td {{ padding: 10px 12px; border-bottom: 1px solid #eee; text-align: left; }}
th {{ background: #fafafa; font-size: 13px; }}
.pass {{ color: #067647; }} .fail {{ color: #b42318; }}
pre {{ white-space: pre-wrap; padding: 16px; font-size: 12px; }}
details summary {{ padding: 14px; cursor: pointer; }}
</style>
</head>
<body><main>
<h1>Deep Research Evaluation</h1>
<div class="muted">
  Experiment {html.escape(report.manifest.experiment_id)} · {summary.case_count} cases
</div>
<section class="cards">{card_html}</section>
<section class="panel"><table><thead><tr>
<th>Case</th><th>Result</th><th>Diagnostics</th><th>Score</th><th>Topics</th>
<th>Citations</th><th>Sources</th><th>Latency</th><th>Tokens</th>
</tr></thead>
<tbody>{rows}</tbody></table></section>
<section class="panel"><details><summary>Reproducibility manifest</summary>
<pre>{manifest_json}</pre></details></section>
<p class="muted">
Lexical topic coverage and citation coverage are deterministic proxies,
not semantic correctness guarantees.
</p>
</main></body></html>"""


def _number(value, places=1):
    return "—" if value is None else f"{value:,.{places}f}"


def _case_row(case: CaseEvaluation) -> str:
    diagnosis = case.diagnosis
    lead = html.escape(diagnosis.primary or ("signals" if diagnosis.signals else "—"))
    details = html.escape(diagnosis.model_dump_json(indent=2))
    status_class = "pass" if case.passed else "fail"
    status = "PASS" if case.passed else "FAIL"
    return (
        "<tr>"
        f"<td>{html.escape(case.case_id)}</td>"
        f'<td class="{status_class}">{status}</td>'
        f"<td><details><summary>{lead}</summary><pre>{details}</pre></details></td>"
        f"<td>{case.quality_score:.3f}</td>"
        f"<td>{_percent(case.lexical_topic_coverage)}</td>"
        f"<td>{_percent(case.citation_coverage_proxy)}</td>"
        f"<td>{case.sources_collected}</td>"
        f"<td>{case.elapsed_ms / 1000:.1f}s</td>"
        f"<td>{case.total_tokens:,}</td>"
        "</tr>"
    )


def _compare_variant(report: ExperimentReport, baseline: EvaluationSummary) -> VariantComparison:
    summary = report.summary
    return VariantComparison(
        profile=report.manifest.profile,
        experiment_id=report.manifest.experiment_id,
        success_rate=summary.success_rate,
        mean_deterministic_quality_proxy=(summary.mean_deterministic_quality_proxy),
        mean_citation_coverage_proxy=summary.mean_citation_coverage_proxy,
        mean_total_tokens=summary.mean_total_tokens,
        mean_evidence_context_characters=(summary.mean_evidence_context_characters),
        p95_elapsed_ms=summary.p95_elapsed_ms,
        total_model_calls=summary.total_model_calls,
        token_reduction_vs_baseline=_reduction(
            baseline.mean_total_tokens, summary.mean_total_tokens
        ),
        context_reduction_vs_baseline=_reduction(
            baseline.mean_evidence_context_characters,
            summary.mean_evidence_context_characters,
        ),
        latency_reduction_vs_baseline=_reduction(baseline.p95_elapsed_ms, summary.p95_elapsed_ms),
        model_call_reduction_vs_baseline=_reduction(
            baseline.total_model_calls, summary.total_model_calls
        ),
        quality_delta_vs_baseline=(
            summary.mean_deterministic_quality_proxy - baseline.mean_deterministic_quality_proxy
        ),
    )


def _substantive_units(markdown: str) -> list[str]:
    units: list[str] = []
    for unit in _SENTENCE_SPLIT_PATTERN.split(markdown):
        cleaned = re.sub(r"^[#>*\-\d.\s]+", "", unit).strip()
        cleaned_without_citations = _CITATION_PATTERN.sub("", cleaned)
        if len(cleaned_without_citations) >= 20:
            units.append(cleaned)
    return units


def _ratio(numerator: int, denominator: int) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


def _reduction(baseline: float, current: float) -> float:
    if baseline == 0:
        return 0.0
    return (baseline - current) / baseline


def _average_booleans(values) -> float:
    values = list(values)
    return _ratio(sum(values), len(values))


def _percentile(values: list[int], percentile: float) -> int:
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, round((len(ordered) - 1) * percentile)))
    return ordered[index]


def _percent(value: float) -> str:
    return f"{value * 100:.1f}%"


def _experiment_id() -> str:
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"eval-{timestamp}-{uuid4().hex[:8]}"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_state(directory: Path) -> tuple[str | None, bool | None]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=directory,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=directory,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
        return commit, dirty
    except (OSError, subprocess.SubprocessError):
        return None, None


def _atomic_write(path: Path, content: str) -> None:
    temporary_path = path.with_suffix(f"{path.suffix}.tmp")
    temporary_path.write_text(content, encoding="utf-8")
    temporary_path.replace(path)
