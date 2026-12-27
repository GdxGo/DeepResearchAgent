"""Re-diagnose archived experiments locally without contacting model providers."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from deep_research_agent.diagnostics import diagnose
from deep_research_agent.evaluation import (
    ExperimentReport,
    build_ablation_report,
    persist_ablation_report,
    persist_experiment,
    summarize,
)
from deep_research_agent.models import ResearchReport


def audit(experiment, directory):
    if not re.fullmatch(r"eval-[A-Za-z0-9_-]+", experiment.manifest.experiment_id):
        raise ValueError("Invalid experiment ID")
    report = experiment.model_copy(deep=True)
    for row in report.cases:
        if not row.run_id or not row.run_id.isalnum():
            raise ValueError(f"{row.case_id}: missing or invalid run ID")
        run = ResearchReport.model_validate_json((directory / (row.run_id + ".json")).read_bytes())
        if (
            run.run_id != row.run_id
            or run.question != row.question
            or run.profile != report.manifest.profile
            or row.model_calls != run.metrics.model_calls
            or row.total_tokens != run.metrics.token_usage.total_tokens
        ):
            raise ValueError(f"{row.case_id}: incompatible run and experiment")
        row.diagnosis = diagnose(
            run,
            passed=row.passed,
            budget_ok=row.hard_budget_adherence,
            missing=bool(row.missing_topics),
        )
        row.usage_complete = bool(
            row.model_calls
            and sum(e.category == "model" and e.usage.total_tokens > 0 for e in run.trace)
            == row.model_calls
        )
    report.summary = summarize(report.cases)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--runs", type=Path, default=Path("data/runs"))
    parser.add_argument("--out", type=Path, default=Path("data/evaluations/audit"))
    args = parser.parse_args()
    if args.out.resolve() in (args.directory.resolve(), args.runs.resolve()):
        parser.error("Choose a separate output directory.")
    reports = [
        audit(ExperimentReport.model_validate_json(f.read_bytes()), args.runs)
        for f in sorted(args.directory.glob("eval-*.json"))
    ]
    comparison = build_ablation_report(reports)
    for report in reports:
        signals = Counter(s.category for r in report.cases for s in r.diagnosis.signals)
        print(
            report.manifest.profile, report.summary.passed_cases, report.summary.efficiency, signals
        )
        persist_experiment(report, args.out)
    print(persist_ablation_report(comparison, args.out)[1])
    (args.out / "paired.json").write_text(
        json.dumps({v.profile: v.paired_outcomes for v in comparison.variants}, indent=2),
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
