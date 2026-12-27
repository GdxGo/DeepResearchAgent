from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import pytest

from deep_research_agent.audit_runs import audit
from deep_research_agent.diagnostics import diagnose, efficiency, paired
from deep_research_agent.engineering_bench import PROFILES, execute, grade, load
from deep_research_agent.evaluation import (
    CaseEvaluation,
    EvaluationRunner,
    build_ablation_report,
    load_evaluation_cases,
    render_html_report,
    summarize,
)
from deep_research_agent.graph import DeepResearchGraph
from deep_research_agent.models import ResearchReport, TraceEvent
from deep_research_agent.service import ResearchService
from deep_research_agent.snapshots import Page, SnapshotStore
from scripts.build_engineering_set import cases
from tests.fakes import FakePageFetcher, FakeResearchModel, FakeSearchProvider
from tests.test_evaluation import _report


def test_rebuild_and_group_integrity():
    rows = load()
    assert rows == list(cases())
    assert len(rows) == 100
    assert len({r["question"] for r in rows}) == 80
    # Keep the question constant while removing evidence to probe abstention.
    singles = {r["question"] for r in rows if r["category"] == "single"}
    assert singles == {r["question"] for r in rows if r["category"] == "missing"}
    assert len({r["group"] for r in rows}) == 20
    assert set(Counter(r["category"] for r in rows).values()) == {20}
    assert all(r["gold"] or r["expected"] == "abstain" for r in rows)


@pytest.mark.parametrize("profile", PROFILES)
async def test_one_family_across_profiles(tmp_path, profile):
    rows = load()[:5]
    records = [await execute(row, profile, tmp_path) for row in rows]
    assert sum(r.passed for r in records) == (4 if profile == "one_shot" else 5)
    assert all(r.hard_budget_adherence for r in records)
    if profile == "one_shot":
        assert records[2].diagnosis.primary == "retrieval"
    assert records[-1].passed
    assert efficiency(records)["tokens_per_pass"] is None


async def test_grade_rejects_false_claims_and_wrong_citations(tmp_path):
    row = load()[3]
    result = await execute(row, "full", tmp_path)
    report = ResearchReport.model_validate_json(
        (tmp_path / "runs" / f"{result.run_id}.json").read_bytes()
    )
    answer = report.answer_markdown
    assert grade(row, report) is None
    for broken in (
        answer.replace("[S1]", "[S2]"),
        answer.replace("CONFLICT", ""),
        answer.splitlines()[1],
        answer + "\nunsupported",
        answer.replace("-3", "9999"),
        answer.replace("[S2]", "[S99]"),
        "ABSTAIN",
    ):
        report.answer_markdown = broken
        assert grade(row, report) is not None


async def test_abstention_without_retrieval_not_rewarded(tmp_path):
    row = load()[4]
    result = await execute(row, "full", tmp_path)
    report = ResearchReport.model_validate_json(
        (tmp_path / "runs" / f"{result.run_id}.json").read_bytes()
    )
    assert grade(row, report) is None
    report.answer_markdown = "This must be 10"
    assert grade(row, report) == "unsupported_answer"
    report.answer_markdown = "ABSTAIN"
    report.sources = []
    assert grade(row, report) == "retrieval"


@pytest.mark.parametrize(
    "operation,category",
    [
        ("create_plan", "planning"),
        ("react_decide", "worker"),
        ("fetch_page", "fetch"),
        ("get_evidence", "evidence_read"),
        ("web_search", "retrieval"),
        ("verify_citations", "verification"),
        ("write_report", "synthesis"),
        ("knowledge_search", "knowledge"),
        ("analyze_gaps", "analysis"),
    ],
)
def test_locate_evidence_and_separate_recovery(operation, category):
    report = _report("An answer [S1].")
    report.trace = [
        TraceEvent(
            sequence=7,
            operation=operation,
            category="model",
            status="error",
            started_at=datetime.now(UTC),
            duration_ms=0,
            error_message="sensitive details",
            retrieval_details={"worker_id": "W2", "task_id": "W1"},
        )
    ]
    failure = diagnose(report, passed=False)
    assert failure.primary == category
    signal = failure.signals[0]
    assert (signal.step, signal.worker, signal.task) == (7, "W2", "W1")
    assert "sensitive" not in failure.model_dump_json()
    assert diagnose(report, passed=True).primary is None
    assert diagnose(report, passed=False, budget_ok=False).primary == "budget_overrun"


def record(key, passed):
    return CaseEvaluation(
        case_id=key,
        category="test",
        question="A question?",
        passed=passed,
        run_id=key,
        model_calls=3,
        total_tokens=10,
        usage_complete=True,
        estimated_model_cost_usd=0.2,
    )


def test_pairing_and_failure_amortization():
    first = [record("a", True), record("b", False)]
    second = [record("b", True), record("a", False)]
    assert paired(first, second) == dict(
        improved=["b"], regressed=["a"], both_passed=0, both_failed=0
    )
    with pytest.raises(ValueError):
        paired(first, second[:1])
    with pytest.raises(ValueError):
        paired(first, first + first)
    assert efficiency(first)["model_usd_per_pass"] == 0.4
    assert efficiency(first)["tokens_per_pass"] == 20
    assert efficiency(first)["model_calls_per_pass"] == 6
    first[0].estimated_model_cost_usd = None
    assert summarize(first).total_estimated_model_cost_usd is None
    assert efficiency(first)["model_usd_per_pass"] is None
    first[0].usage_complete = False
    assert efficiency(first)["tokens_per_pass"] is None
    first[0].passed = False
    assert efficiency(first)["model_calls_per_pass"] is None
    assert efficiency([])["model_usd_per_pass"] is None


async def test_archive_joins_by_run_id_and_rejects_wrong_threshold(tmp_path):
    dataset = tmp_path / "questions.jsonl"
    dataset.write_text(
        '{"id":"a","category":"test","question":"What is the test?"}', encoding="utf8"
    )
    graph = DeepResearchGraph(
        model=FakeResearchModel(),
        search_provider=FakeSearchProvider(),
        page_fetcher=FakePageFetcher(),
    )
    service = ResearchService(graph, run_directory=tmp_path)
    exp = await EvaluationRunner(service).run(
        load_evaluation_cases(dataset),
        dataset_path=dataset,
        request_config={"profile": "full"},
        model="offline",
        model_base_url=None,
    )
    result = audit(exp, tmp_path)
    assert result.cases[0].usage_complete
    assert "Diagnostics" in render_html_report(result)
    result.manifest.profile = "one_shot"
    result.manifest.pass_threshold = 0.8
    with pytest.raises(ValueError, match="threshold"):
        build_ablation_report([exp, result])
    with pytest.raises(ValueError, match="incompatible"):
        audit(result, tmp_path)
    result.cases[0].run_id = "../invalid"
    with pytest.raises(ValueError, match="invalid"):
        audit(result, tmp_path)


@pytest.mark.parametrize("matching", [True, False])
def test_concurrent_snapshot_only_accepts_identical_winner(monkeypatch, tmp_path, matching):
    store = SnapshotStore(tmp_path)
    page = Page(text="Shared evidence")

    def contention(tmp, target):
        target.write_bytes(tmp.read_bytes() if matching else b"corrupt")
        raise PermissionError("busy")

    monkeypatch.setattr(Path, "replace", contention)
    if matching:
        assert store.load(store.save(page)) == page
    else:
        with pytest.raises(PermissionError):
            store.save(page)
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("profile", PROFILES)
async def test_tight_budget_follow(tmp_path, profile):
    from deep_research_agent.engineering_bench import BUDGET

    case = await execute(load()[2], profile, tmp_path, {**BUDGET, "max_model_calls": 6})
    assert case.hard_budget_adherence
    assert case.passed == (profile in {"full", "multi_agent", "adaptive"})
    if not case.passed:
        assert case.diagnosis.primary == "retrieval"
