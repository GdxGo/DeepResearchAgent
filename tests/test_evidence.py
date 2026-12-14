import json

import pytest

from deep_research_agent.evidence import build_claim_evidence
from deep_research_agent.inspection import render_evidence_inspector
from deep_research_agent.models import (
    CitationAssessment,
    CitationIssue,
    GapAnalysis,
    ResearchPlan,
    ResearchReport,
    SourceRecord,
)
from deep_research_agent.service import ResearchService


def _source(*, title: str = "LangGraph persistence guide") -> SourceRecord:
    return SourceRecord(
        id="S1",
        title=title,
        url="https://example.com/persistence",
        snippet="LangGraph persists workflow state using durable checkpoints.",
        content=(
            "LangGraph persists workflow state using durable checkpoints. "
            "A stable thread identifier allows interrupted workflows to resume."
        ),
    )


def test_claim_evidence_links_sources_and_classifies_gaps():
    answer = """# Detailed architecture comparison

LangGraph persists workflow state using durable checkpoints [S1].
Human review is still required for consequential decisions.
This statement points to an unknown source [S9].
"""

    records, summary = build_claim_evidence(
        answer,
        [_source()],
        CitationAssessment(valid=True),
    )

    assert [record.claim_id for record in records] == ["C1", "C2", "C3"]
    assert [record.status for record in records] == ["linked", "uncited", "unknown_source"]
    assert records[0].citation_ids == ["S1"]
    assert records[0].evidence[0].lexical_overlap >= 0.8
    assert "durable checkpoints" in records[0].evidence[0].excerpt
    assert summary.total_claims == 3
    assert summary.cited_claims == 2
    assert summary.citation_coverage == 0.6667
    assert summary.lexical_link_rate == 0.3333


def test_verifier_issue_takes_priority_over_lexical_match():
    issue = CitationIssue(
        claim="LangGraph persists workflow state",
        citation_id="S1",
        reason="The source does not establish the stated scope.",
        severity="high",
    )

    records, summary = build_claim_evidence(
        "LangGraph persists workflow state using durable checkpoints [S1].",
        [_source()],
        CitationAssessment(valid=False, issues=[issue]),
    )

    assert records[0].status == "flagged"
    assert records[0].verifier_issues == [issue]
    assert summary.flagged_claims == 1
    assert summary.linked_claims == 0


@pytest.mark.parametrize(
    "answer",
    [
        "LangGraph persists workflow state. [S1] A thread ID identifies the run [S2].",
        "LangGraph 可以保存工作流状态。[S1] 线程编号用于定位运行记录。[S2]",
        "LangGraph persists workflow state.\n[S1]\nA thread ID identifies the run [S2].",
    ],
)
def test_post_sentence_citations_stay_with_the_preceding_claim(answer):
    records, _ = build_claim_evidence(answer, [_source()], CitationAssessment(valid=True))

    assert [record.citation_ids for record in records] == [["S1"], ["S2"]]


def test_post_sentence_citation_group_accepts_comma_separators():
    records, _ = build_claim_evidence(
        "LangGraph persists workflow state. [S1], [S2] A thread ID identifies the run [S3].",
        [_source()],
        CitationAssessment(valid=True),
    )

    assert [record.citation_ids for record in records] == [["S1", "S2"], ["S3"]]


@pytest.mark.parametrize(
    ("answer", "second_ids"),
    [
        ("The previous source has workflow details [S3]; [S4] is unrelated.", ["S4"]),
        (
            "Official documentation is missing. [S1] and [S2] are third-party tutorials.",
            ["S1", "S2"],
        ),
    ],
)
def test_source_id_as_sentence_subject_stays_with_its_own_claim(answer, second_ids):
    records, _ = build_claim_evidence(answer, [_source()], CitationAssessment(valid=True))

    assert len(records) == 2
    assert all(citation_id not in records[0].citation_ids for citation_id in second_ids)
    assert records[1].citation_ids == second_ids


def test_verifier_warning_only_flags_its_claim_when_source_is_shared():
    issue = CitationIssue(
        claim="LangGraph persists workflow state using durable checkpoints",
        citation_id="S1",
        reason="Missing qualifications.",
        severity="high",
    )
    records, _ = build_claim_evidence(
        "LangGraph persists workflow state using durable checkpoints [S1]. "
        "A stable thread identifier allows interrupted workflows to resume [S1].",
        [_source()],
        CitationAssessment(valid=False, issues=[issue]),
    )

    assert [record.status for record in records] == ["flagged", "linked"]


def test_inspection_html_escapes_report_and_source_content():
    source = _source(title='<img src=x onerror="alert(1)">')
    records, summary = build_claim_evidence(
        "The <script>alert(1)</script> claim uses durable checkpoints [S1].",
        [source],
        CitationAssessment(valid=True),
    )
    report = ResearchReport(
        run_id="safe123",
        question='<script>alert("question")</script>',
        answer_markdown="answer",
        plan=ResearchPlan(objective="safe", subquestions=["safe"]),
        sources=[source],
        iterations=1,
        gap_analysis=GapAnalysis(enough_evidence=True, coverage_score=1),
        citation_assessment=CitationAssessment(valid=True),
        claim_evidence=records,
        claim_evidence_summary=summary,
    )

    html = render_evidence_inspector(report)

    assert "<script>alert" not in html
    assert "<img src=x" not in html
    assert "&lt;script&gt;" in html
    assert "&lt;img src=x" in html
    assert 'rel="noopener noreferrer"' in html


@pytest.mark.parametrize("has_old_evidence", [False, True])
async def test_loading_legacy_report_backfills_claim_evidence(tmp_path, has_old_evidence):
    source = _source()
    report = ResearchReport(
        run_id="legacy123",
        question="Explain workflow checkpoint persistence",
        answer_markdown="LangGraph persists workflow state using durable checkpoints. [S1]",
        plan=ResearchPlan(objective="Explain", subquestions=["How?"]),
        sources=[source],
        iterations=1,
        gap_analysis=GapAnalysis(enough_evidence=True, coverage_score=1),
        citation_assessment=CitationAssessment(valid=True),
    )
    payload = report.model_dump(mode="json")
    if has_old_evidence:
        payload["claim_evidence"] = [
            {
                "claim_id": "C1",
                "claim_text": "LangGraph persists workflow state using durable checkpoints.",
                "status": "uncited",
            }
        ]
    else:
        payload.pop("claim_evidence")
        payload.pop("claim_evidence_summary")
    payload.pop("claim_evidence_method", None)
    (tmp_path / "legacy123.json").write_text(json.dumps(payload), encoding="utf-8")
    service = ResearchService(object(), run_directory=tmp_path)

    loaded = await service.load("legacy123")

    assert loaded is not None
    assert loaded.claim_evidence[0].status == "linked"
    assert loaded.claim_evidence_summary.total_claims == 1


def test_unseen_text_is_supplemental_and_cannot_create_a_link():
    from deep_research_agent.context import EvidenceRequest, build_context

    text = "About the application.\n" * 50 + "The launch code is emerald blue."
    source = SourceRecord(id="S1", title="a", url="https://example.com", content=text)
    for strategy, origin, status in [
        ("prefix", "supplemental", "weak_match"),
        ("bm25", "writing", "linked"),
    ]:
        req = EvidenceRequest(strategy, ["emerald blue"])
        build_context([source], "launch code", req, limit=1000, per_source=700)
        claims, _ = build_claim_evidence(
            "The launch code is emerald blue. [S1]",
            [source],
            CitationAssessment(valid=True),
            writing=req.audit,
        )
        item = claims[0].evidence[0]
        assert (claims[0].status, item.origin) == (status, origin)
        assert item.excerpt == text[item.start : item.end]
        if strategy == "bm25":
            assert item.chunk_id == req.audit.spans[0].chunk_id
