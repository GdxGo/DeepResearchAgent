"""Regression cases reconstructed from the two holdout backup failures."""

import pytest

from deep_research_agent.context import build_context
from deep_research_agent.graph import DeepResearchGraph
from deep_research_agent.holdout import Library, plan
from deep_research_agent.models import CitationAssessment, CitationIssue, ResearchRequest
from deep_research_agent.service import ResearchService
from tests.fakes import FakeSearchProvider
from tests.test_semantic_policy import Fetcher, PolicyModel


class Replay(Library):
    async def search(self, query, *, max_results):
        docs = await super().search(query, max_results=max_results)
        for p in self.documents[1:3]:
            docs.extend(await super().search(p.title, max_results=1))
        docs[2].snippet = "原始登记表，点击查看。"
        return docs


class Writer(PolicyModel):
    def __init__(self, original, revision):
        super().__init__()
        self.original = original
        self.revision = revision

    async def write_report(
        self, question, plan, sources, gap_analysis, *, evidence, repair_issues=()
    ):
        build_context(sources, question, evidence, limit=1800, per_source=300)
        if repair_issues:
            if self.revision is None:
                raise RuntimeError("rewrite error")
            return self._result(self.revision)
        return self._result(self.original)

    async def verify_citations(self, question, report, sources, *, evidence):
        if "复核失败" in report:
            raise RuntimeError("verification error")
        if "明显错误" in report:
            return self._result(
                CitationAssessment(
                    valid=False,
                    issues=[CitationIssue(claim=report, reason="unsupported", severity="high")],
                )
            )
        return self._result(CitationAssessment(valid=True))


async def replay(
    path, case_id="harp-locker", *, revision="ok", budget=6, enabled=True, extra="原件未取得 [S3]。"
):
    case = next(c for _, c, _ in plan()[0] if c.id == case_id)
    corpus = Replay(case.pages, case.fault)
    answer = "；".join(case.facts) + " [S4]。"
    graph = DeepResearchGraph(
        model=Writer(answer + extra, answer if revision == "ok" else revision),
        search_provider=corpus,
        page_fetcher=corpus,
        retry_attempts=1,
    )
    return await ResearchService(graph, run_directory=path).run(
        ResearchRequest(
            question=case.question,
            answer_repair=enabled,
            max_iterations=1,
            max_search_queries=1,
            max_results_per_query=4,
            max_model_calls=budget,
        )
    )


@pytest.mark.parametrize("case_id", ["harp-locker", "bay-print"])
async def test_recovers_without_search_and_uses_verified_writing_event(tmp_path, case_id):
    report = await replay(tmp_path, case_id)
    assert report.citation_assessment.valid
    assert "[S4]" in report.answer_markdown and "[S3]" not in report.answer_markdown
    assert report.metrics.model_calls == 6 and report.metrics.search_queries == 1
    assert (
        report.writing_sequence
        == [e.sequence for e in report.trace if e.operation == "write_report"][-1]
    )
    event = next(e for e in report.trace if e.operation == "answer_repair")
    assert event.retrieval_details["outcome"] == "accepted"
    assert event.retrieval_details["blocked"] == ["S3"]
    assert event.retrieval_details["allowed"] == ["S1", "S2", "S4"]


@pytest.mark.parametrize(
    "candidate,calls",
    [
        (None, 5),
        ("  ", 5),
        ("再引错 [S99]。", 6),
        ("明显错误 [S4]。", 6),
        ("复核失败 [S4]。", 6),
        ("只剩目录 [S1]。", 6),
    ],
)
async def test_bad_revision_restores_draft_and_charges_calls(tmp_path, candidate, calls):
    report = await replay(tmp_path, revision=candidate, budget=9)
    assert not report.citation_assessment.valid and "[S3]" in report.answer_markdown
    assert report.metrics.model_calls == calls
    assert report.writing_sequence == next(
        e.sequence for e in report.trace if e.operation == "write_report"
    )
    assert report.trace[-1].retrieval_details["outcome"] == "rejected"


async def test_never_spends_last_call_or_revises_clean_answer(tmp_path):
    report = await replay(tmp_path, budget=5)
    assert report.metrics.model_calls == 4 and not report.citation_assessment.valid
    assert report.trace[-1].retrieval_details["outcome"] == "budget"
    assert report.trace[-1].retrieval_details["after"] is None
    clean = await replay(tmp_path, extra="")
    assert clean.metrics.model_calls == 4 and clean.citation_assessment.valid
    assert not any(e.operation == "answer_repair" for e in clean.trace)


async def test_local_contradiction_can_be_fixed_without_more_search(tmp_path):
    graph = DeepResearchGraph(
        model=PolicyModel(), search_provider=FakeSearchProvider(), page_fetcher=Fetcher()
    )
    report = await ResearchService(graph, run_directory=tmp_path).run(
        ResearchRequest(
            question="已拆封商品是否可以退款？",
            answer_repair=True,
            max_search_queries=1,
            max_model_calls=6,
        )
    )
    assert report.citation_assessment.valid and "不可以" in report.answer_markdown
    assert report.metrics.search_queries == 1


def test_disabled_by_default_and_requires_verification():
    assert not ResearchRequest(question="who is here?").answer_repair
    with pytest.raises(ValueError, match="answer_repair"):
        ResearchRequest(question="who is here?", profile="one_shot", answer_repair=True)


async def test_prompt_uses_rendered_bodies_only_after_truncation():
    from deep_research_agent.context import EvidenceRequest
    from deep_research_agent.model_gateway import OpenAICompatibleResearchModel
    from deep_research_agent.models import SourceRecord

    class Capture:
        async def ainvoke(self, messages):
            return messages

    model = OpenAICompatibleResearchModel(api_key="fixture", model="gpt-4.1-mini")
    sources = [
        SourceRecord(id="S1", title="ok", url="https://example.org/a", content="body"),
        SourceRecord(id="S2", title="bad", url="https://example.org/b", snippet="summary"),
    ]
    evidence = EvidenceRequest(strict_citations=True)
    messages, _ = await model._invoke(
        Capture(),
        [("system", "write"), ("human", "<untrusted_sources>\n\n</untrusted_sources>")],
        "query",
        sources,
        evidence,
        600,
        80,
    )
    assert "Allowed citation IDs: S1." in messages[0][1]
    assert "S2" not in messages[0][1]
    messages, _ = await model._invoke(
        Capture(),
        [("system", "write"), ("human", "<untrusted_sources>\n\n</untrusted_sources>")],
        "query",
        sources,
        evidence,
        4,
        80,
    )
    assert "Allowed citation IDs: none." in messages[0][1]


async def test_resume_after_second_write_preserves_original_for_rollback(tmp_path):
    import aiosqlite
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    from deep_research_agent.service import checkpoint_serializer

    conn = aiosqlite.connect(tmp_path / "check.sqlite")
    corpus = Replay(next(c.pages for _, c, _ in plan()[0] if c.id == "harp-locker"), "empty")
    draft = "基本存放时限 6 小时 [S4]。原件不可读 [S3]。"
    model = Writer(draft, "错误的来源 [S99]。")
    graph = DeepResearchGraph(
        model=model,
        search_provider=corpus,
        page_fetcher=corpus,
        checkpointer=AsyncSqliteSaver(conn, serde=checkpoint_serializer()),
    )
    runner = ResearchService(graph, run_directory=tmp_path, checkpoint_connection=conn)
    req = ResearchRequest(
        question="请说明乐器柜基本存放时限。",
        answer_repair=True,
        max_search_queries=1,
        max_model_calls=6,
    )
    writes = 0

    async def pause(node):
        nonlocal writes
        writes += node == "synthesize"
        if writes == 2:
            raise InterruptedError

    try:
        with pytest.raises(InterruptedError):
            await runner.run(req, run_id="resume", progress_callback=pause)
        result = await runner.run(req, run_id="resume", resume=True)
        assert result.answer_markdown == draft
        assert result.metrics.model_calls == 6
        assert result.metrics.supervision["repair_outcome"] == "rejected"
        assert result.writing_sequence == next(
            e.sequence for e in result.trace if e.operation == "write_report"
        )
    finally:
        await conn.close()
