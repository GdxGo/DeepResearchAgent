from deep_research_agent.model_gateway import _render_sources
from deep_research_agent.models import SourceRecord


def test_source_digest_respects_global_context_budget_and_keeps_all_source_ids():
    sources = [
        SourceRecord(
            id=f"S{index}",
            title=f"Source {index}",
            url=f"https://example.com/{index}",
            content="x" * 10_000,
        )
        for index in range(1, 5)
    ]

    digest = _render_sources(
        sources,
        max_content_per_source=4_000,
        max_total_content=2_000,
    )

    assert len(digest) <= 2_000
    assert all(f"[S{index}]" in digest for index in range(1, 5))
    content_lengths = [section.count("x") for section in digest.split("\n\n")]
    assert max(content_lengths) - min(content_lengths) <= 1


def test_bm25_packs_each_query_and_reuses_short_source_budget():
    from deep_research_agent.context import EvidenceRequest, build_context

    sources = [
        SourceRecord(id=f"S{i}", title="a", url=f"https://example.com/{i}", content=t)
        for i, t in enumerate(["TPMI 1", "MCS 27 " + "乙" * 500, "TPMI 1"], 1)
    ]
    for budget in (0, 1, 98, 300, 460, 1700):
        req = EvidenceRequest("bm25", ["TPMI", "MCS 27", "unseen"])
        rendered = build_context(sources, "TPMI and MCS 27", req, limit=budget, per_source=400)
        assert len(rendered) <= budget
        for span in req.audit.spans:
            original = next(s.content for s in sources if s.id == span.source_id)
            assert original[span.start : span.end] == span.text
            assert span.text in rendered
        if budget == 460:
            assert rendered.count("TPMI 1") == 1
            assert rendered.count("乙") > 200
            assert req.audit.uncovered == ["unseen"]


async def test_byte_bound_accounts_for_prompt_history_and_output():
    from deep_research_agent.context import EvidenceRequest
    from deep_research_agent.model_gateway import ModelStageLimits
    from deep_research_agent.models import GapAnalysis, ResearchPlan
    from deep_research_agent.replay import ReplayModel

    model = ReplayModel(
        ["规则"],
        ModelStageLimits(context_window_tokens=2300, report_output_tokens=256, safety_tokens=256),
    )
    req = EvidenceRequest("bm25", ["规则"])
    result = await model.write_report(
        "规则如何执行",
        ResearchPlan(objective="检查", subquestions=["规则"]),
        [SourceRecord(id="S1", title="a", url="https://example.com", content="规则" * 3000)],
        GapAnalysis(enough_evidence=False, coverage_score=0, missing_topics=["遗漏" * 50]),
        evidence=req,
    )
    assert 0 < result.evidence_context_characters == len(model.inputs[0])
    assert req.audit.input_token_upper_bound + 256 + 256 <= 2300
