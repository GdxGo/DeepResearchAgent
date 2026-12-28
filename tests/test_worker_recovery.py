"""Worker submissions must be backed by what that worker actually saw."""

import pytest

from deep_research_agent.context import EvidenceRequest
from deep_research_agent.holdout import repair_plan
from deep_research_agent.model_gateway import OpenAICompatibleResearchModel
from deep_research_agent.models import (
    ResearchRequest,
    SourceRecord,
)
from examples.worker_replay import fixture


def setup(path, mode="mixed", case_id="cove-lab", budget=9, enabled=True, conn=None):
    case = next(c for _, c, _ in repair_plan()[0] if c.id == case_id)
    return fixture(path, case, mode, enabled, budget, conn)


async def trial(path, **kwargs):
    service, req = setup(path, **kwargs)
    return await service.run(req)


@pytest.mark.parametrize("case_id", ["cove-lab", "brass-key", "haze-walk"])
async def test_invalid_backup_submissions_get_specific_feedback(tmp_path, case_id):
    report = await trial(tmp_path, case_id=case_id)
    assert report.citation_assessment.valid and "[S4]" in report.answer_markdown
    assert report.metrics.model_calls == 9 and report.metrics.search_queries == 5
    stats = report.metrics.collaboration
    assert stats["worker_rejections"] == stats["worker_retries"] == stats["worker_recovered"] == 3
    assert all(f["source_ids"] == ["S4"] for f in report.team_memory["findings"].values())


@pytest.mark.parametrize("mode", ["fail", "duplicate"])
async def test_idle_peer_retries_without_repeating_search(tmp_path, mode):
    report = await trial(tmp_path, mode=mode)
    assert report.metrics.collaboration["worker_reassignments"] == 1
    assert report.team_memory["findings"]["W1"]["worker"] == "W2"
    assert report.metrics.model_calls == 7 and report.metrics.search_queries == 5
    assert report.gap_analysis.enough_evidence


@pytest.mark.parametrize("mode", ["unknown", "hidden"])
async def test_unseen_and_invented_ids_still_abstain_after_one_retry(tmp_path, mode):
    report = await trial(tmp_path, mode=mode)
    assert report.writing_sequence is None and not report.team_memory.get("findings")
    assert report.metrics.collaboration["worker_retries"] == 3
    assert report.metrics.collaboration["worker_recovered"] == 0
    assert report.metrics.model_calls == 7


async def test_no_extra_call_when_only_writing_budget_left(tmp_path):
    report = await trial(tmp_path, budget=4)
    assert report.metrics.collaboration["worker_retries"] == 0
    assert report.writing_sequence is None and report.metrics.model_calls == 2
    assert report.metrics.collaboration["worker_rejections"] == 1


async def test_disabled_behavior_and_unsupported_profiles(tmp_path):
    report = await trial(tmp_path, enabled=False)
    assert report.writing_sequence is None and "worker_retries" not in report.metrics.collaboration
    with pytest.raises(ValueError, match="worker_recovery"):
        ResearchRequest(question="What went wrong?", worker_recovery=True, profile="full")


async def test_worker_prompt_and_snippets():
    class Capture:
        async def ainvoke(self, messages):
            return messages[0][1]

    sources = [
        SourceRecord(id="S1", title="A", url="https://example.org/a", content="abc"),
        SourceRecord(id="S2", title="B", url="https://example.org/b", snippet="summary"),
    ]
    model = OpenAICompatibleResearchModel(api_key="fixture", model="gpt-4.1-mini")
    prompt, _ = await model._invoke(
        Capture(),
        [("system", "worker"), ("human", "<untrusted_sources>\n\n</untrusted_sources>")],
        "query",
        sources,
        EvidenceRequest(worker_recovery=True),
        600,
        60,
    )
    assert "source_ids: S1." in prompt and "S2" not in prompt


async def test_resume_reassignment_without_recharging(tmp_path):
    import aiosqlite

    conn = aiosqlite.connect(tmp_path / "run.sqlite")
    service, req = setup(tmp_path, mode="fail", conn=conn)

    async def pause(step):
        if step == "react":
            raise InterruptedError

    try:
        with pytest.raises(InterruptedError):
            await service.run(req, run_id="recover", progress_callback=pause)
        report = await service.run(req, run_id="recover", resume=True)
        assert report.metrics.model_calls == 7
        assert report.team_memory["findings"]["W1"]["worker"] == "W2"
    finally:
        await conn.close()


async def test_tool_timeout_routes_to_available_reviewer(tmp_path):
    report = await trial(tmp_path, mode="timeout")
    assert report.team_memory["findings"]["W1"]["worker"] == "W2"
    assert report.metrics.search_queries == 6 and report.metrics.model_calls == 7
    assert report.metrics.collaboration["worker_recovered"] == 1


def test_stale_finding_is_not_a_recovery():
    from types import SimpleNamespace

    from deep_research_agent.worker_recovery import counts

    old = SimpleNamespace(
        operation="react_action",
        status="success",
        retrieval_details=dict(action="finish", task_id="W1"),
    )
    retry = SimpleNamespace(
        operation="react_decide", retrieval_details=dict(task_id="W1", retry=True)
    )
    assert counts([old, retry])["worker_recovered"] == 0
    assert counts([old, retry, old])["worker_recovered"] == 1
