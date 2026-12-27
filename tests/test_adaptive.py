import aiosqlite
import pytest
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic import ValidationError

from deep_research_agent import cli, eval_cli
from deep_research_agent.adaptive import matching, topics
from deep_research_agent.evaluation import EvaluationCase, score_report
from deep_research_agent.graph import DeepResearchGraph
from deep_research_agent.models import ResearchPlan, ResearchRequest, SharedAction, SourceRecord
from deep_research_agent.service import ResearchService, checkpoint_serializer
from examples.adaptive_demo import CASES, Corpus, FixtureModel, example
from tests.fakes import FakePageFetcher, FakeResearchModel
from tests.test_mcp import catalog as catalog
from tests.test_mcp import db as db
from tests.test_mcp import remote_for, requires_db


def decisions(report):
    return [e.retrieval_details for e in report.trace if e.operation == "adaptive_route"]


@pytest.mark.parametrize(
    "case,baseline,current,widths",
    [("single", 5, 3, [0]), ("parallel", 7, 5, [2, 2]), ("gap", 8, 6, [2, 2, 1])],
)
async def test_paired_routes_preserve_evidence(tmp_path, case, baseline, current, widths):
    original = await example(tmp_path, case, "shared_team")
    new = await example(tmp_path, case, "adaptive")
    assert not new.errors and new.citation_assessment.valid
    assert original.answer_markdown == new.answer_markdown
    assert original.metrics.model_calls == baseline and new.metrics.model_calls == current
    assert new.metrics.search_queries == original.metrics.search_queries
    assert new.metrics.supervision["worker_widths"] == widths
    assert new.metrics.supervision["worker_calls"] == current - 3
    assert new.metrics.token_usage.total_tokens == 15 * current
    assert [e.sequence for e in new.trace] == list(range(1, len(new.trace) + 1))
    assert len([e for e in new.trace if e.operation == "verify_citations"]) == 1
    q = CASES[case][0]
    evaluated = score_report(
        EvaluationCase(id=case, category="fixture", question=q),
        ResearchRequest(profile="adaptive", question=q),
        new,
    )
    assert evaluated.supervision == new.metrics.supervision
    assert evaluated.hard_budget_adherence


@pytest.mark.parametrize("limit", [1, 2, 3, 4, 5, 6, 7, 8, 12])
async def test_hard_budgets(tmp_path, limit):
    result = await example(
        tmp_path,
        "parallel",
        "adaptive",
        max_model_calls=limit,
        max_search_queries=1,
        max_workers=1,
        max_total_sources=1,
    )
    assert result.metrics.model_calls <= limit
    assert result.metrics.search_queries <= 1
    assert len(result.sources) <= 1
    assert max(result.metrics.supervision["worker_widths"]) <= 1
    if limit < 3:
        assert not result.metrics.search_queries and not result.citation_assessment.valid


@pytest.mark.parametrize(
    "target,calls,exceeded", [(30, 3, True), (45, 3, False), (60, 4, False), (75, 5, False)]
)
async def test_soft_tokens_include_final_calls(tmp_path, target, calls, exceeded):
    result = await example(tmp_path, "parallel", "adaptive", soft_token_budget=target)
    assert result.metrics.model_calls == calls
    assert result.metrics.supervision["token_target_exceeded"] == exceeded
    assert result.citation_assessment.valid


async def test_no_body_no_shortcut(tmp_path):
    class Empty:
        async def fetch_text(self, url):
            return ""

    graph = DeepResearchGraph(
        model=FixtureModel(["retention"]), search_provider=Corpus(), page_fetcher=Empty()
    )
    report = await ResearchService(graph, run_directory=tmp_path).run(
        ResearchRequest(question=CASES["single"][0], profile="adaptive", max_iterations=1)
    )
    assert decisions(report)[0]["route"] == "abstain"
    assert not report.citation_assessment.valid


async def test_review_even_when_one_source_matches_for_comparison(tmp_path):
    graph = DeepResearchGraph(
        model=FixtureModel(["retention"]), search_provider=Corpus(), page_fetcher=Corpus()
    )
    report = await ResearchService(graph, run_directory=tmp_path).run(
        ResearchRequest(question="Verify the retention period", profile="adaptive")
    )
    assert decisions(report)[0]["route"] == "single_review"
    assert report.metrics.model_calls == 4


async def test_conflict_blocks_shortcut_and_keeps_verification(tmp_path):
    class PolicyCorpus:
        async def search(self, query, *, max_results):
            return [
                SourceRecord(title=f"policy{i}", url=f"https://example.org/{i}") for i in (1, 2)
            ]

        async def fetch_text(self, url):
            return "未拆封商品可以退款。" if url.endswith("1") else "未拆封商品不可以退款。"

    class PolicyModel(FakeResearchModel):
        async def create_plan(self, question):
            return self._result(ResearchPlan(objective=question, subquestions=["未拆封商品退款"]))

        async def decide_action(self, question, task, sources):
            assert task["shared"]["conflicts"]
            return self._result(SharedAction(action="finish", source_ids=["S1", "S2"], note="相反"))

        async def write_report(self, *args, **kwargs):
            return self._result("政策说法不一致 [S1] [S2]。")

    corpus = PolicyCorpus()
    report = await ResearchService(
        DeepResearchGraph(model=PolicyModel(), search_provider=corpus, page_fetcher=corpus),
        run_directory=tmp_path,
    ).run(ResearchRequest(question="未拆封商品可以退款吗？", profile="adaptive"))
    assert not report.errors
    assert decisions(report)[0]["reason"] == "conflict"
    assert report.metrics.collaboration["conflicts"] == 1
    assert report.metrics.supervision["worker_calls"] == 1


async def test_resume_after_seed_does_not_repeat_search(tmp_path):
    class Counted(Corpus):
        def __init__(self):
            self.queries = []

        async def search(self, query, *, max_results):
            self.queries.append(query)
            return await super().search(query, max_results=max_results)

    async def pause(node):
        if node == "adaptive_seed":
            raise InterruptedError

    conn = aiosqlite.connect(tmp_path / "check.sqlite")
    corpus = Counted()
    q, subjects = CASES["gap"]
    graph = DeepResearchGraph(
        model=FixtureModel(subjects),
        search_provider=corpus,
        page_fetcher=corpus,
        checkpointer=AsyncSqliteSaver(conn, serde=checkpoint_serializer()),
    )
    runner = ResearchService(graph, run_directory=tmp_path, checkpoint_connection=conn)
    req = ResearchRequest(question=q, profile="adaptive")
    try:
        with pytest.raises(InterruptedError):
            await runner.run(req, run_id="ad", progress_callback=pause)
        result = await runner.run(req, run_id="ad", resume=True)
        assert not result.errors
        assert sorted(corpus.queries) == ["handbook", "recovery", "retention"]
        assert result.metrics.model_calls == 6
        assert result.metrics.supervision["worker_widths"] == [2, 2, 1]
    finally:
        await conn.close()


@requires_db
async def test_real_mcp_knowledge_seed(catalog, tmp_path):
    class Local(FakeResearchModel):
        async def create_plan(self, question):
            return self._result(ResearchPlan(objective=question, subquestions=["小猫"]))

        async def decide_action(self, question, task, sources):
            assert "web_search" not in task["available"]
            return self._result(SharedAction(action="finish", note="猫", source_ids=["S1"]))

    remote = remote_for(catalog, tmp_path)
    async with remote.client:
        graph = DeepResearchGraph(
            model=Local(),
            knowledge=remote,
            snapshot_store=remote.store,
            search_provider=None,
            page_fetcher=FakePageFetcher(),
        )
        report = await ResearchService(graph, run_directory=tmp_path).run(
            ResearchRequest(
                question="小猫一般几点喂食呢？",
                profile="adaptive",
                knowledge_only=True,
                collection="test",
                retrieval="bm25",
                max_search_queries=1,
            )
        )
    assert not report.errors and report.citation_assessment.valid
    assert report.metrics.search_queries == 0 and report.metrics.knowledge_queries == 1
    assert report.metrics.mcp_calls >= 2
    assert report.index_version == catalog[1]["index_version"]


def test_request_validation_and_cli():
    for options in (dict(max_workers=0), dict(max_workers=5), dict(soft_token_budget=0)):
        with pytest.raises(ValidationError):
            ResearchRequest(question="Compare the releases", profile="adaptive", **options)
    options = ["--max-workers", "2", "--soft-token-budget", "1500"]
    assert (
        cli._parser().parse_args(["question", "--profile", "adaptive", *options]).max_workers == 2
    )
    args = eval_cli._parser().parse_args(["--profiles", "full", "adaptive", *options])
    assert args.soft_token_budget == 1500 and args.profiles == ["full", "adaptive"]


def test_signals_ignore_snippets_and_repeated_queries():
    plan = ResearchPlan(objective="demo", subquestions=["Atlas  V2", "atlas v2", "  "])
    assert topics(plan) == ["Atlas V2"]
    item = SourceRecord(id="S1", title="Atlas v2", url="https://example.org/", snippet="Atlas v2")
    assert matching(topics(plan), [item]) == {}


async def test_limited_followup_goes_to_uncovered_topic(tmp_path):
    result = await example(tmp_path, "gap", "adaptive", max_model_calls=6, max_iterations=3)
    assert not result.errors
    assert result.metrics.model_calls <= 6
    assert "48 hours" in result.answer_markdown
    assert decisions(result)[0]["workers"] == 1
    assert decisions(result)[1]["allow_follow_up"] == ["W1"]


async def test_post_search_fanout_and_priority(tmp_path):
    q = "Compare retention, exports and recovery."
    corpus = Corpus()
    graph = DeepResearchGraph(
        model=FixtureModel(["retention", "exports", "recovery"]),
        search_provider=corpus,
        page_fetcher=corpus,
    )
    result = await ResearchService(graph, run_directory=tmp_path).run(
        ResearchRequest(question=q, profile="adaptive", max_model_calls=9)
    )
    assert result.metrics.supervision["worker_widths"] == [3, 3, 1]
    assert decisions(result)[1]["scheduled"][0] == "W3"
    assert decisions(result)[2]["completed"] == 2
    assert result.gap_analysis.enough_evidence


async def test_budget_changes_after_expensive_observation(tmp_path):
    class Expensive(FixtureModel):
        async def decide_action(self, question, task, sources):
            response = await super().decide_action(question, task, sources)
            response.usage.input_tokens = 210
            return response

    corpus = Corpus()
    graph = DeepResearchGraph(
        model=Expensive(["retention", "recovery"]), search_provider=corpus, page_fetcher=corpus
    )
    result = await ResearchService(graph, run_directory=tmp_path).run(
        ResearchRequest(question=CASES["gap"][0], profile="adaptive", soft_token_budget=150)
    )
    assert result.metrics.supervision["token_target_exceeded"]
    assert result.metrics.supervision["worker_calls"] == 2
    assert decisions(result)[1]["stop_after_batch"] == "reserve_final_calls"
    assert result.gap_analysis.missing_topics == ["recovery"]
    assert result.citation_assessment.valid


async def test_unknown_token_usage_does_not_claim_target_met(tmp_path):
    class Unmetered(FixtureModel):
        async def create_plan(self, question):
            response = await super().create_plan(question)
            response.usage.input_tokens = 0
            response.usage.output_tokens = 0
            return response

    corpus = Corpus()
    graph = DeepResearchGraph(
        model=Unmetered(["retention"]), search_provider=corpus, page_fetcher=corpus
    )
    result = await ResearchService(graph, run_directory=tmp_path).run(
        ResearchRequest(question=CASES["single"][0], profile="adaptive", soft_token_budget=1000)
    )
    assert result.metrics.supervision["missing_usage_calls"] == 1
    assert result.metrics.supervision["token_target_exceeded"] is None


async def test_common_source_combines_topics(tmp_path):
    class Joint(Corpus):
        async def search(self, query, *, max_results):
            return [SourceRecord(title="both", url="https://example.org/both")]

        async def fetch_text(self, url):
            return "Atlas retention is 30 days. Atlas exports CSV."

    corpus = Joint()
    graph = DeepResearchGraph(
        model=FixtureModel(["retention", "exports"]), search_provider=corpus, page_fetcher=corpus
    )
    report = await ResearchService(graph, run_directory=tmp_path).run(
        ResearchRequest(question="Explain Atlas retention and exports.", profile="adaptive")
    )
    assert decisions(report)[0]["reason"] == "shared_source"
    assert report.metrics.supervision["worker_calls"] == 1
    assert report.gap_analysis.enough_evidence
