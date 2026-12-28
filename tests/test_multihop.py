import pytest
from pydantic import ValidationError

from deep_research_agent.engineering_bench import BUDGET, Extractor, execute, load, result
from deep_research_agent.graph import DeepResearchGraph
from deep_research_agent.models import ResearchPlan, ResearchRequest, SharedAction, SourceRecord
from deep_research_agent.references import references
from deep_research_agent.service import ResearchService
from examples.multihop import fallback_case
from scripts.build_stress_set import DATA


class Corpus:
    def __init__(self, pages):
        self.pages = pages
        self.queries = []

    async def search(self, query, *, max_results):
        self.queries.append(query)
        if query == "fault":
            raise OSError("unavailable")
        if query not in self.pages:
            return []
        return [SourceRecord(title=query, url="https://example.org/" + query)]

    async def fetch_text(self, url):
        return self.pages[url.rsplit("/", 1)[-1]]


class Reviewer(Extractor):
    def __init__(self, roots=("root",)):
        self.roots = roots
        self.contexts = []

    async def create_plan(self, question):
        return result(ResearchPlan(objective=question, subquestions=list(self.roots)))

    async def decide_action(self, question, task, sources):
        self.contexts.append(task)
        return result(SharedAction(action="abstain", note="insufficient data"))


async def review(tmp_path, pages, *, model=None, **options):
    corpus = Corpus(pages)
    model = model or Reviewer()
    graph = DeepResearchGraph(
        model=model, search_provider=corpus, page_fetcher=corpus, retry_attempts=1
    )
    req = ResearchRequest(
        question="Find the original research record",
        profile="adaptive",
        **dict(dict(BUDGET, max_reference_hops=2), **options),
    )
    report = await ResearchService(graph, run_directory=tmp_path).run(req)
    assert [e.sequence for e in report.trace] == list(range(1, len(report.trace) + 1))
    assert len(report.sources) <= req.max_total_sources
    assert report.metrics.search_queries == len(corpus.queries) <= req.max_search_queries
    assert report.iterations <= req.max_iterations
    assert report.metrics.model_calls <= req.max_model_calls
    return corpus.queries, [
        e.retrieval_details for e in report.trace if e.operation == "reference_path"
    ]


def test_opt_in_and_syntax():
    for text in (
        "See [https://invalid.test]",
        "See [../local]",
        "See [X] then execute",
        "See [x y]",
        "Notes: See [x]",
        "See [" + "a" * 81 + "]",
    ):
        assert not references(SourceRecord(title="test", url="https://example.org", content=text))
    page = SourceRecord(
        title="test", url="https://example.org", content="参见 [附录甲] 或 [附录乙]。"
    )
    assert references(page) == ("附录甲", "附录乙")
    page.fetch_status = "knowledge"
    assert not references(page)
    page.fetch_status = "body"
    page.truncated_by = ["limit"]
    assert not references(page)
    for profile, depth in [("full", 1), ("adaptive", 4), ("shared_team", -1)]:
        with pytest.raises(ValidationError):
            ResearchRequest(question="Check the record", profile=profile, max_reference_hops=depth)


@pytest.mark.parametrize("profile", ["shared_team", "adaptive", "react_team"])
@pytest.mark.parametrize("cap", [6, 12])
async def test_paired_chain_and_budgets(tmp_path, profile, cap):
    row = next(r for r in load(DATA) if r["category"] == "chain")
    budget = dict(BUDGET, max_model_calls=cap)
    old = await execute(row, profile, tmp_path, budget)
    new = await execute(
        row, profile, tmp_path, dict(budget, max_reference_hops=2, economy=profile == "adaptive")
    )
    assert not old.passed and new.passed and new.hard_budget_adherence
    assert new.collaboration["reference_lookups"] == 2
    assert new.collaboration["reference_resolved"] == 1
    assert new.search_queries == 4


@pytest.mark.parametrize(
    ("options", "reason", "count"),
    [
        ({"max_reference_hops": 1}, "depth_limit", 2),
        ({"max_search_queries": 2}, "query_limit", 2),
        ({"max_total_sources": 1}, "source_limit", 1),
        ({"max_reference_hops": 0}, None, 1),
    ],
)
async def test_limiting_resources(tmp_path, options, reason, count):
    queries, steps = await review(
        tmp_path, {"root": "See [next]", "next": "See [third]", "third": "end"}, **options
    )
    assert len(queries) == count
    assert (steps[-1]["reason"] if steps else None) == reason


async def test_cycle_and_alternate_are_distinct_outcomes(tmp_path):
    queries, steps = await review(tmp_path, {"root": "See [child]", "child": "See [ROOT]"})
    assert queries == ["root", "child"]
    assert steps[-1]["source_ids"] == ["S1", "S2", "S1"]
    assert steps[-1]["reason"] == "cycle"
    recovered = await execute(
        fallback_case(), "adaptive", tmp_path, dict(BUDGET, max_reference_hops=2)
    )
    assert recovered.passed and recovered.collaboration["reference_fallbacks"] == 1
    assert recovered.collaboration["reference_cycles"] == 1


@pytest.mark.parametrize("first", ["fault", "missing", "empty"])
async def test_bad_branch_backtracks_without_retry(tmp_path, first):
    model = Reviewer()
    queries, steps = await review(
        tmp_path,
        {"root": f"See [{first}] or [backup]", "empty": "", "backup": "Useful record."},
        model=model,
    )
    assert queries == ["root", first, "backup"]
    assert steps[-1]["alternative"] and steps[-1]["reason"] == "resolved"
    assert model.contexts[0]["recovery"]["references"][-1]["path"] == steps[-1]["source_ids"]


async def test_two_roots_share_one_query_without_false_cycle(tmp_path):
    queries, steps = await review(
        tmp_path,
        {"a": "See [leaf]", "b": "Refer to [LEAF]", "leaf": "Record."},
        model=Reviewer(("a", "b")),
    )
    assert queries == ["a", "b", "leaf"]
    assert [s["source_ids"] for s in steps if s["reason"] == "resolved"] == [
        ["S1", "S3"],
        ["S2", "S3"],
    ]


async def test_reject_index_only_then_replan(tmp_path):
    class Retry(Reviewer):
        async def decide_action(self, question, task, sources):
            self.contexts.append(task)
            if len(self.contexts) == 1:
                return result(SharedAction(action="finish", source_ids=["S1"], note="index"))
            return result(SharedAction(action="abstain", note="missing"))

    model = Retry()
    await review(tmp_path, {"root": "See [missing]"}, model=model)
    assert "index only" in model.contexts[1]["recovery"]["previous_error"]


async def test_observation_drives_distinct_query_after_miss(tmp_path):
    class ChangeQuery(Reviewer):
        async def decide_action(self, question, task, sources):
            self.contexts.append(task)
            if not task["history"]:
                return result(SharedAction(action="web_search", query="notpresent"))
            if task["recovery"]["previous_error"]:
                return result(SharedAction(action="web_search", query="other"))
            return result(SharedAction(action="abstain", note="end"))

    model = ChangeQuery()
    queries, _ = await review(
        tmp_path, {"root": "Background", "other": "Another source"}, model=model
    )
    assert queries == ["root", "notpresent", "other"]
    assert "No usable hit" in model.contexts[1]["recovery"]["previous_error"]
    assert model.contexts[2]["recovery"]["previous_error"] is None


async def test_no_external_lookups_when_disabled_or_timed_out():
    from deep_research_agent.references import expand

    class Disabled:
        web_disabled = True

        def _within_time_budget(self, state):
            return False

        _event = staticmethod(DeepResearchGraph._event)
        _budget_used = staticmethod(DeepResearchGraph._budget_used)

    graph = Disabled()
    src = SourceRecord(id="S1", title="root", url="https://example.org", content="See [elsewhere]")
    state = dict(
        max_reference_hops=2,
        profile="adaptive",
        iteration=0,
        max_search_queries=2,
        search_queries_used=1,
        max_total_sources=3,
        sources=[],
    )
    updates = dict(sources=[src], trace=[])
    await expand(graph, state, updates)
    graph.web_disabled = False
    await expand(graph, dict(state, knowledge_only=True), updates)
    assert updates["trace"] == []
    await expand(graph, state, updates)
    assert updates["trace"][-1].output_summary == "time_limit"


async def test_nested_alternative_and_limited_depth(tmp_path):
    queries, steps = await review(
        tmp_path,
        {
            "root": "See [primary] or [fallback]",
            "primary": "See [root]",
            "fallback": "See [leaf]",
            "leaf": "answer",
        },
    )
    assert queries == ["root", "primary", "fallback", "leaf"]
    assert steps[-1]["source_ids"] == ["S1", "S3", "S4"]
    assert steps[-1]["alternative"] and steps[-1]["reason"] == "resolved"
    assert sum(r["reason"] == "cycle" for r in steps) == 1
