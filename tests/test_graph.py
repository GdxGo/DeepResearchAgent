from deep_research_agent.graph import DeepResearchGraph
from deep_research_agent.models import ResearchRequest
from deep_research_agent.service import ResearchService
from tests.fakes import FakePageFetcher, FakeResearchModel, FakeSearchProvider


async def test_research_run_collects_sources_and_persists_report(tmp_path):
    graph = DeepResearchGraph(
        model=FakeResearchModel(),
        search_provider=FakeSearchProvider(),
        page_fetcher=FakePageFetcher(),
    )
    service = ResearchService(graph, run_directory=tmp_path)

    report = await service.run(
        ResearchRequest(question="Compare two agent orchestration approaches")
    )

    assert report.citation_assessment.valid is True
    assert report.iterations == 1
    assert len(report.sources) == 2
    assert report.sources[0].id == "S1"
    assert (tmp_path / f"{report.run_id}.json").exists()


async def test_gap_analysis_triggers_a_bounded_second_round(tmp_path):
    graph = DeepResearchGraph(
        model=FakeResearchModel(require_second_round=True),
        search_provider=FakeSearchProvider(),
        page_fetcher=FakePageFetcher(),
    )
    service = ResearchService(graph, run_directory=tmp_path)

    report = await service.run(
        ResearchRequest(
            question="Research reliability patterns for autonomous agents",
            max_iterations=2,
        )
    )

    assert report.iterations == 2
    assert len(report.sources) == 3
