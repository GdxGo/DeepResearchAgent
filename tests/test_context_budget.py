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
