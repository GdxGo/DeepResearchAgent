"""No model download or database needed for these checks."""

import numpy as np
import pytest

from deep_research_agent.chunking import Document
from deep_research_agent.knowledge.embeddings import DIM, checked, passage_input, query_vector
from deep_research_agent.knowledge.indexing import _pieces
from deep_research_agent.snapshots import normalize


@pytest.mark.parametrize(
    "values", [[[1.0] * 383], [[np.nan] * DIM], [[0.0] * DIM], [[np.inf] * DIM], [[1.0] * DIM] * 2]
)
def test_invalid_encoder_output(values):
    with pytest.raises(ValueError):
        checked(values, 1)


def test_prefixes_and_normalization():
    class Stub:
        def encode(self, inputs):
            assert inputs == ["query: 如何重试"]
            return np.ones((1, DIM))

    vec = query_vector(Stub(), "如何重试")
    assert vec.shape == (384,)
    assert np.isclose(np.linalg.norm(vec), 1)
    assert passage_input("正文", ["章节"], "标题行") == "passage: 章节\n标题行\n正文"


def test_splitting_preserves_tail_and_offsets():
    class Stub:
        def length(self, text):
            return len(text)

    text = "超长段落" * 400 + "文末限定条件"
    page = normalize(text)
    span = Document("S1", "test", page, page.version).span(0, len(text), "test")
    pieces = list(_pieces(span, "表头", Stub()))
    assert len(pieces) > 1
    assert "".join(piece[1] for piece in pieces) == text
    for start, part, headings, header in pieces:
        assert page.text[start : start + len(part)] == part
        assert len(passage_input(part, headings, header)) <= 512


def test_real_e5_cpu_opt_in():
    import os

    from deep_research_agent.config import Settings
    from deep_research_agent.knowledge.embeddings import E5

    if os.getenv("DRA_TEST_E5") != "1":
        pytest.skip("requires local E5 weights")
    model = E5(Settings().kb_model_dir)
    vectors = checked(
        model.encode(
            [
                "query: 如何避免重复扣费？",
                "passage: Use an idempotency key to prevent duplicate payments.",
                "passage: A cat sleeps on a sofa.",
            ]
        ),
        3,
    )
    assert vectors.shape == (3, 384)
    assert vectors[0] @ vectors[1] > vectors[0] @ vectors[2]
    with pytest.raises(ValueError, match="512"):
        model.encode(["query: " + "安全" * 800])
