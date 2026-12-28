import hashlib
import zipfile

import numpy as np
import pytest

from deep_research_agent import beir


def archive(path, *, rows="q\ta\t2\nq\tb\t1\n", extra=""):
    with zipfile.ZipFile(path, "w") as f:
        f.writestr(
            "demo/queries.jsonl", '{"_id":"q","text":"blue"}\n{"_id":"unused","text":"other"}'
        )
        f.writestr(
            "demo/corpus.jsonl",
            '{"_id":"b","title":"blue","text":"hill"}\n'
            '{"_id":"a","title":"","text":"red"}\n' + extra,
        )
        f.writestr("demo/qrels/test.tsv", "query-id\tcorpus-id\tscore\n" + rows)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_only_test_queries_and_canonical_doc_order(tmp_path):
    path = tmp_path / "demo.zip"
    data = beir.read_archive(path, archive(path))
    assert data.queries == {"q": "blue"}
    assert list(data.documents.items()) == [("a", "red"), ("b", "blue\nhill")]
    assert data.labels == {"q": {"a": 2, "b": 1}}
    with pytest.raises(ValueError, match="checksum"):
        beir.read_archive(path, "0" * 64)


@pytest.mark.parametrize("rows", ["q\tx\t1\n", "x\ta\t2\n", "q\ta\t0\n", "q\ta\t2\nq\ta\t1\n", ""])
def test_bad_labels_cannot_shrink_test_population(tmp_path, rows):
    path = tmp_path / "demo.zip"
    with pytest.raises(ValueError):
        beir.read_archive(path, archive(path, rows=rows))


def test_no_silent_overwrite(tmp_path):
    path = tmp_path / "demo.zip"
    with pytest.raises(ValueError, match="duplicate"):
        beir.read_archive(path, archive(path, extra='{"_id":"b","text":"again"}'))


def test_vector_order_prefixes_and_cache_key(tmp_path):
    class Model:
        def encode(self, texts, **kw):
            assert texts == ["passage: red", "passage: blue\nhill", "query: blue"]
            return np.eye(3, 384)

    path = tmp_path / "demo.zip"
    data = beir.read_archive(path, archive(path))
    vec = beir.embeddings(data, tmp_path, Model())
    assert vec.shape == (3, 384)
    np.testing.assert_array_equal(vec[:, :3], np.eye(3))
    np.testing.assert_array_equal(beir.embeddings(data, tmp_path, None), vec)
    data.queries["q"] = "different"
    with pytest.raises(AssertionError):
        beir.embeddings(data, tmp_path, Model())


def test_full_ranking_and_fusion_ignore_labels(tmp_path):
    path = tmp_path / "demo.zip"
    data = beir.read_archive(path, archive(path))
    vectors = np.eye(3, 384)
    vectors[2] = vectors[0]
    result = beir.rank_all(data.documents, data.queries, vectors)
    assert result == {"q": {"bm25": ["b"], "e5": ["a", "b"], "rrf": ["b", "a"]}}
    vectors[2] = np.eye(3, 384)[2]
    assert beir.rank_all(data.documents, data.queries, vectors)["q"]["e5"] == ["a", "b"]


def test_linear_ndcg_partial_recall_and_first_relevant():
    assert beir.metrics([0, 2, 1], [2, 1]) == pytest.approx(
        [(2 / np.log2(3) + 0.5) / (2 + 1 / np.log2(3) + 0.5), 2 / 3, 0.5, 1]
    )
    assert beir.metrics([], [3, 0]) == [0, 0, 0, 0]
    assert beir.metrics([1] * 10, [12, 0]) == [1, 10 / 12, 1, 1]


def test_report_is_paired_and_recomputable(tmp_path):
    path = tmp_path / "demo.zip"
    data = beir.read_archive(path, archive(path))
    ranks = {"q": {"bm25": [], "e5": ["a"], "rrf": ["a", "b"]}}
    rows = beir.grade(data, ranks)
    assert rows == [{"id": "q", "counts": [1, 1], "bm25": [], "e5": [2], "rrf": [2, 1]}]
    summary = beir.summarize(rows)
    assert summary["metrics"]["rrf"] == [1, 1, 1, 1]
    assert summary["contrasts"]["rrf-bm25"] == {"delta": 1, "ci": [1, 1], "wtl": [1, 0, 0]}
    assert summary["contrasts"]["rrf-e5"]["wtl"] == [1, 0, 0]
    with pytest.raises(ValueError):
        beir.summarize(rows * 2)
    with pytest.raises(ValueError):
        beir.grade(data, {})
    for bad in (["a", "a"], ["x"]):
        ranks["q"]["bm25"] = bad
        with pytest.raises(ValueError):
            beir.grade(data, ranks)


@pytest.mark.parametrize(
    ("grades", "counts"), [([2, 2], [0, 1]), ([3], [2, 0]), ([0], [0, 0]), ([0] * 11, [1, 0])]
)
def test_impossible_rank_traces_fail(grades, counts):
    with pytest.raises(ValueError):
        beir.metrics(grades, counts)


def test_replay_checks_split_size_pairs_and_scores(tmp_path):
    from examples import beir_bench as bench

    path = tmp_path / "demo.zip"
    data = beir.read_archive(path, archive(path))
    ranks = {"q": {"bm25": [], "e5": ["a"], "rrf": ["a", "b"]}}
    spec = {
        **bench.protocol(),
        "datasets": {"demo": {"documents": 2, "queries": 1, "positive_pairs": 2}},
    }
    traces = {"demo": beir.grade(data, ranks)}
    report = bench.report(spec, traces)
    assert report["datasets"]["demo"]["summary"]["metrics"]["rrf"] == [1, 1, 1, 1]
    bench.verify(spec, report)
    traces["demo"][0]["rrf"] = []
    with pytest.raises(ValueError):
        bench.verify(spec, report)
    for field in ("queries", "positive_pairs"):
        spec["datasets"]["demo"][field] += 1
        with pytest.raises(ValueError):
            bench.report(spec, traces)
        spec["datasets"]["demo"][field] -= 1


def test_fetch_verifies_before_caching_and_reuses_files(tmp_path):
    from examples import beir_bench as bench

    path = tmp_path / "demo.zip"
    key = archive(path)
    target = tmp_path / "cache"
    target.mkdir()
    with pytest.raises(ValueError):
        bench.fetch(target, "demo", "0" * 64, lambda url: path.read_bytes())
    assert not (target / path.name).exists()
    bench.fetch(target, "demo", key, lambda url: path.read_bytes())
    bench.fetch(target, "demo", key, lambda url: pytest.fail("unexpected repeat download"))
    assert path.read_bytes() == (target / path.name).read_bytes()


def test_cross_check_uses_actual_rank_positions():
    from scripts.audit_beir import trec_scores

    rankings = {"q": {"rrf": ["z", "a"]}, "none": {"rrf": []}}
    assert trec_scores(rankings, "rrf") == {"q": {"z": 10, "a": 9}, "none": {}}


def test_published_traces_keep_missing_rank_slots_distinct():
    from examples.beir_bench import dashboard

    markup = dashboard({"datasets": {"demo": {"rows": [{"id": "</script>", "bm25": []}]}}})
    assert '"</script>"' not in markup
    assert '"bm25":[]' in markup


def test_run_persists_per_query_scores_for_independent_audit(tmp_path):
    import json

    from examples import beir_bench as bench

    class Model:
        max_seq_length = 512

        def encode(self, texts, **kwargs):
            return np.eye(len(texts), 384)

    spec = bench.protocol()
    spec["datasets"] = {
        "demo": {
            "documents": 2,
            "queries": 1,
            "positive_pairs": 2,
            "sha256": archive(tmp_path / "demo.zip"),
        }
    }
    result = bench.run(spec, tmp_path, Model())
    scores = json.loads((tmp_path / "demo-scores.json").read_text())
    assert scores["q"]["e5"] == [1, 1, 1, 1]
    assert scores["q"]["bm25"] == pytest.approx([1 / (2 + 1 / np.log2(3)), 0.5, 1, 1])
    bench.verify(spec, result)
