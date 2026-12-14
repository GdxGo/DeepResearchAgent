"""End-to-end evidence retrieval checks without any external services."""

import json
import shutil
from collections import Counter

import pytest

from deep_research_agent.chunking import Document, chunk_document
from deep_research_agent.context import EvidenceRequest, build_context
from deep_research_agent.models import SourceRecord
from deep_research_agent.replay import DEFAULT_DATA, load_cases
from deep_research_agent.replay_eval import GROUPS, run_case, summarize
from deep_research_agent.retrieval import terms
from deep_research_agent.snapshots import SnapshotStore, normalize


async def test_abc_matrix_and_identical_replay(tmp_path):
    cases = load_cases()
    assert Counter(c["category"] for c in cases) == dict.fromkeys(
        ("short", "compare", "missing", "section", "tail", "version"), 2
    )
    rows = [await run_case(c, g, tmp_path) for c in cases for g in GROUPS]
    by_key = {(r["id"], r["group"]): r for r in rows}
    summary = summarize(rows)
    assert summary["A"]["visible"] == summary["B"]["visible"] == 0.45
    assert summary["C"]["visible"] == summary["C"]["cited_gold"] == 1
    for case_id, position, cause in [("tail-01", 6000, "输入截断"), ("tail-02", 18000, "抓取截断")]:
        old = by_key[case_id, "A"]
        assert old["gold"][0]["start"] == position
        assert old["omissions"] == [cause]
        assert by_key[case_id, "B"]["omissions"] == ["输入截断"]
        first = by_key[case_id, "C"]
        repeated = await run_case(next(c for c in cases if c["id"] == case_id), "C", tmp_path)
        for key in ("top5", "writing_input", "citations", "answer"):
            assert first[key] == repeated[key]
        assert first["gold"][0]["quote"] in first["writing_input"]
    assert by_key["missing-01", "C"]["fetch"] == {"blocked": 1, "timeout": 1}
    assert by_key["missing-02", "C"]["fetch"] == {"unsupported": 1, "empty": 1}
    assert by_key["missing-02", "C"]["availability"] == {"snippet": 1, "empty": 1}
    assert all(r["calls"] == 4 for r in rows)


def test_tampered_labels_are_rejected(tmp_path):
    root = tmp_path / "fixtures"
    shutil.copytree(DEFAULT_DATA, root)
    manifest = root / "cases.json"
    cases = json.loads(manifest.read_text("utf8"))
    cases[0]["gold_evidence"][0]["start"] += 1
    manifest.write_text(json.dumps(cases), encoding="utf8")
    with pytest.raises(ValueError, match="Gold span"):
        load_cases(root)


def test_structured_windows_repeated_headers_and_long_code():
    rows = "".join(f"<tr><td>编号 {i}</td><td>每行数值{i}</td></tr>" for i in range(90))
    raw = (
        "<h1>总览</h1><h2>配置</h2><table><tr><th>名称</th><th>值</th></tr>"
        + rows
        + "</table><h2>代码</h2><pre>def foo():\n"
        + "    return 1\n" * 200
        + "x" * 2000
        + "</pre>"
    )
    page = normalize(raw)
    chunks = chunk_document(Document("S1", "example", page, page.version), size=64, overlap=8)
    assert any(c.header and c.header.text == "名称 | 值" for c in chunks)
    assert any(c.span.heading_path == ["总览", "代码"] for c in chunks)
    for i, c in enumerate(chunks):
        span = c.span
        assert span.text == page.text[span.start : span.end]
        assert span.token_count + (c.header.token_count + 1 if c.header else 0) <= 64
        if i and span.heading_path != chunks[i - 1].span.heading_path:
            assert span.start >= chunks[i - 1].span.end
    assert {"tpmi", "mcs 27", "--no-commit", "e470", "重试"} <= set(
        terms("TPMI MCS 27 --no-commit E470 重试")
    )


@pytest.mark.parametrize("corrupt", [False, True])
def test_missing_snapshot_never_substitutes_a_different_version(tmp_path, corrupt):
    store = SnapshotStore(tmp_path)
    key = store.save(normalize("original content"))
    store.save(normalize("other version"))
    file = tmp_path / f"{key}.json"
    if corrupt:
        file.write_text(normalize("another version").model_dump_json(), encoding="utf8")
    else:
        file.unlink()
    source = SourceRecord(
        id="S1", title="test", url="https://example.com", snapshot_id=key, content="original"
    )
    request = EvidenceRequest("bm25", ["original"], store)
    actual = build_context([source], "original", request, limit=300, per_source=100)
    assert "original" in actual and "version" not in actual
    assert "snapshot unavailable" in request.audit.warnings[0]
    assert request.audit.spans[0].snapshot_id == key


def test_task_cache_only_applies_to_same_query_and_version(tmp_path):
    from deep_research_agent.context import retrieval_scope

    store = SnapshotStore(tmp_path)
    source = SourceRecord(
        id="S1",
        title="test",
        url="https://example.com",
        snapshot_id=store.save(normalize("TPMI length 4")),
    )

    def pack(query):
        request = EvidenceRequest("bm25", [query], store)
        build_context([source], "question", request, limit=400, per_source=350)
        return request.audit

    with retrieval_scope():
        assert not pack("TPMI").cache_hit
        assert pack("TPMI").cache_hit
        assert not pack("length").cache_hit
        source.snapshot_id = store.save(normalize("TPMI length 7"))
        assert not pack("length").cache_hit
        assert pack("length").spans[0].text == "TPMI length 7"
        with retrieval_scope():
            assert not pack("length").cache_hit
        assert pack("length").cache_hit
        (tmp_path / f"{source.snapshot_id}.json").unlink()
        lost = pack("length")
        assert not lost.cache_hit and not lost.spans
        assert "snapshot unavailable" in lost.warnings[0]


async def test_supplemental_evidence_triggers_verification_even_if_mock_judge_passes(tmp_path):
    from types import SimpleNamespace

    from deep_research_agent.graph import DeepResearchGraph
    from deep_research_agent.models import ResearchRequest
    from deep_research_agent.replay import ReplayModel, ReplayProvider
    from deep_research_agent.service import ResearchService

    case = next(c for c in load_cases() if c["id"] == "tail-02")
    provider = ReplayProvider(case)

    class FabricatedAnswer(ReplayModel):
        async def ainvoke(self, messages):
            self._capture(messages)
            return SimpleNamespace(content="MCS 27 仅在信噪比达到 24 dB 时可用。 [S1]")

    graph = DeepResearchGraph(
        model=FabricatedAnswer(case["queries"]),
        search_provider=provider,
        page_fetcher=provider,
        snapshot_store=SnapshotStore(tmp_path / "pages"),
    )
    report = await ResearchService(graph, run_directory=tmp_path).run(
        ResearchRequest(question=case["question"], max_iterations=1)
    )
    assert not report.citation_assessment.valid
    assert report.claim_evidence[0].evidence[0].origin == "supplemental"
    assert report.claim_evidence[0].status == "flagged"


def test_extractor_keeps_real_id_when_first_page_was_not_selected():
    from deep_research_agent.replay import extract

    assert extract(["TPMI"], "[S7] name\nContent: TPMI is supported.") == "TPMI is supported. [S7]"
