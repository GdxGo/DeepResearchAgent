"""Negation regressions must not require any network, GPU or LLM."""

import pytest

from deep_research_agent.context import EvidenceRequest, build_context
from deep_research_agent.evidence import build_claim_evidence
from deep_research_agent.graph import DeepResearchGraph
from deep_research_agent.knowledge.reranker import PairModel
from deep_research_agent.models import CitationAssessment, ResearchRequest, SourceRecord
from deep_research_agent.service import ResearchService
from tests.fakes import FakeResearchModel, FakeSearchProvider


def source(text, sid="S1"):
    return SourceRecord(
        id=sid, title="退款政策", url=f"https://example.org/{sid}", snippet=text, content=text
    )


@pytest.mark.parametrize(
    "statement,evidence,expected",
    [
        ("可以退款", "不可以退款", "flagged"),
        ("不能退款", "允许退款", "flagged"),
        ("已拆封商品可以退款", "已拆封商品不可以退款", "flagged"),
        ("已拆封商品可以退款", "未拆封商品可以退款", "weak_match"),
        ("七天内可以退款", "超过七天不可以退款", "weak_match"),
        ("可以退款", "并非不能退款", "linked"),
        ("可以退款", "退款流程详见帮助中心", "weak_match"),
        ("已拆封商品可以退款", "已拆封商品拒绝退款", "weak_match"),
    ],
)
def test_polarity_before_overlap(statement, evidence, expected):
    records, _ = build_claim_evidence(
        statement + " [S1]。", [source(evidence)], CitationAssessment(valid=True)
    )
    assert len(records) == 1
    assert records[0].status == expected


class PolicyModel(FakeResearchModel):
    supports_retrieval = True

    async def analyze_gaps(self, question, plan, sources, iteration, *, evidence):
        return await super().analyze_gaps(question, plan, sources, iteration)

    async def write_report(
        self, question, plan, sources, gap_analysis, *, evidence, repair_issues=()
    ):
        build_context(sources, question, evidence, limit=1800, per_source=300)
        if repair_issues:
            return self._result("已拆封商品不可以退款 [S1]。")
        return self._result("已拆封商品可以退款 [S1]。")

    async def verify_citations(self, question, report, sources, *, evidence):
        return self._result(CitationAssessment(valid=True))


class Fetcher:
    async def fetch_text(self, url):
        return "已拆封商品不可以退款。"


@pytest.mark.parametrize("budget,expected", [(2, False), (3, True)])
async def test_graph_rejects_false_pass_and_repairs_only_with_budget(tmp_path, budget, expected):
    graph = DeepResearchGraph(
        model=PolicyModel(), search_provider=FakeSearchProvider(), page_fetcher=Fetcher()
    )
    report = await ResearchService(graph, run_directory=tmp_path).run(
        ResearchRequest(
            question="已拆封商品是否可以退款？",
            max_iterations=2,
            max_search_queries=budget,
            max_model_calls=6,
        )
    )
    assert report.citation_assessment.valid is expected
    assert report.metrics.model_calls == (6 if expected else 4)
    assert report.claim_evidence[0].status == ("linked" if expected else "flagged")
    assert any(e.operation == "citation_repair" for e in report.trace)
    if expected:
        assert any(
            "适用条件" in e.input_summary for e in report.trace if e.operation == "web_search"
        )


class Reverse:
    def predict(self, pairs, *, nli):
        assert not nli
        return list(range(len(pairs)))


def test_keep_counterevidence_and_detect_omitted_conflict():
    sources = [
        source(t, f"S{i}")
        for i, t in enumerate(
            ["已拆封商品可以退款。", "未拆封商品可以退款。", "已拆封商品不可以退款。"], 1
        )
    ]
    request = EvidenceRequest("bm25", reranker=Reverse())
    build_context(sources, "已拆封商品是否可以退款？", request, limit=1200, per_source=100)
    assert request.audit.reranked == 3
    assert {t.source_id for t in request.audit.top5[:2]} == {"S1", "S3"}
    assert request.audit.policy_conflicts == ["已拆封商品退款"]
    records, _ = build_claim_evidence(
        "已拆封商品可以退款 [S1]。", sources, CitationAssessment(valid=True), writing=request.audit
    )
    assert records[0].status == "flagged"
    assert "S3" in records[0].verifier_issues[0].reason


def test_missing_reranker_preserves_evidence(tmp_path):
    request = EvidenceRequest("bm25", reranker=PairModel(tmp_path / "absent"))
    rendered = build_context(
        [source("不可以退款")], "可以退款吗？", request, limit=500, per_source=50
    )
    assert "不可以退款" in rendered and not request.audit.reranked
    assert any("reranker unavailable" in msg for msg in request.audit.warnings)


def test_opposite_clause_beats_literal_match():
    records, _ = build_claim_evidence(
        "可以退款 [S1]。", [source("可以退款。不可以退款。")], CitationAssessment(valid=True)
    )
    assert records[0].evidence[0].relation == "contradiction"
    assert records[0].status == "flagged"


class FreeformModel(PolicyModel):
    async def write_report(
        self, question, plan, sources, gap_analysis, *, evidence, repair_issues=()
    ):
        build_context(sources, question, evidence, limit=1800, per_source=300)
        return self._result("拆封后商家仍会原路退回全部款项 [S1]。")


class LocalVerifier:
    def predict(self, pairs, *, nli):
        assert nli and pairs == [("已拆封商品不可以退款。", "拆封后商家仍会原路退回全部款项 。")]
        return [0.97]


async def test_optional_nli_blocks_freeform_contradiction(tmp_path):
    graph = DeepResearchGraph(
        model=FreeformModel(),
        search_provider=FakeSearchProvider(),
        page_fetcher=Fetcher(),
        nli=LocalVerifier(),
    )
    report = await ResearchService(graph, run_directory=tmp_path).run(
        ResearchRequest(question="拆封商品退回什么款项？", max_iterations=1, max_search_queries=2)
    )
    assert not report.citation_assessment.valid
    assert report.claim_evidence[0].status == "flagged"
    assert "Local NLI" in report.citation_assessment.issues[0].reason


def test_synthetic_regression():
    from scripts.benchmark_semantic import benchmark

    result = benchmark()
    assert result["cases"] == 200
    assert result["policy"]["contradictions_accepted"] == 0
    assert result["correct_by_group"] == result["groups"]


def test_local_pair_models_load_offline(tmp_path):
    # Random tiny classifiers only test wiring, label order and score conversion.
    torch = pytest.importorskip("torch")
    hf = pytest.importorskip("transformers")
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\n退\n款\n不\n", encoding="utf-8")
    tokenizer = hf.BertTokenizer(vocab_file=str(vocab))
    tokenizer.save_pretrained(tmp_path)
    for nli, labels in [(True, ["neutral", "contradiction", "entailment"]), (False, ["score"])]:
        config = hf.BertConfig(
            vocab_size=8,
            hidden_size=8,
            num_attention_heads=2,
            num_hidden_layers=1,
            intermediate_size=12,
            id2label=dict(enumerate(labels)),
        )
        model = hf.BertForSequenceClassification(config)
        with torch.no_grad():
            model.classifier.weight.zero_()
            model.classifier.bias.fill_(0)
            model.classifier.bias[int(nli)] = 5
        model.save_pretrained(tmp_path, safe_serialization=True)
        local = PairModel(tmp_path)
        value = local.predict([("不退款", "退款")], nli=nli)[0]
        assert value == pytest.approx(0.986703 if nli else 5.0, abs=1e-5)
        with pytest.raises(ValueError):
            local.predict([("不退款", "退款")], nli=not nli)


@pytest.mark.parametrize("strategy", ["prefix", "bm25"])
def test_budget_never_exposes_an_incomplete_permission(strategy):
    request = EvidenceRequest(strategy)
    rendered = build_context(
        [source("可以退款，但拆封后除外。")], "可以退款吗？", request, limit=250, per_source=4
    )
    assert "可以退款" not in rendered
    assert not request.audit.spans


def test_pinned_hit_cannot_drop_leading_negation():
    from deep_research_agent.context import resolve

    item = source("说明。不可以退款。")
    doc = resolve(item, None, [])
    cut = doc.span(4, len(doc.page.text), "test")
    assert cut.text == "可以退款。"
    request = EvidenceRequest("hybrid", knowledge_spans=[cut])
    build_context([item], "可以退款吗？", request, limit=250, per_source=100)
    assert all(t.text != "可以退款。" for t in request.audit.spans)


@pytest.mark.parametrize(
    "evidence,expected",
    [
        ("7天以内可以退款", "entailment"),
        ("7天内不一定可以退款", "neutral"),
        ("7天内可以申请退款", "neutral"),
        ("7天内能退货", "neutral"),
        ("7天内不允许退款，超过7天允许退款", "contradiction"),
        ("7天内并非不能退款", "entailment"),
        ("7天内不得退款", "contradiction"),
        ("7天内不能全额退款", "neutral"),
    ],
)
def test_conditions(evidence, expected):
    from deep_research_agent.semantic import check_clause, policy

    assert check_clause(policy("7天内可以退款"), evidence) == expected
