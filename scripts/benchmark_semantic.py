"""Offline Chinese minimal-pair regression set. Synthetic labels, no paid requests."""

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from deep_research_agent.context import EvidenceRequest, build_context
from deep_research_agent.evidence import _LINK_THRESHOLD, build_claim_evidence
from deep_research_agent.models import CitationAssessment, SourceRecord

YES, NO, UNKNOWN = "entailment", "contradiction", "neutral"


@dataclass(frozen=True)
class Case:
    group: str
    claim: str
    passages: tuple[str, ...]
    expected: str


def examples():
    # Labels are fixed by template, independent of the classifier output.
    for product, action in [
        ("实体书", "退款"),
        ("服装", "退货"),
        ("耳机", "换货"),
        ("演出票", "退票"),
        ("课程", "退费"),
        ("会员卡", "转让"),
        ("机票", "改签"),
        ("月刊", "退订"),
        ("手机", "申请退款"),
        ("酒店订单", "取消订单"),
    ]:
        for group, claim, passages, label in [
            ("negation", "可以", ["不可以"], NO),
            ("negation", "禁止", ["允许"], NO),
            ("negation", "不支持", ["不得"], YES),
            ("negation", "可以", ["支持"], YES),
            ("double", "允许", ["并非不能"], YES),
            ("double", "不得", ["不是不可以"], NO),
            ("double", "可以", ["不一定可以"], UNKNOWN),
            ("scope", "已使用可以", ["未使用可以"], UNKNOWN),
            ("scope", "未使用不得", ["已使用允许"], UNKNOWN),
            ("scope", "如有质量问题可以", ["如有质量问题不能"], NO),
            ("scope", "未使用可以", ["未使用即可"], YES),
            ("limit", "7天内可以", ["七天以内允许"], YES),
            ("limit", "7天内可以", ["超过7天不可"], UNKNOWN),
            ("limit", "金额不超过100元可以", ["金额低于100元可以"], UNKNOWN),
            ("date", "2025年起可以", ["2026年起不可以"], UNKNOWN),
            ("date", "2026年起可以", ["2026年起禁止"], NO),
            ("date", "2026年1月起可", ["2026年01月起允许"], YES),
            ("conflict", "可以", ["可以", "不能"], NO),
            ("conflict", "不得", ["允许", "禁止"], NO),
            ("conflict", "7天内可以", ["7天内可以", "7天内不可以"], NO),
        ]:
            yield Case(
                group,
                product + claim + action,
                tuple(product + p + action + "。" for p in passages),
                label,
            )


def classify(case):
    sources = [
        SourceRecord(id=f"S{i}", url=f"https://example.org/{i}", title="政策", content=text)
        for i, text in enumerate(case.passages, 1)
    ]
    request = EvidenceRequest("bm25")
    build_context(sources, case.claim + "吗？", request, limit=1000, per_source=200)
    # The writer cites only S1. The second source, when present, is a counterexample.
    records, _ = build_claim_evidence(
        case.claim + " [S1]。", sources, CitationAssessment(valid=True), writing=request.audit
    )
    record = records[0]
    baseline = YES if record.evidence[0].lexical_overlap >= _LINK_THRESHOLD else UNKNOWN
    prediction = {"linked": YES, "flagged": NO, "weak_match": UNKNOWN}[record.status]
    return baseline, prediction


def scores(rows):
    def prf(label):
        tp = sum(a == b == label for a, b in rows)
        precision = tp / max(1, sum(b == label for _, b in rows))
        recall = tp / max(1, sum(a == label for a, _ in rows))
        return precision, recall, 2 * precision * recall / (precision + recall or 1)

    p, r, f = prf(NO)
    return {
        "accuracy": mean(a == b for a, b in rows),
        "macro_f1": mean(prf(label)[2] for label in (YES, NO, UNKNOWN)),
        "contradiction_precision": p,
        "contradiction_recall": r,
        "contradiction_f1": f,
        "contradictions_accepted": sum(a == NO and b == YES for a, b in rows),
        "missed_support": sum(a == YES and b != YES for a, b in rows),
    }


def benchmark():
    cases = list(examples())
    predictions = [classify(c) for c in cases]
    return {
        "cases": len(cases),
        "labels": Counter(c.expected for c in cases),
        "lexical_proxy": scores(
            [(c.expected, b) for c, (b, _) in zip(cases, predictions, strict=True)]
        ),
        "policy": scores([(c.expected, p) for c, (_, p) in zip(cases, predictions, strict=True)]),
        "correct_by_group": Counter(
            c.group for c, (_, p) in zip(cases, predictions, strict=True) if c.expected == p
        ),
        "groups": Counter(c.group for c in cases),
    }


def e5_probe(directory):
    from deep_research_agent.knowledge.embeddings import E5

    claim = "已拆封商品可以退款"
    passages = [claim, "已拆封商品不可以退款", "未拆封商品可以退款"]
    vectors = E5(directory).encode(["query: " + claim, *["passage: " + p for p in passages]])
    return dict(zip(passages, (vectors[1:] @ vectors[0]).tolist(), strict=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e5-dir", type=Path, help="Optional local E5 cache root")
    args = parser.parse_args()
    result = benchmark()
    if args.e5_dir:
        result["e5_cosine"] = e5_probe(args.e5_dir)
    print(json.dumps(result, indent=2, ensure_ascii=False))
