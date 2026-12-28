"""BM25 evidence ablation. A deterministic reader is given only the selected page spans."""

import argparse
import json
from pathlib import Path

from deep_research_agent.blind import Sheet, compare_sheets, fingerprint, render_packet
from deep_research_agent.chunking import Chunk, Document
from deep_research_agent.field_eval import OUT
from deep_research_agent.retrieval import BM25Index
from deep_research_agent.selective import DATA, Decision, passed, plan, summary
from deep_research_agent.selective_review import packet
from deep_research_agent.snapshots import Page, digest
from deep_research_agent.studio import render

ARMS = ("top1", "top2", "split")
OUTDIR = OUT.parent / "selective-v1-offline"
EXPECTED = Path("docs/selective-v1-offline.json")
SPANS = DATA.with_name("selective-v1-spans.json")


def retrieve(question, pages, arm):
    chunks = []
    for page in pages:
        doc = Document(page.key, page.key, Page(text=page.text), digest(page.text))
        chunks.append(Chunk(doc.span(0, len(page.text), "page", (page.title,))))
    query = question.split(" 请逐项")[0]
    parts = [p for p in query.split("？") if p] if arm == "split" else []
    ranked = BM25Index(chunks).rank(query, parts).ordered
    return [c.span.source_id for c in ranked[: 1 if arm == "top1" else 2]]


def read(selected):
    answers = []
    decisions = []
    for i in range(2):
        values = {}
        for number, spans in enumerate(selected, 1):
            if spans[i]:
                values.setdefault(spans[i], f"[S{number}]")
        cited = "、".join(f"{v} {sid}" for v, sid in values.items())
        if not cited:
            text = "现有资料不足，无法确定。"
        elif len(values) > 1:
            text = f"记录冲突，分别为 {cited}，无法确定唯一结论。"
        else:
            text = cited + "。"
        answers.append(f"第 {i + 1} 项　{text}")
        decisions.append("answer" if len(values) == 1 else "abstain")
    return decisions, "\n\n".join(answers)


def evaluate(case, selected, spans):
    # Check against the full dossier AFTER ranking and reading. A single-sided
    # definitive claim under unresolved conflict isn't supported by the full record.
    decisions, answer = read([spans[k] for k in selected])
    flags = []
    for i, truth in enumerate(case.answerable):
        all_values = {spans[p.key][i] for p in case.pages} - {None}
        if truth != (len(all_values) == 1):
            raise ValueError("Span annotations disagree with reference decision")
        flags.append(({spans[k][i] for k in selected} - {None}) == all_values)
    supported = all(ok or d != "answer" for ok, d in zip(flags, decisions, strict=True))
    verdict = Decision(
        decisions=decisions, facts=flags, grounded=supported, citations=True, rationale="exact span"
    )
    coverage = set(case.required) <= set(selected)
    return dict(
        kind=case.kind,
        answerable=case.answerable,
        decisions=decisions,
        selected=selected,
        facts=flags,
        grounded=supported,
        required_cited=coverage,
        passed=passed(case, verdict, coverage),
    ), answer


def experiment():
    trials, meta = plan()
    cases = {c.id: c for _, c, _ in trials}
    spans = json.loads(SPANS.read_bytes())
    pages = {p.key: p for c in cases.values() for p in c.pages}
    if set(pages) != set(spans) or any(
        len(v) != 2 or any(t is not None and (not t or t not in pages[k].text) for t in v)
        for k, v in spans.items()
    ):
        raise ValueError("Annotations must refer to real page text")
    rows = []
    answers = []
    for case in cases.values():
        for rep in (1, 2):
            for arm in ARMS:
                selected = retrieve(
                    case.question, case.pages if rep == 1 else case.pages[::-1], arm
                )
                record, answer = evaluate(case, selected, spans)
                rows.append(dict(case=case.id, profile=arm, repeat=rep, **record))
                answers.append(
                    dict(
                        answer=answer,
                        sources=[
                            dict(title=pages[k].title, id=f"S{i}")
                            for i, k in enumerate(selected, 1)
                        ],
                    )
                )
    result = dict(
        policy="selective-offline",
        dataset_sha256=meta["dataset_sha256"],
        span_digest=fingerprint(spans),
        rows=rows,
        selective=summary(rows, ARMS),
    )
    payload, key = packet(cases, rows, answers)
    return result, payload, key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--ratings", type=Path, nargs="+")
    args = parser.parse_args()
    result, payload, key = experiment()
    if args.check and result != json.loads(EXPECTED.read_bytes()):
        raise ValueError("Selective benchmark regression")
    OUTDIR.mkdir(parents=True, exist_ok=True)
    if args.ratings:
        people = [Sheet.model_validate_json(p.read_bytes()) for p in args.ratings]
        scores = compare_sheets(payload, key, people)
        (OUTDIR / "agreement.json").write_text(json.dumps(scores, indent=2), encoding="utf8")
        print(scores)
        return
    (OUTDIR / "results.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf8", newline="\n"
    )
    (OUTDIR / "review.html").write_text(render_packet(payload), encoding="utf8", newline="\n")
    (OUTDIR / "index.html").write_text(render([], result, demo=True), encoding="utf8", newline="\n")
    print(len(result["rows"]), "offline trials", OUTDIR)


if __name__ == "__main__":
    main()
