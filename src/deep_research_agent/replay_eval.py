"""Run paired A/B/C experiments against the live graph with offline adapters."""

import argparse
import asyncio
import json
import tempfile
from html import escape
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from deep_research_agent.graph import DeepResearchGraph
from deep_research_agent.models import ResearchRequest
from deep_research_agent.replay import DEFAULT_DATA, ReplayModel, ReplayProvider, load_cases
from deep_research_agent.service import ResearchService
from deep_research_agent.snapshots import SnapshotStore, digest

GROUPS = {"A": (16_000, "prefix"), "B": (120_000, "prefix"), "C": (120_000, "bm25")}


def covers(spans, gold):
    intervals = sorted(
        (s.start, s.end)
        for s in spans
        if s.doc_id == gold["doc_id"] and s.snapshot_id == gold["snapshot_id"]
    )
    cursor = gold["start"]
    for left, right in intervals:
        if left <= cursor:
            cursor = max(cursor, right)
    return cursor >= gold["end"]


def _score(case, report, store, maximum, model):
    events = [e for e in report.trace if e.evidence]
    if len(events) != 3 or len(model.inputs) != 3:
        raise ValueError(f"Missing model input for {case['id']}: {report.errors}")
    for event, actual in zip(events, model.inputs, strict=True):
        if not len(actual) == event.evidence_context_characters <= event.evidence.character_limit:
            raise ValueError("Evidence budget exceeded")
        for s in event.evidence.spans:
            source = next(src for src in report.sources if src.id == s.source_id)
            raw = source.snippet if s.kind == "snippet" else store.load(s.snapshot_id).text
            if (
                digest(str(source.url)) != s.doc_id
                or raw[s.start : s.end] != s.text
                or s.text not in actual
            ):
                raise ValueError(f"Invalid visible range in {case['id']}")
    pack = events[1].evidence
    # A truncates a frozen page and therefore has its own version ID. Only project
    # coordinates onto that version after checking the full retained prefix.
    gold = []
    versions = {digest(str(s.url)): s.snapshot_id for s in report.sources}
    for item in case["gold_evidence"]:
        page = next(d["page"] for d in case["documents"] if d["doc_id"] == item["doc_id"])
        version = versions[item["doc_id"]]
        if store.load(version).text != page.text[:maximum]:
            raise ValueError("Replay text differs from the labeled version")
        gold.append({**item, "snapshot_id": version} if item["end"] <= maximum else item)
    first = next(
        (k for k in range(1, len(pack.top5) + 1) if any(covers(pack.top5[:k], g) for g in gold)),
        None,
    )
    reasons = []
    for g in gold:
        if g["end"] > maximum:
            reasons.append("抓取截断")
        elif not covers(pack.top5, g):
            reasons.append("未进前五")
        elif not covers(pack.spans, g):
            reasons.append("输入截断")
        elif g["quote"] not in report.answer_markdown:
            reasons.append("回答遗漏")
    if not gold:
        reasons.append("无正文，摘要不足")
    citations = [
        item.model_dump(mode="json") for claim in report.claim_evidence for item in claim.evidence
    ]

    def rate(fn):
        return mean(int(fn(g)) for g in gold) if gold else None

    return dict(
        id=case["id"],
        question=case["question"],
        queries=case["queries"],
        candidates=[
            s.model_dump(mode="json", exclude={"retrieved_at", "content"}) for s in report.sources
        ],
        top5=[
            {
                **s.model_dump(),
                "text": (
                    store.load(s.snapshot_id).text
                    if s.kind == "body"
                    else next(src.snippet for src in report.sources if src.id == s.source_id)
                )[s.start : s.end],
            }
            for s in pack.top5
        ],
        writing_input=model.inputs[1],
        inputs={e.operation: actual for e, actual in zip(events, model.inputs, strict=True)},
        manifests={e.operation: e.evidence.model_dump() for e in events if e != events[1]},
        writing=pack.model_dump(),
        answer=report.answer_markdown,
        citations=citations,
        omissions=reasons,
        gold=case["gold_evidence"],
        recall5=rate(lambda g: covers(pack.top5, g)),
        rr=(1 / first if first else 0) if gold else None,
        visible=rate(lambda g: covers(pack.spans, g)),
        facts=rate(lambda g: g["quote"] in report.answer_markdown),
        cited_gold=rate(
            lambda g: any(
                c["snapshot_id"] == g["snapshot_id"]
                and c["origin"] == "writing"
                and c["start"] <= g["start"]
                and c["end"] >= g["end"]
                and digest(c["source_url"]) == g["doc_id"]
                for c in citations
            )
        ),
        false_answer=None if gold else "[S" in report.answer_markdown,
        calls=report.metrics.model_calls,
        searches=report.metrics.search_queries,
        fetch=report.metrics.fetch_counts,
        availability=report.metrics.availability_counts,
        stage_ms={e.operation: e.evidence.timings_ms for e in events},
        input_upper_bound=pack.input_token_upper_bound,
    )


async def run_case(case, group, root):
    maximum, strategy = GROUPS[group]
    provider = ReplayProvider(case, maximum)
    model = ReplayModel(case["queries"])
    store = SnapshotStore(root / "snapshots")
    graph = DeepResearchGraph(
        model=model,
        search_provider=provider,
        page_fetcher=provider,
        snapshot_store=store,
        prefix_limit=maximum,
        retry_attempts=1,
    )
    service = ResearchService(graph, run_directory=root / "runs")
    started = perf_counter()
    report = await service.run(
        ResearchRequest(
            question=case["question"], max_iterations=1, retrieval=strategy, max_model_calls=4
        )
    )
    elapsed = round((perf_counter() - started) * 1000, 3)
    return {**_score(case, report, store, maximum, model), "group": group, "elapsed_ms": elapsed}


def summarize(rows):
    data = {}
    for group in GROUPS:
        subset = [r for r in rows if r["group"] == group]
        valid = [r for r in subset if r["gold"]]
        missing = [r for r in subset if not r["gold"]]
        data[group] = {
            key: mean(r[key] for r in valid)
            for key in ("recall5", "rr", "visible", "facts", "cited_gold")
        }
        data[group].update(
            false_answers=sum(r["false_answer"] for r in missing),
            median_ms=median(r["elapsed_ms"] for r in subset),
            packing_ms=median(r["writing"]["timings_ms"]["total"] for r in subset),
        )
    return data


def render(rows, summary):
    cards = []
    for row in rows[::3]:
        group = [r for r in rows if r["id"] == row["id"]]
        quotes = " ".join(f"[{g['start']}, {g['end']}) {g['quote']}" for g in row["gold"])
        columns = []
        for r in group:
            details = ""
            for label, key in [
                ("候选原文 · 最多五条", "top5"),
                ("写作实际输入", "writing_input"),
                ("引用定位", "citations"),
            ]:
                value = (
                    r[key]
                    if key == "writing_input"
                    else json.dumps(r[key], indent=2, ensure_ascii=False)
                )
                details += (
                    f"<details><summary>{label}</summary><pre>{escape(value)}</pre></details>"
                )
            status = "、".join(r["omissions"]) or "全部命中"
            columns.append(f"""<section><b>{r["group"]} · {status}</b> · {r["elapsed_ms"]:.1f} ms
            <p>{escape(r["answer"])}</p>{details}</section>""")
        cards.append(f"""<article><h2>{escape(row["id"])} · {escape(row["question"])}</h2>
            <p>{escape(quotes or "无标准证据")}</p><div>{"".join(columns)}</div></article>""")
    table = "".join(
        f"""<tr><td>{k}</td><td>{s["recall5"]:.0%}</td><td>{s["visible"]:.0%}</td>
        <td>{s["facts"]:.0%}</td><td>{s["false_answers"]}/2</td>
        <td>{s["median_ms"]:.1f} ms</td></tr>"""
        for k, s in summary.items()
    )
    return (
        """<!doctype html><html lang="zh-CN"><meta charset=utf-8>
    <meta name=viewport content="width=device-width,initial-scale=1">
    <title>DeepResearchAgent · 原文回放</title><style>
    body{margin:4%;background:#f5f7fa;color:#15344a;font:16px/1.6 system-ui}
    article,table{background:white;border-radius:12px;padding:20px;margin:16px 0;width:100%;
    box-sizing:border-box}h2{font-size:18px}div{display:grid;gap:16px;
    grid-template-columns:repeat(auto-fit,minmax(min(340px,100%),1fr))}
    section{min-width:0;background:#eff5f8;border-radius:10px;padding:16px}
    summary{cursor:pointer;color:#006c77}pre{white-space:pre-wrap;overflow-wrap:anywhere;
    max-height:380px;overflow:auto}td,th{text-align:left}</style>
    <h1>从网页到引用 · 固定证据回放</h1>
    <p>A 短前缀　B 长文前缀　C 长文 BM25　|　写作 14,000 字符，单来源 4,000 字符</p>
    <p>10 道有答案题取宏平均。2 道无答案题单列。离线抽取器只做词面选择，未调用大模型。</p>
    <table><tr><th>组</th><th>Recall@5</th><th>写作可见</th><th>原句命中</th>
    <th>误答</th><th>中位耗时</th></tr>"""
        + table
        + "</table>"
        + "".join(cards)
        + "</html>"
    )


async def run(output):
    cases = load_cases()
    with tempfile.TemporaryDirectory() as directory:
        rows = [await run_case(c, g, Path(directory) / g) for c in cases for g in GROUPS]
    summary = summarize(rows)
    output.mkdir(parents=True, exist_ok=True)
    payload = dict(
        dataset=digest((DEFAULT_DATA / "cases.json").read_text("utf8")),
        groups=GROUPS,
        profile="full",
        limits={"analysis": 8000, "writing": 14000, "verification": 16000, "per_source": 4000},
        model="offline-extractor",
        external_requests=0,
        provider_token_usage=None,
        summary=summary,
        rows=rows,
    )
    (output / "comparison.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf8"
    )
    (output / "comparison.html").write_text(render(rows, summary), encoding="utf8")
    print(json.dumps(summary, indent=2))
    print(output.resolve())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("data/evaluations/replay"))
    asyncio.run(run(parser.parse_args().output_dir))
