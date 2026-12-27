"""Validate both benchmark outputs and publish a trace-free comparison."""

import argparse
import hashlib
import json
from html import escape
from pathlib import Path

from deep_research_agent.diagnostics import paired
from deep_research_agent.engineering_bench import BUDGET, DATA, PROFILES, aggregate, load
from deep_research_agent.evaluation import CaseEvaluation

KINDS = dict(single="单条", compare="对照", follow="追查附录", conflict="冲突", missing="缺失")


def read_budget(directory, limit, digest, fixtures):
    matrix = json.loads((directory / "matrix.json").read_text(encoding="utf8"))
    if (
        matrix["dataset_sha256"] != digest
        or matrix["policy"] != "offline-extractor"
        or matrix["budget"] != {**BUDGET, "max_model_calls": limit}
    ):
        raise ValueError(f"Incompatible matrix: {directory}")
    results = {}
    for profile in PROFILES:
        rows = [
            CaseEvaluation.model_validate_json(line)
            for line in (directory / f"{profile}.jsonl").read_bytes().splitlines()
        ]
        if (
            len(rows) != len(fixtures)
            or {r.case_id: (r.question, r.category) for r in rows} != fixtures
        ):
            raise ValueError(f"Wrong cases: {directory}/{profile}")
        metrics = aggregate(rows)
        if any(matrix["profiles"][profile][k] != v for k, v in metrics.items()):
            raise ValueError(f"Stale matrix: {directory}/{profile}")
        results[profile] = rows
    return results


def summarize_rows(rows):
    info = aggregate(rows)
    # Timing is machine-dependent. The local policy has no API usage or prices.
    return dict(
        passed=info["passed"],
        model_calls=info["model_calls"],
        searches=info["searches"],
        model_calls_per_pass=info["model_calls_per_pass"],
        primary_failures=info["primary_failures"],
        passed_by_type={k: sum(r.passed for r in rows if r.category == k) for k in KINDS},
        hard_budget_violations=sum(not r.hard_budget_adherence for r in rows),
    )


def compare(directory):
    digest = hashlib.sha256(DATA.read_bytes()).hexdigest()
    dataset = load()
    fixtures = {r["id"]: (r["question"], r["category"]) for r in dataset}
    normal = read_budget(directory / "standard", 12, digest, fixtures)
    tight = read_budget(directory / "tight", 6, digest, fixtures)
    return dict(
        policy="offline-extractor",
        dataset_sha256=digest,
        scenarios=len(dataset),
        questions=len({r["question"] for r in dataset}),
        type_counts={k: sum(r["category"] == k for r in dataset) for k in KINDS},
        standard_budget=BUDGET,
        tight_budget={**BUDGET, "max_model_calls": 6},
        profiles={
            p: dict(
                standard=summarize_rows(normal[p]),
                tight=summarize_rows(tight[p]),
                tight_vs_standard=paired(normal[p], tight[p]),
            )
            for p in PROFILES
        },
    )


def render(data):
    body = []
    changes = []
    for profile, result in data["profiles"].items():
        name = escape(profile)
        a, b = result["standard"], result["tight"]
        cells = []
        for key in ["passed", "model_calls", "searches", "model_calls_per_pass"]:
            left, right = a[key], b[key]
            cells.append(
                f"<td>{left if left is not None else '—'} → "
                f"<b>{right if right is not None else '—'}</b></td>"
            )
        body.append(f"<tr><th>{name}</th>{''.join(cells)}</tr>")
        details = []
        for kind, label in KINDS.items():
            left, right = a["passed_by_type"][kind], b["passed_by_type"][kind]
            css = "loss" if right < left else ""
            details.append(f'<span class="{css}">{label} {left} → {right}</span>')
        delta = result["tight_vs_standard"]
        gain, loss = delta["improved"], delta["regressed"]
        failures = ", ".join(f"{k} × {v}" for k, v in b["primary_failures"].items()) or "无"
        changes.append(
            f"<details><summary>{name}　新增通过 {len(gain)}　退化 {len(loss)}</summary>"
            f"<section>{''.join(details)}</section>"
            f"<p>新增通过　{escape(', '.join(gain) or '无')}</p>"
            f"<p>退化　{escape(', '.join(loss) or '无')}</p>"
            f"<p>低预算失败分类　{escape(failures)}</p>"
            "</details>"
        )
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>DeepResearchAgent · 双预算评测</title>
<style>
body{{font:16px/1.65 system-ui,sans-serif;margin:auto;max-width:990px;padding:4vw;
color:#173049;background:#f6f8fa}}small,b{{color:#006b60}}h1{{line-height:1.2}}
table{{width:100%;white-space:nowrap;border-collapse:collapse;text-align:right}}
div,details{{border:1px solid #d7e1e7;background:white;border-radius:10px;overflow:auto}}
td,th,details{{padding:12px 16px}}tr{{border-bottom:1px solid #e0e9ef}}
th:first-child{{text-align:left}}details{{margin-bottom:8px}}summary{{cursor:pointer}}
section{{display:flex;gap:16px;flex-wrap:wrap;margin-top:16px}}
.loss{{color:#ad3800;font-weight:bold}}p{{color:#486077;overflow-wrap:anywhere}}
</style><small>DEEP RESEARCH AGENT　/　ENGINEERING V2</small>
<h1>模型调用预算减半，哪些任务会退化？</h1>
<p>每题调用上限 12 → 6。每种策略运行 {data["scenarios"]} 个场景，
覆盖 {data["questions"]} 个不同问题。
使用真实编排图、固定语料和脚本模型。调用量包含失败任务的消耗。结果只反映离线流程表现。</p>
<div><table><thead><tr><th>策略</th><th>通过数</th><th>模拟模型调用</th><th>检索次数</th>
<th>每通过一题的调用数</th></tr></thead><tbody>{"".join(body)}</tbody></table></div>
<h2>逐题配对</h2><p>展开策略查看各题型通过数与变化的场景 ID。每类 20 个场景。</p>
{"".join(changes)}<p>数据集 SHA-256　{data["dataset_sha256"]}</p></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=Path("data/evaluations/engineering-v2"))
    parser.add_argument("--check", type=Path, help="Fail if results differ from the baseline JSON")
    args = parser.parse_args()
    dest = args.dir
    data = compare(dest)
    (dest / "comparison.json").write_text(
        json.dumps(data, indent=2) + "\n", encoding="utf8", newline="\n"
    )
    (dest / "comparison.html").write_text(render(data), encoding="utf8")
    print(dest / "comparison.html")
    if args.check and json.loads(args.check.read_bytes()) != data:
        raise SystemExit(f"Benchmark changed. Compare {dest / 'comparison.json'} with {args.check}")


if __name__ == "__main__":
    main()
