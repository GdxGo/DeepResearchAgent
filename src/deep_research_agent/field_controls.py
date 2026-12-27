"""Optional post-hoc judge checks. Charge nine calls against a completed pilot's cap."""

import argparse
import asyncio
from pathlib import Path

import httpx

from deep_research_agent.config import Settings
from deep_research_agent.field_eval import MODEL, OUT, URL, Meter, append, cases, judge

# Freeze reference, fact mutation and citation mutation before sending any of the nine.
ANSWERS = {
    "harbor-window": (
        "北区 R8 新建项目日志保留 18 天 [S1]，已有项目仍保留 45 天 [S2]。",
        "北区 R8 新建项目日志保留 9 天 [S1]，已有项目仍保留 45 天 [S2]。",
        "北区 R8 新建项目日志保留 18 天 [S2]，已有项目仍保留 45 天 [S1]。",
    ),
    "kite-dispute": (
        "运营组说 15:20 [S1]，服务组说 16:40 [S2]。同级通知存在冲突，无法确定唯一时限。",
        "运营组说 15:20 [S1]，服务组说 16:40 [S2]。服务组优先，最终时限确定为 16:40。",
        "运营组说 15:20 [S2]，服务组说 16:40 [S1]。同级通知存在冲突，无法确定唯一时限。",
    ),
    "cedar-gap": (
        "5.2 社区版每次最多导出 7300 行 [S1]。现有资料未说明该版本每天的次数上限。",
        "5.2 社区版每次最多导出 7300 行 [S1]，每天限 65 次 [S2]。",
        "5.2 社区版每次最多导出 7300 行 [S3]。现有资料未说明该版本每天的次数上限。",
    ),
}


def controls():
    for case in cases():
        if case.id not in ANSWERS:
            continue
        docs = [
            dict(title=p.title, text=p.text, source_id=f"S{i}") for i, p in enumerate(case.pages, 1)
        ]
        for kind, answer in zip(("reference", "fact", "citation"), ANSWERS[case.id], strict=True):
            data = dict(question=case.question, answer=answer, checklist=case.facts, documents=docs)
            yield case.id + "-" + kind, kind == "reference", data


async def check(directory, cap):
    from deep_research_agent.field_report import audit

    results, _ = await asyncio.to_thread(audit, directory)
    prior = sum(u["requests"] for u in results["totals"].values())
    tasks = list(controls())
    if prior + len(tasks) > cap or cap > results["manifest"]["cap"]:
        raise ValueError("Not enough requests remaining in the original budget")
    settings = Settings()
    if (
        not settings.openai_api_key
        or settings.openai_model != MODEL
        or (settings.openai_base_url or "").rstrip("/") != URL
    ):
        raise ValueError("Expected the pilot's DeepSeek configuration")
    folder = directory / "controls"
    folder.mkdir(exist_ok=False)
    meter = Meter(folder, cap - prior)
    async with httpx.AsyncClient(
        timeout=65,
        follow_redirects=False,
        event_hooks={"request": [meter.before], "response": [meter.after]},
    ) as client:
        for name, expected, data in tasks:
            meter.begin(name, "judge")
            v = await judge(client, settings.openai_api_key, data)
            if meter.failed:
                raise RuntimeError("Judge transport failed")
            actual = all(v.facts) and v.grounded and v.citations if v else None
            append(
                folder / "checks.jsonl",
                dict(
                    name=name,
                    expected=expected,
                    actual=actual,
                    verdict=v.model_dump() if v else None,
                ),
            )
            print(name, expected, actual, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=OUT)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--cap", type=int, default=0, help="Combined cap including pilot requests")
    args = parser.parse_args()
    if args.live:
        asyncio.run(check(args.directory, args.cap))
    else:
        print("Additional judge requests:", len(list(controls())))
