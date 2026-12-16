"""Materialize deterministic synthetic manuals and separate span labels for retrieval tests."""

import json
from pathlib import Path

from deep_research_agent.snapshots import normalize

from .repository import InputPage

DATA = Path("data/hybrid-v2.jsonl")


def corpus(split):
    if split not in ("dev", "holdout"):
        raise ValueError("Expected dev or holdout")
    pages = []
    cases = []
    filler = {
        "dev": "每次例行检查应填写登记表，记录操作人员与审核人员的姓名。"
        "归档时按编号整理表格，逐项比对原始记录并签字确认。",
        "holdout": "办公区域每周组织一次清洁活动。各组依次领取工具并核对清单，"
        "结束后将工具送回保管室，由负责人登记交还情况。",
    }[split]
    padding = "\n".join(f"附录条目 {i:03d} {filler}" for i in range(270))
    for line in DATA.read_text("utf8").splitlines():
        row = json.loads(line)
        if row["split"] != split:
            continue
        key, category, body = row["id"], row["category"], row["body"]
        url = "https://manual.example.org/" + key
        title = row["title"]
        quotes = [] if category == "missing" else [body]
        if category == "long":
            quotes.append(row["extra"])
            body = f"第一章\n{body}\n{padding}\n末章\n{row['extra']}"
        elif category == "version":
            pages.append(
                InputPage(url + "-archive", title + "（存档）", normalize(row["extra"], html=False))
            )
        page = InputPage(url, title, normalize(body, html=False))
        pages.append(page)
        gold = []
        for quote in quotes:
            if page.page.text.count(quote) != 1:
                raise ValueError(f"Ambiguous gold span in {key}")
            start = page.page.text.index(quote)
            gold.append(
                dict(
                    doc_id=page.doc_id,
                    snapshot_id=page.page.version,
                    quote=quote,
                    start=start,
                    end=start + len(quote),
                )
            )
        cases.append(dict(id=key, category=category, question=row["question"], gold_evidence=gold))
    return pages, cases
