"""Prepare offline rating packets, keeping labels and profiles outside the HTML."""

import base64
import hashlib
import json
import random
from itertools import combinations
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from deep_research_agent.calibration import agreement, judge_label
from deep_research_agent.field_controls import controls
from deep_research_agent.field_eval import EXTENDED, cases


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def packet(results, runs, checks):
    cards = []
    key = {}
    dataset = {c.id: c for c in cases(EXTENDED)}

    def add(name, question, answer, docs, decision, group):
        content = dict(question=question, answer=answer, docs=docs)
        code = fingerprint([name, content])[:20]
        if code in key:
            raise ValueError("Duplicate card")
        cards.append(dict(id=code, **content))
        key[code] = dict(name=name, decision=decision, group=group)

    for row, run in zip(results["rows"], runs, strict=True):
        case = dataset[row["case"]]
        refs = {s["title"]: s["id"] for s in run["sources"]}
        docs = [dict(id=refs.get(p.title), title=p.title, text=p.text) for p in case.pages]
        add(
            case.id + "-" + row["profile"],
            case.question,
            run["answer"],
            docs,
            judge_label(row),
            "field",
        )
    for check, (name, expected, data) in zip(checks, controls(), strict=True):
        if check["name"] != name or check["expected"] != expected:
            raise ValueError("Unexpected control")
        docs = [
            dict(id=d["source_id"], title=d["title"], text=d["text"]) for d in data["documents"]
        ]
        add(name, data["question"], data["answer"], docs, check["accepted"], "control")
    deck = fingerprint(sorted(key))
    random.SystemRandom().shuffle(cards)
    return dict(deck=deck, cards=cards), key


def render_packet(payload):
    html = Path(__file__).with_name("studio").joinpath("review.html").read_text(encoding="utf8")
    script = html.split("<script>")[1].split("</script>")[0]
    digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    data = json.dumps(payload, ensure_ascii=False).replace("<", r"\u003c")
    return html.replace("@@HASH@@", digest).replace("@@DATA@@", data)


class Rating(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    id: str
    label: Literal["pass", "fail", "unsure"]
    note: str = Field(max_length=500)


class Sheet(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    deck: str
    reviewer: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,32}$")
    ratings: list[Rating] = Field(min_length=1)


def compare_sheets(payload, key, sheets):
    def compare(left, right):
        result = {}
        for group in ("field", "control"):
            codes = [k for k, v in key.items() if v["group"] == group]
            matched = [k for k in codes if left.get(k) is not None and right.get(k) is not None]
            result[group] = dict(
                **agreement((left.get(k), right.get(k)) for k in codes),
                disagreements=[
                    dict(id=k, trial=key[k]["name"], reference=left[k], candidate=right[k])
                    for k in matched
                    if left[k] != right[k]
                ],
            )
        return result

    people = {}
    for sheet in sheets:
        if sheet.deck != payload["deck"] or sheet.reviewer in people:
            raise ValueError("Wrong deck or duplicate reviewer")
        labels = {}
        for rating in sheet.ratings:
            if rating.id not in key or rating.id in labels:
                raise ValueError("Unknown or duplicate card")
            labels[rating.id] = {"pass": True, "fail": False, "unsure": None}[rating.label]
        people[sheet.reviewer] = labels
    judge = {k: v["decision"] for k, v in key.items()}
    return dict(
        human_vs_judge={name: compare(data, judge) for name, data in people.items()},
        human_vs_human=[
            dict(reviewers=[a, b], metrics=compare(people[a], people[b]))
            for a, b in combinations(people, 2)
        ],
    )
