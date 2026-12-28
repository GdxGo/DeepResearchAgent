"""Randomized, repeat-safe blind packets, independent from the order of evaluation."""

import random

from deep_research_agent.blind import fingerprint

CONTROLS = {
    "amber-crane": ("周日 09:35 开门 [S1]，入口资料不足。", False),
    "lake-bell": ("最低年龄无法确定 [S3]，散场后不能再入场 [S1]。", True),
    "foam-ride": ("现有资料无法确定这两项。", True),
    "cloud-glass": ("最低年龄为 14 岁 [S2]，需戴护目镜 [S1][S2]。", False),
}


def packet(cases, rows, answers):
    cards = []
    key = {}

    def add(name, case, answer, refs, label, group):
        docs = [dict(id=refs.get(p.title), title=p.title, text=p.text) for p in case.pages]
        content = dict(question=case.question, answer=answer, docs=docs)
        code = fingerprint([name, content])[:20]
        if code in key:
            raise ValueError("Duplicate review card")
        cards.append(dict(id=code, **content))
        key[code] = dict(group=group, decision=label, name=name)

    for row, answer in zip(rows, answers, strict=True):
        case = cases[row["case"]]
        refs = {s["title"]: s["id"] for s in answer["sources"]}
        label = row["passed"] if row["decisions"] else None
        add(
            f"{case.id}-{row['repeat']}-{row['profile']}",
            case,
            answer["answer"],
            refs,
            label,
            "field",
        )
    for case_id, (answer, label) in CONTROLS.items():
        case = cases[case_id]
        refs = {p.title: f"S{i}" for i, p in enumerate(case.pages, 1)}
        add("control-" + case_id, case, answer, refs, label, "control")
    random.SystemRandom().shuffle(cards)
    return dict(cards=cards, deck=fingerprint(sorted(key))), key
