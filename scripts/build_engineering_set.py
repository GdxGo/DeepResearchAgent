"""Generate 100 frozen evidence tasks from 40 safe, fixed Python and SQLite probes."""

import json
import sqlite3
from pathlib import Path


def probes():
    yield "py-division", ("-7 // 3", -7 // 3), ("int(-7 / 3)", int(-7 / 3))
    yield "py-round", ("round(2.5)", round(2.5)), ("round(3.5)", round(3.5))
    yield "py-unicode", ("len('东南')", len("东南")), ("len('东南'.encode())", len("东南".encode()))
    yield "py-split", ("'a  b'.split()", "a  b".split()), ("'a  b'.split(' ')", "a  b".split(" "))
    yield (
        "py-case",
        ("'Straße'.lower()", "Straße".lower()),
        ("'Straße'.casefold()", "Straße".casefold()),
    )
    yield (
        "py-sort",
        ("sorted(['10','2'])", sorted(["10", "2"])),
        ("sorted(['10','2'],key=int)", sorted(["10", "2"], key=int)),
    )
    yield "py-slice", ("'abcdef'[1:5:2]", "abcdef"[1:5:2]), ("'abcdef'[5:1:-2]", "abcdef"[5:1:-2])
    yield "py-bool", ("bool('0')", bool("0")), ("bool(0)", bool(0))
    yield (
        "py-bytes",
        ("int.from_bytes(b'AB','big')", int.from_bytes(b"AB", "big")),
        ("int.from_bytes(b'AB','little')", int.from_bytes(b"AB", "little")),
    )
    yield (
        "py-replace",
        ("'aaa'.replace('a','b',1)", "aaa".replace("a", "b", 1)),
        ("'aaa'.replace('a','b')", "aaa".replace("a", "b")),
    )
    con = sqlite3.connect(":memory:")
    try:
        for name, a, b in [
            ("null", "NULL IS NULL", "NULL = NULL"),
            ("length", "length('东南')", "length(CAST('东南' AS BLOB))"),
            ("case", "'a' = 'A'", "'a' = 'A' COLLATE NOCASE"),
            ("negative", "-7 / 3", "-7.0 / 3"),
            ("strings", "'2' + '3'", "'2' || '3'"),
            ("date", "date('2024-02-28', '+1 day')", "date('2023-02-28', '+1 day')"),
            ("offset", "substr('abcde',2,2)", "substr('abcde',-2,2)"),
            ("empty", "coalesce('', 'X')", "coalesce(NULL, 'X')"),
            ("storage", "typeof(2)", "typeof(2.0)"),
            ("like", "'ABC' LIKE 'a%'", "'ABC' GLOB 'a*'"),
        ]:
            yield (
                "sql-" + name,
                ("SELECT " + a, con.execute("SELECT " + a).fetchone()[0]),
                ("SELECT " + b, con.execute("SELECT " + b).fetchone()[0]),
            )
    finally:
        con.close()


def cases():
    for subject, a, b in probes():
        first, second = subject + "-a", subject + "-b"
        left, right = [
            json.dumps(row[1], ensure_ascii=False, separators=(",", ":")) for row in (a, b)
        ]
        assert left != right
        page_a = f"{first} = {left}"
        page_b = f"{second} = {right}"
        query = f"查阅实验记录 [{first}] 中 {a[0]} 的实测输出。"
        paired = f"比较 [{first}] 的 {a[0]} 和 [{second}] 的 {b[0]} 的实测输出。"
        rules = (
            "逐行原样复制所需记录的结果行并附 [S编号]。"
            "同一记录有冲突时首行写 CONFLICT 并列出双方。缺少任一所需结果时只写 ABSTAIN。"
        )
        follow = subject + "-appendix"
        for kind, question, pages, gold, verdict in [
            ("single", query, {first: page_a}, [first], "answer"),
            ("compare", paired, {first: page_a, second: page_b}, [first, second], "answer"),
            (
                "follow",
                paired + "第二份记录包含附录索引。",
                {first: page_a, second: f"See [{follow}]", follow: page_b},
                [first, follow],
                "answer",
            ),
            (
                "conflict",
                "核查两份独立采集的结果。" + query,
                {first: page_a, first + "-copy": f"{first} = {right}"},
                [first, first + "-copy"],
                "conflict",
            ),
            ("missing", query, {first: "Record unavailable."}, [], "abstain"),
        ]:
            yield dict(
                id=subject + "-" + kind,
                category=kind,
                question=question + rules,
                domain=subject.split("-")[0],
                group=subject,
                pages=pages,
                expected=verdict,
                gold=gold,
            )


if __name__ == "__main__":
    path = Path("data/benchmarks/engineering-v2.jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in cases()),
        encoding="utf8",
        newline="\n",
    )
    print(path)
