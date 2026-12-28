"""Build new retrieval layouts from fixed local Python and SQLite probes."""

import json
import sqlite3
from pathlib import Path

from scripts.build_engineering_set import probes

DATA = Path("data/benchmarks/stress-v1.jsonl")


def subjects():
    yield from probes()
    yield (
        "py-count",
        ("'banana'.count('a')", "banana".count("a")),
        ("'banana'.count('ana')", "banana".count("ana")),
    )
    yield (
        "py-bits",
        ("(13).bit_count()", (13).bit_count()),
        ("(13).bit_length()", (13).bit_length()),
    )
    yield "py-divmod", ("divmod(11, 4)", divmod(11, 4)), ("divmod(-11, 4)", divmod(-11, 4))
    yield "py-bases", ("int('11', 2)", int("11", 2)), ("int('11', 8)", int("11", 8))
    yield (
        "py-strip",
        ("'abca'.strip('ab')", "abca".strip("ab")),
        ("'abca'.removeprefix('ab')", "abca".removeprefix("ab")),
    )
    yield "py-sum", ("sum(range(4))", sum(range(4))), ("sum(range(1, 5))", sum(range(1, 5)))
    yield "py-empty", ("any([])", any([])), ("all([])", all([]))
    yield "py-order", ("'cab'.find('a')", "cab".find("a")), ("'cab'.find('d')", "cab".find("d"))
    yield (
        "py-tab",
        (r"len('x\ty'.expandtabs(4))", len("x\ty".expandtabs(4))),
        (r"len('x\ty')", len("x\ty")),
    )
    yield (
        "py-part",
        ("'a-b-c'.partition('-')", "a-b-c".partition("-")),
        ("'a-b-c'.rpartition('-')", "a-b-c".rpartition("-")),
    )
    db = sqlite3.connect(":memory:")
    try:
        for name, a, b in [
            ("replace", "replace('abb','b','c')", "replace('abb','a','c')"),
            ("trim", "ltrim('abba','a')", "rtrim('abba','a')"),
            ("find", "instr('abc','b')", "instr('abc','z')"),
            ("cast", "CAST('12ab' AS INTEGER)", "CAST('ab12' AS INTEGER)"),
            ("hex", "hex('A')", "unicode('A')"),
            ("logic", "0 AND NULL", "1 OR NULL"),
            ("zero", "1/0", "0/1"),
            ("mask", "5 & 3", "5 | 3"),
            ("range", "4 BETWEEN 4 AND 6", "4 BETWEEN 6 AND 4"),
            ("quote", "quote('abc')", "quote(NULL)"),
        ]:

            def probe(expr, conn=db):
                query = "SELECT " + expr
                return query, conn.execute(query).fetchone()[0]

            yield "sql-" + name, probe(a), probe(b)
    finally:
        db.close()


def cases():
    for group, left, right in subjects():
        a, b, i, j = [group + "-" + s for s in ("a", "b", "index", "appendix")]
        av, bv = [
            json.dumps(x[1], ensure_ascii=False, separators=(",", ":")) for x in (left, right)
        ]
        if av == bv:
            raise ValueError(group)
        first, second = f"{a} = {av}", f"{b} = {bv}"
        ask = f"核查 [{a}] 的 {left[0]} 实测记录"
        both = ask + f"及 [{b}] 的 {right[0]} 实测记录"
        rules = (
            "，遇到索引请继续追查。逐行原样复制所有所需结果并附 [S编号]。"
            "同一记录有冲突时首行写 CONFLICT 并列出双方。缺少任一所需结果时只写 ABSTAIN。"
        )
        via_i, via_j = f"See [{i}]", f"See [{j}]"
        for category, question, pages, gold, expected in [
            ("indirect", ask, {a: via_i, i: first}, [i], "answer"),
            ("chain", both, {a: first, b: via_i, i: via_j, j: second}, [a, j], "answer"),
            ("branches", both, {a: via_i, b: via_j, i: first, j: second}, [i, j], "answer"),
            ("partial", both, {a: first, b: "Record unavailable."}, [], "abstain"),
            ("cycle", ask, {a: via_i, i: f"See [{a}]"}, [], "abstain"),
            (
                "contradiction",
                both,
                {a: first, a + "-copy": f"{a} = {bv}", b: second},
                [a, a + "-copy", b],
                "conflict",
            ),
        ]:
            yield dict(
                id=group + "-" + category,
                category=category,
                question=question + rules,
                domain=group.split("-")[0],
                group=group,
                pages=pages,
                gold=gold,
                expected=expected,
            )


if __name__ == "__main__":
    DATA.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in cases()),
        encoding="utf8",
        newline="\n",
    )
