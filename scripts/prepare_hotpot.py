"""Prepare the pinned public development split. No credentials or inference."""

import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import pyarrow.parquet as pq

REVISION = "1908d6afbbead072334abe2965f91bd2709910ab"
SHA = "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6"
URL = (
    f"https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/{REVISION}/"
    "distractor/validation-00000-of-00001.parquet"
)
ROOT = Path("data/evaluations/hotpot-v1")


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / "dev.parquet"
    if not path.exists():
        with urlopen(URL, timeout=120) as stream:
            raw = stream.read()
        if hashlib.sha256(raw).hexdigest() != SHA:
            raise ValueError("wrong parquet file")
        path.write_bytes(raw)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("wrong parquet file")
    rows = pq.read_table(path).to_pylist()
    if len({r["id"] for r in rows}) != 7405 or len(rows) != 7405:
        raise ValueError("unexpected development split")
    out = ROOT / "dev.json"
    out.write_text(
        json.dumps(rows, sort_keys=True, ensure_ascii=False, separators=(",", ":")),
        encoding="utf8",
        newline="\n",
    )
    print(out, hashlib.sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
