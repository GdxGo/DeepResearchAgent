"""Offline dispatch replay. No paid requests unless --live and a valid cap are explicit."""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path

from deep_research_agent import dispatch as d
from deep_research_agent import dispatch_replay as replay
from deep_research_agent import dispatch_report
from deep_research_agent import hotpot as h
from deep_research_agent.config import Settings

TRACES = replay.SPEC.with_name("dispatch-v1-traces.jsonl")
SUMMARY = Path("docs/dispatch-v1-offline.json")
LIVE = d.ROOT / "live"


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--baseline", action="store_true", help="replay the published traces")
    mode.add_argument("--check", action="store_true", help="verify against original local text")
    mode.add_argument("--live", action="store_true", help="requires new paid allowance")
    mode.add_argument("--audit", action="store_true", help="score an existing local run")
    cli.add_argument("--cap", type=int, default=0)
    return cli


def limit(cap):
    if cap not in (108, 216):
        raise ValueError("choose an exact 12 or 24 question budget")
    return cap // 9


def baseline(check=False):
    raw = TRACES.read_bytes().replace(b"\r\n", b"\n")
    if (
        hashlib.sha256(raw).hexdigest()
        != "f12cf85e168b5de081a2dbdc10f08d2f485b30ec2c423f9b7acf5658baf62918"
    ):
        raise ValueError("unexpected dispatch traces")
    packets = [json.loads(line) for line in raw.splitlines()]
    if check and packets != replay.prepare():
        raise ValueError("different BM25 order, labels or references")
    summary, groups = replay.experiment(packets)
    if summary != json.loads(SUMMARY.read_bytes()):
        raise ValueError("dispatch baseline changed")
    return summary, groups


def dashboard(summary, groups):
    compact = {}
    for mode, rows in groups.items():
        compact[mode] = [
            [
                r["id"],
                r["kind"],
                r["required"],
                r["order"],
                *[
                    [r[a][k] for k in ("choices", "pages", "reasons", "routes", "links")]
                    for a in d.ARMS
                ],
            ]
            for r in rows
        ]
    payload = json.dumps(dict(summary=summary, groups=compact), separators=(",", ":"))
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    return template.replace("__DATA__", payload.replace("<", "\\u003c"))


def main():
    args = parser().parse_args()
    spec = json.loads(replay.SPEC.read_bytes())
    if args.check or args.baseline:
        summary, groups = baseline(args.check)
        d.ROOT.mkdir(parents=True, exist_ok=True)
        dest = d.ROOT / "index.html"
        dest.write_text(dashboard(summary, groups), encoding="utf8")
        print(dest, summary["forced"]["all"])
        return
    if not args.live and not args.audit:
        print(spec)
        return
    rows = d.select(d.records())
    if d.protocol(rows) != spec:
        raise ValueError("unexpected protocol")
    if args.live:
        n = limit(args.cap)
        s = Settings()
        if (
            not s.openai_api_key
            or s.openai_model != h.MODEL
            or (s.openai_base_url or "").rstrip("/") != h.URL
        ):
            raise ValueError("unexpected model or endpoint")
        asyncio.run(d.run(rows[:n], LIVE, args.cap, s.openai_api_key))
    trials = (LIVE / "trials.jsonl").read_bytes().splitlines()
    n = limit(len(trials) * 3)
    result = dispatch_report.audit(rows[:n], LIVE)
    (LIVE / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(result["summary"])


if __name__ == "__main__":
    main()
