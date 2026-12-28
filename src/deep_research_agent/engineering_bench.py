"""Frozen end-to-end benchmark. Gold data stays outside the model and tools."""

import argparse
import asyncio
import hashlib
import json
import re
from pathlib import Path

from deep_research_agent.diagnostics import diagnose, efficiency, paired
from deep_research_agent.evaluation import EvaluationCase, score_report, summarize
from deep_research_agent.graph import DeepResearchGraph
from deep_research_agent.model_gateway import ModelCallResult
from deep_research_agent.models import (
    CitationAssessment,
    GapAnalysis,
    ResearchPlan,
    ResearchRequest,
    SharedAction,
    SourceRecord,
    TokenUsage,
)
from deep_research_agent.service import ResearchService

DATA = Path("data/benchmarks/engineering-v2.jsonl")
PROFILES = ("one_shot", "full", "multi_agent", "react_team", "shared_team", "adaptive")
KEY = re.compile(r"\b(?:py|sql)-[a-z]+-(?:a|b|appendix|index)\b")
LINE = re.compile(r"(.+) \[(S\d+)\]")
BUDGET = dict(max_iterations=4, max_search_queries=6, max_total_sources=8, max_model_calls=12)


def load(path=DATA):
    rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    ids = set()
    for row in rows:
        if (
            row["id"] in ids
            or row["expected"] not in {"answer", "conflict", "abstain"}
            or bool(row["gold"]) != (row["expected"] != "abstain")
            or not set(row["gold"]) <= row["pages"].keys()
        ):
            raise ValueError(f"Invalid fixture {row['id']}")
        ids.add(row["id"])
    if not rows:
        raise ValueError("Empty dataset")
    return rows


class FrozenCorpus:
    def __init__(self, pages):
        self.pages = pages

    async def search(self, query, *, max_results):
        keys = dict.fromkeys(KEY.findall(query))
        return [
            SourceRecord(title=name, url="https://example.org/" + name)
            for name in self.pages
            if name.removesuffix("-copy") in keys
        ][:max_results]

    async def fetch_text(self, url):
        return self.pages[url.rsplit("/", 1)[-1]]


def result(value):
    return ModelCallResult(output=value, model="offline-extractor", usage=TokenUsage())


def links(sources):
    return [
        key
        for s in sources
        if s.content.startswith("See [")
        for key in KEY.findall(s.content)
        if not any(doc.title == key for doc in sources)
    ]


class Extractor:
    """No case ID, oracle, profile or expected answer is supplied to this policy."""

    async def create_plan(self, question):
        return result(
            ResearchPlan(
                objective=question, subquestions=list(dict.fromkeys(KEY.findall(question)))
            )
        )

    async def analyze_gaps(self, question, plan, sources, iteration):
        missing = links(sources)
        return result(
            GapAnalysis(
                enough_evidence=not missing,
                coverage_score=0 if missing else 1,
                follow_up_queries=missing,
            )
        )

    async def decide_action(self, question, task, sources):
        for key in task["topics"]:
            docs = [s for s in sources if s.title == key]
            query = key if not docs else next(iter(links(docs)), None)
            if query and not any(s.title == query for s in sources):
                if "web_search" in task["available"]:
                    return result(SharedAction(action="web_search", query=query))
                return result(SharedAction(action="abstain", note="No evidence"))
        refs = [
            s.id for s in sources if any(s.content.startswith(q + " = ") for q in task["topics"])
        ]
        if not refs:
            return result(SharedAction(action="abstain", note="No supported records"))
        return result(SharedAction(action="finish", source_ids=refs, note="See the cited records"))

    async def write_report(self, question, plan, sources, gap_analysis, **kwargs):
        lines = []
        for key in dict.fromkeys(KEY.findall(question)):
            found = [s for s in sources if s.content.startswith(key + " = ")]
            if not found:
                return result("ABSTAIN")
            if len({s.content for s in found}) > 1:
                lines.insert(0, "CONFLICT")
            lines.extend(f"{s.content} [{s.id}]" for s in found)
        return result("\n".join(lines))

    async def verify_citations(self, question, report, sources):
        excerpts = {f"{s.content} [{s.id}]" for s in sources}
        return result(
            CitationAssessment(
                valid=all(line in excerpts or line == "CONFLICT" for line in report.splitlines())
            )
        )


def grade(row, report):
    """Return None on an exact case-specific pass. Do not use the lexical proxy as truth."""
    answer = report.answer_markdown.strip()
    actual = {s.id: s for s in report.sources}
    observed = {s.title for s in report.sources if s.content == row["pages"].get(s.title)}
    abstained = answer in {"ABSTAIN", "研究证据不足，无法作答。"}
    if row["expected"] == "abstain":
        if not set(row["pages"]) <= observed:
            return "retrieval"
        if not abstained:
            return "unsupported_answer"
        if any(e.status == "error" for e in report.trace):
            return "execution"
        if any(
            t.get("status") in {"stalled", "budget"}
            for e in report.trace
            if e.operation == "react_round"
            for t in e.retrieval_details.get("tasks", {}).values()
        ):
            return "budget"
        if answer != "ABSTAIN" and not any(
            e.operation == "react_action" and e.output_summary == "abstain" for e in report.trace
        ):
            return "implicit_stop"
        return None
    if not set(row["gold"]) <= observed:
        return "retrieval"
    if abstained:
        return "unnecessary_abstention"
    lines = answer.splitlines()
    conflict = bool(lines and lines[0] == "CONFLICT")
    if conflict != (row["expected"] == "conflict"):
        return "conflict_handling"
    cited = []
    for line in lines[int(conflict) :]:
        match = LINE.fullmatch(line)
        if not match:
            return "output_format"
        source = actual.get(match[2])
        if (
            source is None
            or source.content != match[1]
            or row["pages"].get(source.title) != match[1]
        ):
            return "citation"
        cited.append(source.title)
    if sorted(cited) != sorted(row["gold"]):
        return "fact_coverage"
    return None if report.citation_assessment.valid else "verification"


async def execute(row, profile, directory, budget=None):
    corpus = FrozenCorpus(row["pages"])
    service = ResearchService(
        DeepResearchGraph(model=Extractor(), search_provider=corpus, page_fetcher=corpus),
        run_directory=directory / "runs",
    )
    req = ResearchRequest(question=row["question"], profile=profile, **(budget or BUDGET))
    report = await service.run(req)
    case = EvaluationCase.model_validate(row)
    record = score_report(case, req, report)
    failure = grade(row, report)
    record.passed = failure is None and record.hard_budget_adherence
    record.failure_reasons = [] if record.passed else [failure or "budget_overrun"]
    record.diagnosis = diagnose(
        report, passed=record.passed, budget_ok=record.hard_budget_adherence, verdict=failure
    )
    return record


def aggregate(rows):
    summary = summarize(rows)
    return dict(
        passed=summary.passed_cases,
        total=len(rows),
        model_calls=summary.total_model_calls,
        searches=summary.total_search_queries,
        p95_ms=summary.p95_elapsed_ms,
        **efficiency(rows),
    )


async def run(directory, *, tight=False):
    budget = {**BUDGET, "max_model_calls": 6 if tight else 12}
    dataset = load()
    directory.mkdir(parents=True, exist_ok=True)
    results = {}
    summary = {
        "dataset_sha256": hashlib.sha256(await asyncio.to_thread(DATA.read_bytes)).hexdigest(),
        "policy": "offline-extractor",
        "budget": budget,
        "profiles": {},
    }
    for profile in PROFILES:
        cases = [await execute(row, profile, directory, budget) for row in dataset]
        results[profile] = cases
        per_type = {
            category: aggregate([r for r in cases if r.category == category])
            for category in sorted({r.category for r in cases})
        }
        summary["profiles"][profile] = dict(**aggregate(cases), by_type=per_type)
        (directory / f"{profile}.jsonl").write_text(
            "".join(r.model_dump_json() + "\n" for r in cases), encoding="utf8"
        )
        print(profile, aggregate(cases), flush=True)
    for profile, rows in results.items():
        summary["profiles"][profile]["vs_full"] = paired(results["full"], rows)
    (directory / "matrix.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print("Matrix:", directory / "matrix.json")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/evaluations/engineering-v2"))
    parser.add_argument(
        "--tight", action="store_true", help="Limit all strategies to 6 model calls"
    )
    args = parser.parse_args()
    asyncio.run(run(args.out / ("tight" if args.tight else "standard"), tight=args.tight))


if __name__ == "__main__":
    main()
