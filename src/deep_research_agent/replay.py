"""Frozen, validated search and page adapters. No web or model credentials needed."""

import json
import re
from pathlib import Path
from types import SimpleNamespace

import httpx

from deep_research_agent.fetcher import UnsafeUrlError
from deep_research_agent.model_gateway import ModelStageLimits, OpenAICompatibleResearchModel
from deep_research_agent.models import CitationAssessment, GapAnalysis, ResearchPlan, SourceRecord
from deep_research_agent.retrieval import terms
from deep_research_agent.snapshots import Page, digest, normalize

DEFAULT_DATA = Path("data/replay/v1")


def load_cases(root=DEFAULT_DATA):
    cases = json.loads((root / "cases.json").read_text("utf8"))
    ids = set()
    for case in cases:
        if case["id"] in ids or bool(case["gold_evidence"]) != case["answerable"]:
            raise ValueError(f"Invalid case {case['id']}")
        ids.add(case["id"])
        documents = {}
        for doc in case["documents"]:
            raw = (root / (doc["id"] + ".html")).read_text("utf8")
            text = (root / (doc["id"] + ".txt")).read_text("utf8")
            page = normalize(raw)
            if (
                digest(raw) != doc["html_sha256"]
                or digest(text) != doc["text_sha256"]
                or page.text != text
                or page.version != doc["snapshot_id"]
                or digest(doc["url"]) != doc["doc_id"]
                or bool(text) != (doc["status"] == "body")
            ):
                raise ValueError(f"Snapshot mismatch {doc['id']}")
            documents[doc["doc_id"]] = page
            doc["page"] = page
        for g in case["gold_evidence"]:
            page = documents[g["doc_id"]]
            if not (
                g["snapshot_id"] == page.version
                and 0 <= g["start"] < g["end"] <= len(page.text)
                and page.text[g["start"] : g["end"]] == g["quote"]
            ):
                raise ValueError(f"Gold span mismatch {case['id']}")
    return cases


class ReplayProvider:
    def __init__(self, case, maximum=120_000):
        self.queries = case["queries"]
        self.docs = {d["url"]: d for d in case["documents"]}
        self.maximum = maximum

    async def search(self, query, *, max_results):
        if query not in self.queries:
            raise ValueError("Unexpected query")
        return [
            SourceRecord(title=d["title"], url=d["url"], snippet=d["snippet"])
            for d in list(self.docs.values())[:max_results]
        ]

    async def fetch_page(self, url):
        doc = self.docs[url]
        match doc["status"]:
            case "blocked":
                raise UnsafeUrlError("Replay: non-public destination")
            case "timeout":
                raise httpx.ReadTimeout("Replay: timeout")
            case "unsupported":
                return Page(text="", status="unsupported")
        return doc["page"].limit(self.maximum)

    async def fetch_text(self, url):
        return (await self.fetch_page(url)).text


def extract(queries, digest):
    """Blind extractive baseline using only query terms and the rendered input."""
    sentences = {}
    parts = re.split(r"(?m)^\[S(\d+)\] ", digest)
    for sid, part in zip(parts[1::2], parts[2::2], strict=True):
        content = re.split(r"\n(?:Content|Snippet): ", part, maxsplit=1)
        if len(content) == 2:
            sentences[int(sid)] = re.split(r"(?<=[。！？])|\n", content[1])
    selected = []
    for query in queries:
        tokens = set(terms(query))
        candidates = [
            (len(tokens.intersection(terms(line))), -i, line.strip())
            for i, lines in sentences.items()
            for line in lines
            if 8 <= len(line.strip()) <= 200
        ]
        if candidates:
            score, neg_id, line = max(candidates)
            if score:
                selected.append(f"{line} [S{-neg_id}]")
    return "\n".join(dict.fromkeys(selected)) or "可用证据不足，无法判断。"


class ReplayModel(OpenAICompatibleResearchModel):
    """Use production messages and packing, replacing only the downstream model clients."""

    def __init__(self, queries, limits=None):
        self._limits = limits or ModelStageLimits()
        self._model_name = "offline-extractor"
        self._plan_llm = self._analysis_llm = self._verification_llm = self._report_llm = self
        self.queries = queries
        self.inputs = []

    def with_structured_output(self, schema, **kwargs):
        async def invoke(messages):
            if schema is ResearchPlan:
                return {
                    "parsed": ResearchPlan(objective=messages[-1][1], subquestions=self.queries)
                }
            self._capture(messages)
            if schema is GapAnalysis:
                return {"parsed": GapAnalysis(enough_evidence=True, coverage_score=0)}
            return {"parsed": CitationAssessment(valid=True)}

        return SimpleNamespace(ainvoke=invoke)

    def _capture(self, messages):
        text = (
            messages[-1][1]
            .split("<untrusted_sources>\n", 1)[1]
            .rsplit("\n</untrusted_sources>", 1)[0]
        )
        self.inputs.append(text)
        return text

    async def ainvoke(self, messages):
        return SimpleNamespace(content=extract(self.queries, self._capture(messages)))
