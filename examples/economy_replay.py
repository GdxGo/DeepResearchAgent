"""Measure search and prompt changes offline. Never infer a provider's billed savings."""

import argparse
import asyncio
import json
from os.path import commonprefix
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx

from deep_research_agent.field_eval import BUDGET, OUT, Dossier, cases
from deep_research_agent.field_report import audit, entries
from deep_research_agent.graph import DeepResearchGraph
from deep_research_agent.model_gateway import OpenAICompatibleResearchModel
from deep_research_agent.models import ResearchPlan, ResearchReport, ResearchRequest
from deep_research_agent.service import ResearchService
from deep_research_agent.studio import render


def inputs(archive=None):
    dataset = {case.id: case for case in cases()}
    if archive is None:
        for case in dataset.values():
            # Explicitly high overlap for a reproducible saturation stress test.
            topics = [p.title + suffix for suffix in (" 适用对象", " 资料核对") for p in case.pages]
            yield case.id, case, ResearchPlan(objective=case.question, subquestions=topics)
        return
    audit(archive)
    for row in entries(archive / "trials.jsonl"):
        if row["profile"] == "adaptive":
            report = ResearchReport.model_validate_json(
                (archive / "runs" / (row["run_id"] + ".json")).read_bytes()
            )
            yield row["trial"], dataset[row["case"]], report.plan


async def simulate(directory, case, plan, economy, provider=None, *, worker_context="compact"):
    prompts = []

    def reply(request):
        body = json.loads(request.content)
        messages = body["messages"]
        system = messages[0]["content"]
        if "research planner" in system:
            answer = plan.model_dump_json()
        elif "one researcher" in system:
            prompts.append(messages[-1]["content"])
            answer = json.dumps(dict(action="finish", source_ids=["S1"], note="Fixture"))
        elif "citation verifier" in system:
            answer = '{"valid":true,"issues":[]}'
        elif "research report" in system:
            answer = "Fixture [S1]."
        else:
            raise ValueError("Unexpected model operation")
        return httpx.Response(
            200,
            json=dict(
                id="mock",
                object="chat.completion",
                created=0,
                model="offline",
                choices=[
                    dict(
                        index=0,
                        finish_reason="stop",
                        message=dict(role="assistant", content=answer),
                    )
                ],
            ),
        )

    corpus = provider or Dossier(case.pages)
    async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
        model = OpenAICompatibleResearchModel(
            api_key="offline",
            model="offline",
            base_url="https://example.org/v1",
            http_async_client=client,
            worker_context=worker_context,
        )
        graph = DeepResearchGraph(
            model=model, search_provider=corpus, page_fetcher=corpus, retry_attempts=1
        )
        report = await ResearchService(graph, run_directory=directory).run(
            ResearchRequest(question=case.question, profile="adaptive", economy=economy, **BUDGET)
        )
    if report.errors or not prompts:
        raise RuntimeError(f"Replay failed: {report.errors}")
    return report, prompts


def summarize(report, prompts):
    stats = report.metrics.supervision
    return dict(
        searches=report.metrics.search_queries,
        workers=len(prompts),
        deferred=stats["deferred_queries"],
        reuses=stats["prefix_reuses"],
        prompt_bytes=sum(len(p.encode()) for p in prompts),
        common_bytes=len(commonprefix(prompts).encode()) if len(prompts) > 1 else 0,
    )


STAGES = {
    "adaptive": (False, "plain"),
    "search": (True, "plain"),
    "reuse": (True, "reuse"),
    "economy": (True, "compact"),
}


async def ablate(directory, fixtures):
    """Each successive arm changes exactly one component on each fixed plan."""
    rows = []
    for name, case, plan in fixtures:
        arms = {}
        source_lists = []
        for label, (economy, context) in STAGES.items():
            report, prompts = await simulate(directory, case, plan, economy, worker_context=context)
            # The mock gateway has no context limit, hence one render per uncached decision.
            summary = summarize(report, prompts)
            summary["renders"] = len(prompts) - summary["reuses"]
            arms[label] = summary
            source_lists.append([(s.id, str(s.url), s.content) for s in report.sources])
            if label == "search":
                plain = sorted(prompts)
            if label == "reuse" and sorted(prompts) != plain:
                raise ValueError("Evidence reuse changed a worker prompt")
        rows.append(
            dict(
                trial=name,
                arms=arms,
                identical_sources=all(s == source_lists[0] for s in source_lists),
            )
        )
    if not rows or not all(r["identical_sources"] for r in rows):
        raise ValueError("Empty experiment or source divergence")
    totals = {
        arm: {k: sum(r["arms"][arm][k] for r in rows) for k in rows[0]["arms"][arm]}
        for arm in STAGES
    }
    return dict(totals=totals, rows=rows)


async def compare(directory, fixtures):
    rows = []
    for name, case, plan in fixtures:
        result = dict(trial=name)
        sources = []
        for economy, label in [(False, "adaptive"), (True, "economy")]:
            report, prompts = await simulate(directory, case, plan, economy)
            result[label] = summarize(report, prompts)
            sources.append([(s.id, str(s.url), s.content) for s in report.sources])
        result["identical_sources"] = sources[0] == sources[1]
        rows.append(result)
    totals = {
        k: {metric: sum(r[k][metric] for r in rows) for metric in rows[0][k]}
        for k in ("adaptive", "economy")
    }
    return dict(totals=totals, rows=rows)


async def regress(directory):
    from deep_research_agent.engineering_bench import BUDGET as limits
    from deep_research_agent.engineering_bench import execute, load

    results = []
    dataset = load()
    for cap in (6, 12):
        arms = []
        for mode in (False, True):
            options = dict(limits, max_model_calls=cap, economy=mode)
            arms.append([await execute(row, "adaptive", directory, options) for row in dataset])
        a, b = arms
        results.append(
            dict(
                cap=cap,
                count=len(a),
                adaptive=sum(r.passed for r in a),
                economy=sum(r.passed for r in b),
                regressions=[
                    x.case_id for x, y in zip(a, b, strict=True) if x.passed and not y.passed
                ],
                violations=sum(not r.hard_budget_adherence for r in b),
            )
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        type=Path,
        nargs="?",
        const=OUT,
        help="Use the six local adaptive plans from the prior field experiment",
    )
    parser.add_argument(
        "--regression",
        action="store_true",
        help="Run both modes under both budgets on the 100-case suite",
    )
    args = parser.parse_args()
    fixtures = list(inputs(args.archive))
    if not fixtures:
        parser.error("No adaptive plans found")
    with TemporaryDirectory() as tmp:
        result = asyncio.run(compare(Path(tmp), fixtures))
        result.update(
            policy="economy-replay",
            archive=args.archive is not None,
            regression=asyncio.run(regress(Path(tmp))) if args.regression else [],
        )
    folder = Path("data/evaluations/economy")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / ("archive.json" if args.archive else "fixtures.json")
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(result["totals"])
    page = path.with_suffix(".html")
    page.write_text(render([], result, demo=True), encoding="utf8", newline="\n")
    print(page)
    if any(row["regressions"] or row["violations"] for row in result["regression"]):
        raise SystemExit("Quality or budget regression")
    if not all(row["identical_sources"] for row in result["rows"]):
        raise SystemExit("Source changes detected")


if __name__ == "__main__":
    main()
