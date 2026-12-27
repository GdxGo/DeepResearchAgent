"""Offline ReAct team demo. Scripted choices, real graph, no model or search credentials."""

import asyncio
from pathlib import Path

from deep_research_agent.graph import DeepResearchGraph
from deep_research_agent.models import ResearchPlan, ResearchRequest, WorkerAction
from deep_research_agent.service import ResearchService
from examples.multi_agent_demo import Corpus, OfflineModel

QUESTION = "What are the retention and recovery windows for Atlas v2?"


class DemoWorker(OfflineModel):
    async def create_plan(self, question):
        return self._result(
            ResearchPlan(objective=question, subquestions=["recovery", "retention"])
        )

    async def decide_action(self, question, task, sources):
        if not task["history"]:
            action = WorkerAction(action="web_search", query=task["topics"][0])
        elif task["task_id"] == "W1" and task["worker"] == "W1":
            action = WorkerAction(
                action="handoff",
                target="W2",
                note="Check Atlas recovery manual for the missing recovery window.",
            )
        elif task["task_id"] == "W1" and task["history"][-1]["action"] == "handoff":
            action = WorkerAction(action="web_search", query="Atlas recovery manual")
        else:
            title = "manual" if task["task_id"] == "W1" else "retention"
            source = next(s for s in sources if s.title == title)
            action = WorkerAction(action="finish", note=source.content, source_ids=[source.id])
        return self._result(action)


async def main():
    corpus = Corpus()
    graph = DeepResearchGraph(model=DemoWorker(), search_provider=corpus, page_fetcher=corpus)
    directory = Path("data/evaluations/react-demo")
    report = await ResearchService(graph, run_directory=directory).run(
        ResearchRequest(question=QUESTION, profile="react_team", max_iterations=4)
    )
    print("Offline simulation with scripted decisions")
    for e in report.trace:
        if e.operation == "react_action":
            data = e.retrieval_details
            print(
                f"round {data['round']} | task {data['task_id']} | worker {data['worker_id']} | "
                f"{data['action']} {data['target'] or data['query'] or data['source_ids']}"
            )
    assert not report.errors and report.gap_analysis.enough_evidence, report.errors
    assert report.metrics.model_calls == 9 and report.metrics.search_queries == 3
    print(report.answer_markdown)
    print(f"Trace: {directory / (report.run_id + '.json')}")


if __name__ == "__main__":
    asyncio.run(main())
