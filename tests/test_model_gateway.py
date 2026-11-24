import json
from functools import partial

import httpx
import pytest
from langchain_openai import ChatOpenAI

from deep_research_agent import model_gateway
from deep_research_agent.model_gateway import OpenAICompatibleResearchModel
from deep_research_agent.models import GapAnalysis, ResearchPlan


@pytest.mark.parametrize(
    ("base_url", "name", "expected"),
    [
        ("https://api.openai.com/v1", "gpt-4.1-mini", {}),
        (
            "https://api.deepseek.com",
            "deepseek-flash",
            {"reasoning_effort": "none", "thinking": {"type": "disabled"}},
        ),
    ],
)
async def test_report_request_only_sends_deepseek_options_to_deepseek(
    monkeypatch, base_url, name, expected
):
    options = []

    def capture(request):
        payload = json.loads(request.content)
        options.append(
            {key: payload[key] for key in ("thinking", "reasoning_effort") if key in payload}
        )
        return httpx.Response(
            200,
            request=request,
            json={
                "id": "fixture",
                "object": "chat.completion",
                "created": 0,
                "model": name,
                "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "Fixture report"},
                    }
                ],
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(capture)) as client:
        monkeypatch.setattr(
            model_gateway, "ChatOpenAI", partial(ChatOpenAI, http_async_client=client)
        )
        model = OpenAICompatibleResearchModel(api_key="fixture", model=name, base_url=base_url)
        result = await model.write_report(
            "How does the fixture work?",
            ResearchPlan(objective="Test report", subquestions=["How does the fixture work?"]),
            [],
            GapAnalysis(enough_evidence=True, coverage_score=1),
        )

    assert result.output == "Fixture report"
    assert options == [expected]
