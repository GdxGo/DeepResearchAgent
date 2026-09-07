"""Search-provider abstraction and the initial Tavily implementation."""

from typing import Protocol

import httpx

from deep_research_agent.models import SourceRecord


class SearchProvider(Protocol):
    """Provider-neutral web search contract."""

    async def search(self, query: str, *, max_results: int) -> list[SourceRecord]: ...


class TavilySearchProvider:
    """Small HTTP adapter that avoids coupling orchestration to a vendor SDK."""

    endpoint = "https://api.tavily.com/search"

    def __init__(self, *, api_key: str, timeout_seconds: float = 25.0) -> None:
        self._api_key = api_key
        self._timeout_seconds = timeout_seconds

    async def search(self, query: str, *, max_results: int) -> list[SourceRecord]:
        payload = {
            "api_key": self._api_key,
            "query": query,
            "search_depth": "advanced",
            "include_answer": False,
            "include_raw_content": False,
            "max_results": max_results,
        }
        async with httpx.AsyncClient(timeout=self._timeout_seconds) as client:
            response = await client.post(self.endpoint, json=payload)
            response.raise_for_status()
            data = response.json()

        records: list[SourceRecord] = []
        for result in data.get("results", []):
            if not result.get("url") or not result.get("title"):
                continue
            records.append(
                SourceRecord(
                    title=result["title"],
                    url=result["url"],
                    snippet=result.get("content", ""),
                    published_at=result.get("published_date"),
                    relevance_score=result.get("score"),
                )
            )
        return records
