"""Conservative public-web page fetcher with basic SSRF protection."""

import asyncio
import ipaddress
import socket
from urllib.parse import urljoin, urlparse

import httpx

from deep_research_agent.snapshots import Page, normalize


class UnsafeUrlError(ValueError):
    """Raised when a URL may reach a local or private network."""


class SafePageFetcher:
    """Fetch public HTML pages while rejecting private-network destinations."""

    def __init__(
        self,
        *,
        timeout_seconds: float = 25.0,
        max_characters: int = 120_000,
        max_bytes: int = 2_000_000,
    ) -> None:
        self._timeout_seconds = timeout_seconds
        self._max_characters = max_characters
        self._max_bytes = max_bytes

    async def fetch_text(self, url: str) -> str:
        return (await self.fetch_page(url)).text

    async def fetch_page(self, url: str) -> Page:
        current_url = url
        async with httpx.AsyncClient(timeout=self._timeout_seconds) as client:
            for _ in range(4):
                await _validate_public_url(current_url)
                async with client.stream(
                    "GET",
                    current_url,
                    follow_redirects=False,
                    headers={"User-Agent": "DeepResearchAgent/0.1"},
                ) as response:
                    if response.is_redirect:
                        location = response.headers.get("location")
                        if not location:
                            raise httpx.HTTPError("Redirect response did not include a location")
                        current_url = urljoin(current_url, location)
                        continue

                    response.raise_for_status()
                    content_type = response.headers.get("content-type", "").lower()
                    if "text/html" not in content_type and "text/plain" not in content_type:
                        return Page(text="", status="unsupported")

                    chunks: list[bytes] = []
                    total = 0
                    async for chunk in response.aiter_bytes():
                        chunks.append(chunk[: self._max_bytes - total])
                        total += len(chunk)
                        if total > self._max_bytes:
                            break
                    raw = b"".join(chunks).decode(response.encoding or "utf-8", errors="replace")
                    page = await asyncio.to_thread(normalize, raw, html="text/html" in content_type)
                    if total > self._max_bytes:
                        page.truncated_by.append("bytes")
                    return page.limit(self._max_characters)

        raise httpx.TooManyRedirects("Too many redirects", request=None)


async def _validate_public_url(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise UnsafeUrlError("Only absolute HTTP(S) URLs are allowed")
    if parsed.username or parsed.password:
        raise UnsafeUrlError("Credential-bearing URLs are not allowed")

    addresses = await asyncio.to_thread(_resolve_addresses, parsed.hostname, parsed.port)
    if not addresses:
        raise UnsafeUrlError("Host did not resolve")
    for address in addresses:
        ip = ipaddress.ip_address(address)
        if not ip.is_global:
            raise UnsafeUrlError(f"Non-public destination blocked: {address}")


def _resolve_addresses(hostname: str, port: int | None) -> set[str]:
    return {
        entry[4][0] for entry in socket.getaddrinfo(hostname, port or 443, type=socket.SOCK_STREAM)
    }


def _extract_readable_text(html: str, max_characters: int) -> str:
    return normalize(html).text[:max_characters]
