"""Conservative public-web page fetcher with basic SSRF protection."""

import asyncio
import ipaddress
import socket
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup


class UnsafeUrlError(ValueError):
    """Raised when a URL may reach a local or private network."""


class SafePageFetcher:
    """Fetch public HTML pages while rejecting private-network destinations."""

    def __init__(
        self,
        *,
        timeout_seconds: float = 25.0,
        max_characters: int = 16_000,
        max_bytes: int = 2_000_000,
    ) -> None:
        self._timeout_seconds = timeout_seconds
        self._max_characters = max_characters
        self._max_bytes = max_bytes

    async def fetch_text(self, url: str) -> str:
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
                    content_type = response.headers.get("content-type", "")
                    if "text/html" not in content_type and "text/plain" not in content_type:
                        return ""

                    chunks: list[bytes] = []
                    total = 0
                    async for chunk in response.aiter_bytes():
                        total += len(chunk)
                        if total > self._max_bytes:
                            break
                        chunks.append(chunk)
                    raw = b"".join(chunks).decode(response.encoding or "utf-8", errors="replace")
                    return _extract_readable_text(raw, self._max_characters)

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
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg", "nav", "footer"]):
        tag.decompose()
    text = "\n".join(line.strip() for line in soup.get_text("\n").splitlines() if line.strip())
    return text[:max_characters]
