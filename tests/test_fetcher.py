import pytest

from deep_research_agent.fetcher import UnsafeUrlError, _validate_public_url


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/admin",
        "http://localhost/internal",
        "http://169.254.169.254/latest/meta-data",
        "file:///etc/passwd",
    ],
)
async def test_private_or_non_http_urls_are_blocked(url):
    with pytest.raises(UnsafeUrlError):
        await _validate_public_url(url)


async def test_redirect_is_checked_and_byte_limit_keeps_partial_last_chunk(monkeypatch):
    import httpx

    from deep_research_agent import fetcher
    from deep_research_agent.fetcher import SafePageFetcher

    requested = []

    def respond(request):
        requested.append(str(request.url))
        if request.url.path == "/redirect":
            return httpx.Response(302, headers={"location": "http://127.0.0.1/secret"})
        return httpx.Response(200, headers={"content-type": "text/plain"}, content=b"abcdef")

    client = httpx.AsyncClient
    monkeypatch.setattr(
        fetcher.httpx,
        "AsyncClient",
        lambda **kw: client(transport=httpx.MockTransport(respond), **kw),
    )
    monkeypatch.setattr(
        fetcher,
        "_resolve_addresses",
        lambda host, port: {"127.0.0.1" if host == "127.0.0.1" else "1.1.1.1"},
    )
    adapter = SafePageFetcher(max_bytes=4)
    page = await adapter.fetch_page("https://example.com/text")
    assert page.text == "abcd" and page.truncated_by == ["bytes"]
    with pytest.raises(UnsafeUrlError):
        await adapter.fetch_page("https://example.com/redirect")
    assert requested == ["https://example.com/text", "https://example.com/redirect"]
