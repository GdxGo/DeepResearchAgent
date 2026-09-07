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
