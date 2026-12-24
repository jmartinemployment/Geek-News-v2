"""Shared helpers and exceptions for source providers."""

from datetime import datetime, timezone

import httpx
from bs4 import BeautifulSoup

_BLOCK_TAGS = frozenset(
    {
        "p",
        "div",
        "br",
        "li",
        "tr",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "blockquote",
        "section",
        "article",
        "header",
        "footer",
    }
)


class SourceFetchError(RuntimeError):
    """Raised when a source provider fails to fetch or parse a feed."""


def strip_html(text: str) -> str:
    """Strip HTML tags and normalize whitespace using BeautifulSoup."""
    if not text:
        return ""
    if "<" not in text and "&" not in text:
        return " ".join(text.split())
    soup = BeautifulSoup(text, "html.parser")
    for tag in soup.find_all(_BLOCK_TAGS):
        tag.append(" ")
    return " ".join(soup.get_text().split())


def to_utc(dt: datetime) -> datetime:
    """Ensure a datetime is timezone-aware in UTC."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def is_on_or_after(published_at: datetime | None, since: datetime | None) -> bool:
    """Return True if item should be kept given an optional lower-bound timestamp."""
    if since is None or published_at is None:
        return True
    return to_utc(published_at) >= to_utc(since)


async def fetch_response(client: httpx.AsyncClient, url: str) -> httpx.Response:
    """Perform an async HTTP GET and convert transport/status errors to SourceFetchError."""
    try:
        response = await client.get(url, follow_redirects=True)
        response.raise_for_status()
        return response
    except httpx.HTTPError as exc:
        raise SourceFetchError(f"Failed to fetch {url}: {exc}") from exc
