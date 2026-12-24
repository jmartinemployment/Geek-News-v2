"""RSS and Atom feed source provider."""

import calendar
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any

import feedparser
import httpx

from geek_news.models import RawItem, SourceConfig
from geek_news.sources._common import (
    SourceFetchError,
    fetch_response,
    is_on_or_after,
    strip_html,
    to_utc,
)
from geek_news.sources.url_utils import canonicalize_url, url_hash


def _parse_entry_datetime(entry: Any) -> datetime | None:
    """Extract a UTC-aware publication datetime from a feedparser entry."""
    struct = entry.get("published_parsed") or entry.get("updated_parsed")
    if struct is not None:
        try:
            return datetime.fromtimestamp(calendar.timegm(struct), tz=timezone.utc)
        except (TypeError, ValueError, OverflowError):
            pass

    raw_date = entry.get("published") or entry.get("updated")
    if isinstance(raw_date, str) and raw_date.strip():
        text = raw_date.strip()
        try:
            return to_utc(parsedate_to_datetime(text))
        except (TypeError, ValueError):
            pass
        try:
            return to_utc(datetime.fromisoformat(text.replace("Z", "+00:00")))
        except ValueError:
            pass

    return None


def _extract_entry_link(entry: Any) -> str:
    """Extract the primary URL from a feedparser entry."""
    link = entry.get("link")
    if isinstance(link, str) and link.strip():
        return link.strip()

    links = entry.get("links") or []
    for candidate in links:
        if isinstance(candidate, dict) and candidate.get("rel") == "alternate":
            href = candidate.get("href")
            if isinstance(href, str) and href.strip():
                return href.strip()
    for candidate in links:
        if isinstance(candidate, dict):
            href = candidate.get("href")
            if isinstance(href, str) and href.strip():
                return href.strip()
    return ""


class RssAtomSourceProvider:
    """Fetches and normalizes RSS or Atom feed entries into RawItems."""

    def __init__(self, config: SourceConfig, client: httpx.AsyncClient) -> None:
        self.config = config
        self.client = client

    async def fetch(self, since: datetime | None = None) -> list[RawItem]:
        """Fetch feed entries, strip HTML, and filter by optional lower-bound datetime."""
        response = await fetch_response(self.client, self.config.url)
        parsed = feedparser.parse(response.text)

        if (parsed.bozo or not parsed.get("version")) and not parsed.entries:
            detail = parsed.get("bozo_exception") or "not a valid RSS/Atom feed"
            raise SourceFetchError(
                f"Failed to parse feed {self.config.url}: {detail}"
            )

        items: list[RawItem] = []
        for entry in parsed.entries:
            raw_link = _extract_entry_link(entry)
            if not raw_link:
                continue

            canon_url = canonicalize_url(raw_link)
            if not canon_url:
                continue

            published_at = _parse_entry_datetime(entry)
            if not is_on_or_after(published_at, since):
                continue

            title = strip_html(str(entry.get("title") or ""))
            if not title:
                continue

            summary_raw = entry.get("summary") or entry.get("description") or ""
            summary = strip_html(str(summary_raw))

            content_blocks = entry.get("content") or []
            content = strip_html(
                " ".join(
                    str(block.get("value", ""))
                    for block in content_blocks
                    if isinstance(block, dict)
                )
            )

            metadata: dict[str, Any] = {}
            if raw_link != canon_url:
                metadata["raw_url"] = raw_link
            author = entry.get("author")
            if isinstance(author, str) and author.strip():
                metadata["author"] = author.strip()
            tags = [
                str(tag["term"]).strip()
                for tag in (entry.get("tags") or [])
                if isinstance(tag, dict) and tag.get("term")
            ]
            if tags:
                metadata["tags"] = tags

            items.append(
                RawItem(
                    id=url_hash(canon_url),
                    source_name=self.config.name,
                    source_kind=self.config.kind,
                    title=title,
                    url=canon_url,
                    published_at=published_at,
                    summary=summary,
                    content=content,
                    metadata=metadata,
                )
            )

        return items
