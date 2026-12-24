"""Hugging Face Daily Papers source provider."""

from datetime import datetime
from typing import Any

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


def _parse_iso_datetime(value: Any) -> datetime | None:
    """Parse an ISO-8601 timestamp string into a UTC-aware datetime."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return to_utc(datetime.fromisoformat(value.strip().replace("Z", "+00:00")))
    except ValueError:
        return None


def _extract_authors(raw_authors: Any) -> list[str]:
    """Extract author names from HF paper author objects."""
    if not isinstance(raw_authors, list):
        return []
    names: list[str] = []
    for author in raw_authors:
        if isinstance(author, dict) and author.get("name"):
            names.append(str(author["name"]).strip())
        elif isinstance(author, str) and author.strip():
            names.append(author.strip())
    return names


class HuggingFaceDailyPapersProvider:
    """Fetches and normalizes papers from the Hugging Face Daily Papers JSON API."""

    def __init__(self, config: SourceConfig, client: httpx.AsyncClient) -> None:
        self.config = config
        self.client = client

    async def fetch(self, since: datetime | None = None) -> list[RawItem]:
        """Fetch daily papers JSON and normalize into RawItems."""
        response = await fetch_response(self.client, self.config.url)
        try:
            payload = response.json()
        except ValueError as exc:
            raise SourceFetchError(
                f"Invalid JSON from {self.config.url}: {exc}"
            ) from exc

        if not isinstance(payload, list):
            raise SourceFetchError(
                f"Expected JSON list from {self.config.url}, got {type(payload).__name__}"
            )

        items: list[RawItem] = []
        for entry in payload:
            if not isinstance(entry, dict):
                continue

            paper = entry.get("paper") if isinstance(entry.get("paper"), dict) else {}
            paper_id = str(paper.get("id") or entry.get("id") or "").strip()

            title = strip_html(str(entry.get("title") or paper.get("title") or ""))
            if not title:
                continue

            hf_url = f"https://huggingface.co/papers/{paper_id}" if paper_id else ""
            arxiv_url = f"https://arxiv.org/abs/{paper_id}" if paper_id else ""
            raw_url = str(
                paper.get("url") or entry.get("url") or hf_url or arxiv_url
            ).strip()
            if not raw_url:
                continue

            canon_url = canonicalize_url(raw_url)
            if not canon_url:
                continue

            published_at = _parse_iso_datetime(
                entry.get("publishedAt")
                or paper.get("publishedAt")
                or entry.get("published_at")
                or paper.get("published_at")
            )
            if not is_on_or_after(published_at, since):
                continue

            summary = strip_html(
                str(entry.get("summary") or paper.get("summary") or "")
            )

            upvotes_raw = (
                paper.get("upvotes")
                if paper.get("upvotes") is not None
                else entry.get("upvotes", 0)
            )
            try:
                upvotes = int(upvotes_raw or 0)
            except (TypeError, ValueError):
                upvotes = 0

            metadata: dict[str, Any] = {"upvotes": upvotes}
            if paper_id:
                metadata["paper_id"] = paper_id
                metadata["hf_url"] = hf_url
                metadata["arxiv_url"] = arxiv_url
            if entry.get("numComments") is not None:
                metadata["num_comments"] = entry["numComments"]
            authors = _extract_authors(paper.get("authors"))
            if authors:
                metadata["authors"] = authors

            items.append(
                RawItem(
                    id=url_hash(canon_url),
                    source_name=self.config.name,
                    source_kind=self.config.kind,
                    title=title,
                    url=canon_url,
                    published_at=published_at,
                    summary=summary,
                    content="",
                    metadata=metadata,
                )
            )

        return items
