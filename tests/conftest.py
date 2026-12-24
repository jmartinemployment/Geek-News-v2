"""Shared pytest fixtures for Geek-News-v2."""

from datetime import datetime, timezone

import pytest

from geek_news.models import RawItem, SourceConfig


@pytest.fixture
def sample_source_config():
    """Return a factory creating SourceConfig instances with sensible defaults."""

    def _factory(**overrides) -> SourceConfig:
        defaults = {
            "name": "Test Source",
            "url": "https://example.com/feed.xml",
            "kind": "rss",
            "enabled": True,
        }
        defaults.update(overrides)
        return SourceConfig(**defaults)

    return _factory


@pytest.fixture
def sample_raw_item():
    """Return a factory creating RawItem instances with sensible defaults."""

    def _factory(**overrides) -> RawItem:
        defaults = {
            "id": "item-1",
            "source_name": "Test Source",
            "source_kind": "rss",
            "title": "Sample AI News",
            "url": "https://example.com/news/sample-ai",
            "published_at": datetime(2026, 12, 24, 12, 0, tzinfo=timezone.utc),
            "summary": "A sample summary.",
            "content": "",
            "metadata": {},
        }
        defaults.update(overrides)
        return RawItem(**defaults)

    return _factory
