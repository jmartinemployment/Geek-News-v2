"""Tests for source providers, URL utilities, and keyword filtering."""

from datetime import datetime, timezone

import httpx
import pytest

from geek_news.sources.filter import passes_keyword_filter
from geek_news.sources.hf_papers import HuggingFaceDailyPapersProvider
from geek_news.sources.rss import RssAtomSourceProvider
from geek_news.sources.url_utils import canonicalize_url, url_hash


def test_canonicalize_strips_utm_and_trailing_slash():
    a = canonicalize_url(
        "https://techcrunch.com/2026/12/24/ai-tool/?utm_source=rss&fbclid=123"
    )
    b = canonicalize_url("https://techcrunch.com/2026/12/24/ai-tool")
    assert a == b
    assert url_hash(a) == url_hash(b)


def test_canonicalize_preserves_meaningful_params_and_normalizes_host():
    a = canonicalize_url(
        "HTTPS://Example.COM:443/article/?b=2&utm_medium=email&a=1#comments"
    )
    b = canonicalize_url("https://example.com/article?a=1&b=2")
    assert a == "https://example.com/article?a=1&b=2"
    assert a == b
    assert url_hash(a) == url_hash(b)


def test_keyword_filter_excludes_banned_voice_tools(sample_raw_item):
    item = sample_raw_item(title="Build with Retell AI voice agents")
    assert (
        passes_keyword_filter(
            item, include=[], exclude=["retell ai", "vapi", "bland ai"]
        )
        is False
    )


def test_keyword_filter_include_and_exclude_precedence(sample_raw_item):
    matching = sample_raw_item(
        title="OpenAI releases new agent SDK",
        summary="Developers can build deterministic workflows.",
    )
    non_matching = sample_raw_item(
        title="Quarterly earnings report",
        summary="Hardware revenue rose 10%.",
    )
    excluded_even_if_included = sample_raw_item(
        title="New Vapi agent workflow",
        summary="Uses voice agents.",
    )

    assert passes_keyword_filter(matching, include=["agent"], exclude=["vapi"]) is True
    assert (
        passes_keyword_filter(non_matching, include=["agent"], exclude=["vapi"])
        is False
    )
    assert (
        passes_keyword_filter(
            excluded_even_if_included, include=["agent"], exclude=["vapi"]
        )
        is False
    )


@pytest.mark.asyncio
async def test_rss_provider_raises_source_fetch_error_on_http_500(
    sample_source_config,
):
    transport = httpx.MockTransport(lambda req: httpx.Response(500))
    async with httpx.AsyncClient(transport=transport) as client:
        provider = RssAtomSourceProvider(sample_source_config(), client)
        with pytest.raises(RuntimeError):
            await provider.fetch(since=None)


@pytest.mark.asyncio
async def test_rss_provider_parses_rss_and_strips_html(sample_source_config):
    rss_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0">
      <channel>
        <title>AI Feed</title>
        <item>
          <title>New Open-Source OCR Pipeline</title>
          <link>https://example.com/posts/ocr/?utm_source=rss</link>
          <pubDate>Thu, 24 Dec 2026 10:00:00 GMT</pubDate>
          <description><![CDATA[<p>Save <b>hours</b> on invoice <a href="https://example.com">parsing</a>.</p>]]></description>
        </item>
        <item>
          <title>Older Post</title>
          <link>https://example.com/posts/older/</link>
          <pubDate>Mon, 21 Dec 2026 10:00:00 GMT</pubDate>
          <description>Old news.</description>
        </item>
      </channel>
    </rss>"""
    transport = httpx.MockTransport(lambda req: httpx.Response(200, text=rss_xml))
    async with httpx.AsyncClient(transport=transport) as client:
        provider = RssAtomSourceProvider(
            sample_source_config(name="AI Feed", kind="rss"), client
        )
        items = await provider.fetch(
            since=datetime(2026, 12, 23, 0, 0, tzinfo=timezone.utc)
        )

    assert len(items) == 1
    item = items[0]
    assert item.title == "New Open-Source OCR Pipeline"
    assert item.url == "https://example.com/posts/ocr"
    assert item.id == url_hash("https://example.com/posts/ocr")
    assert item.source_name == "AI Feed"
    assert item.source_kind == "rss"
    assert item.published_at == datetime(2026, 12, 24, 10, 0, tzinfo=timezone.utc)
    assert "<p>" not in item.summary
    assert "<b>" not in item.summary
    assert "Save hours on invoice parsing." in item.summary


@pytest.mark.asyncio
async def test_rss_provider_parses_atom_feed(sample_source_config):
    atom_xml = """<?xml version="1.0" encoding="utf-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <title>Research Atom</title>
      <entry>
        <title>Structured Extraction Benchmark</title>
        <link rel="alternate" href="https://research.example.org/paper-1/" />
        <updated>2026-12-24T08:30:00Z</updated>
        <summary type="html">&lt;div&gt;Benchmarking &lt;em&gt;local&lt;/em&gt; models.&lt;/div&gt;</summary>
      </entry>
    </feed>"""
    transport = httpx.MockTransport(lambda req: httpx.Response(200, text=atom_xml))
    async with httpx.AsyncClient(transport=transport) as client:
        provider = RssAtomSourceProvider(
            sample_source_config(name="Research Atom"), client
        )
        items = await provider.fetch(since=None)

    assert len(items) == 1
    assert items[0].title == "Structured Extraction Benchmark"
    assert items[0].url == "https://research.example.org/paper-1"
    assert items[0].summary == "Benchmarking local models."
    assert items[0].published_at == datetime(2026, 12, 24, 8, 30, tzinfo=timezone.utc)


@pytest.mark.asyncio
async def test_hf_daily_papers_provider_extracts_papers(sample_source_config):
    payload = [
        {
            "title": "Small Vision-Language Models for Document Parsing",
            "summary": "We introduce a compact 2B VLM for invoice extraction.",
            "publishedAt": "2026-12-24T09:15:00.000Z",
            "numComments": 4,
            "paper": {
                "id": "2612.04242",
                "title": "Small Vision-Language Models for Document Parsing",
                "summary": "We introduce a compact 2B VLM for invoice extraction.",
                "publishedAt": "2026-12-24T09:15:00.000Z",
                "upvotes": 87,
                "authors": [{"name": "Jane Doe"}],
            },
        },
        {
            "title": "Yesterday Paper",
            "summary": "Older paper.",
            "publishedAt": "2026-12-22T09:15:00.000Z",
            "paper": {
                "id": "2612.00001",
                "upvotes": 12,
            },
        },
    ]
    transport = httpx.MockTransport(lambda req: httpx.Response(200, json=payload))
    config = sample_source_config(
        name="HF Daily Papers",
        url="https://huggingface.co/api/daily_papers",
        kind="hf_daily_papers",
    )
    async with httpx.AsyncClient(transport=transport) as client:
        provider = HuggingFaceDailyPapersProvider(config, client)
        items = await provider.fetch(
            since=datetime(2026, 12, 23, 0, 0, tzinfo=timezone.utc)
        )

    assert len(items) == 1
    item = items[0]
    assert item.title == "Small Vision-Language Models for Document Parsing"
    assert item.summary == "We introduce a compact 2B VLM for invoice extraction."
    assert item.source_name == "HF Daily Papers"
    assert item.source_kind == "hf_daily_papers"
    assert item.published_at == datetime(2026, 12, 24, 9, 15, tzinfo=timezone.utc)
    assert item.url in {
        "https://huggingface.co/papers/2612.04242",
        "https://arxiv.org/abs/2612.04242",
    }
    assert item.metadata["upvotes"] == 87
    assert item.metadata["arxiv_url"] == "https://arxiv.org/abs/2612.04242"
    assert item.metadata["hf_url"] == "https://huggingface.co/papers/2612.04242"


@pytest.mark.asyncio
async def test_hf_daily_papers_provider_raises_on_http_error(sample_source_config):
    transport = httpx.MockTransport(lambda req: httpx.Response(503))
    config = sample_source_config(
        name="HF Daily Papers",
        url="https://huggingface.co/api/daily_papers",
        kind="hf_daily_papers",
    )
    async with httpx.AsyncClient(transport=transport) as client:
        provider = HuggingFaceDailyPapersProvider(config, client)
        with pytest.raises(RuntimeError):
            await provider.fetch(since=None)


@pytest.mark.asyncio
async def test_rss_provider_raises_on_malformed_empty_feed(sample_source_config):
    transport = httpx.MockTransport(
        lambda req: httpx.Response(200, text="<html><body>Not a feed</body></html>")
    )
    async with httpx.AsyncClient(transport=transport) as client:
        provider = RssAtomSourceProvider(sample_source_config(), client)
        with pytest.raises(RuntimeError):
            await provider.fetch(since=None)


@pytest.mark.asyncio
async def test_hf_daily_papers_provider_raises_on_invalid_json(sample_source_config):
    transport = httpx.MockTransport(lambda req: httpx.Response(200, text="not-json"))
    config = sample_source_config(
        name="HF Daily Papers",
        url="https://huggingface.co/api/daily_papers",
        kind="hf_daily_papers",
    )
    async with httpx.AsyncClient(transport=transport) as client:
        provider = HuggingFaceDailyPapersProvider(config, client)
        with pytest.raises(RuntimeError):
            await provider.fetch(since=None)


def test_canonicalize_handles_empty_string():
    assert canonicalize_url("   ") == ""
