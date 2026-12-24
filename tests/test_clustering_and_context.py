"""Tests for TF-IDF pre-clustering and DOM-based two-stage context fetcher."""

import httpx
import pytest

from geek_news.models import Cluster
from geek_news.pipeline.clustering import groups_to_clusters, precluster_items
from geek_news.pipeline.context_fetcher import ArticleContextFetcher


def test_precluster_groups_similar_titles(sample_raw_item):
    a = sample_raw_item(
        id="a",
        title="OpenAI launches Operator workflow agents for businesses",
    )
    b = sample_raw_item(
        id="b",
        title="OpenAI Operator agent workflow launch for enterprise",
    )
    c = sample_raw_item(
        id="c",
        title="Nvidia releases new CUDA 13 compiler",
    )
    groups = precluster_items([a, b, c])
    assert any(len(g) == 2 and {item.id for item in g} == {"a", "b"} for g in groups)
    assert any(len(g) == 1 and g[0].id == "c" for g in groups)


def test_precluster_empty_and_single_item(sample_raw_item):
    assert precluster_items([]) == []
    single = sample_raw_item(id="only", title="Single story headline")
    assert precluster_items([single]) == [[single]]


def test_precluster_handles_stop_words_only_or_empty_titles(sample_raw_item):
    a = sample_raw_item(id="a", title="")
    b = sample_raw_item(id="b", title="the and or")
    groups = precluster_items([a, b])
    assert len(groups) == 2
    assert all(len(g) == 1 for g in groups)


def test_precluster_respects_high_threshold(sample_raw_item):
    a = sample_raw_item(
        id="a",
        title="OpenAI launches Operator workflow agents for businesses",
    )
    b = sample_raw_item(
        id="b",
        title="OpenAI Operator agent workflow launch for enterprise",
    )
    groups = precluster_items([a, b], similarity_threshold=0.95)
    assert len(groups) == 2


@pytest.mark.asyncio
async def test_context_fetcher_falls_back_to_rss_on_403(sample_raw_item):
    item = sample_raw_item(summary="RSS fallback summary.")
    transport = httpx.MockTransport(lambda req: httpx.Response(403))
    async with httpx.AsyncClient(transport=transport) as client:
        fetcher = ArticleContextFetcher(client)
        text, used_fallback = await fetcher.fetch_text(item)
        assert used_fallback is True
        assert text == "RSS fallback summary."


@pytest.mark.asyncio
async def test_context_fetcher_falls_back_on_network_error(sample_raw_item):
    item = sample_raw_item(
        summary="",
        content="RSS full content fallback.",
    )

    def raise_error(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    transport = httpx.MockTransport(raise_error)
    async with httpx.AsyncClient(transport=transport) as client:
        fetcher = ArticleContextFetcher(client)
        text, used_fallback = await fetcher.fetch_text(item)
        assert used_fallback is True
        assert text == "RSS full content fallback."


@pytest.mark.asyncio
async def test_context_fetcher_extracts_article_html_via_dom(sample_raw_item):
    html = """
    <html>
      <head>
        <title>Example Article</title>
        <style>.hidden { display: none; }</style>
        <script>console.log("tracking script noise");</script>
      </head>
      <body>
        <header><nav>Home | News | Pricing | Sign In</nav></header>
        <aside>Related links you should ignore</aside>
        <article>
          <h1>AI Agents Hit Production</h1>
          <p>First paragraph describing the new agent runtime architecture.</p>
          <p>Second paragraph detailing benchmark latency and cost reductions.</p>
        </article>
        <footer>Copyright 2026 Example Media</footer>
      </body>
    </html>
    """
    item = sample_raw_item(
        url="https://example.com/articles/ai-agents",
        summary="Short RSS teaser.",
    )
    transport = httpx.MockTransport(
        lambda req: httpx.Response(
            200,
            headers={"content-type": "text/html; charset=utf-8"},
            text=html,
        )
    )
    async with httpx.AsyncClient(transport=transport) as client:
        fetcher = ArticleContextFetcher(client)
        text, used_fallback = await fetcher.fetch_text(item)

    assert used_fallback is False
    assert "First paragraph describing the new agent runtime architecture." in text
    assert "Second paragraph detailing benchmark latency and cost reductions." in text
    assert "tracking script noise" not in text
    assert ".hidden" not in text
    assert "Home | News | Pricing | Sign In" not in text
    assert "Copyright 2026 Example Media" not in text


@pytest.mark.asyncio
async def test_context_fetcher_falls_back_when_html_has_no_extractable_text(
    sample_raw_item,
):
    html = "<html><head><script>initApp();</script></head><body></body></html>"
    item = sample_raw_item(summary="Fallback when JS shell has no text.")
    transport = httpx.MockTransport(
        lambda req: httpx.Response(
            200,
            headers={"content-type": "text/html"},
            text=html,
        )
    )
    async with httpx.AsyncClient(transport=transport) as client:
        fetcher = ArticleContextFetcher(client)
        text, used_fallback = await fetcher.fetch_text(item)

    assert used_fallback is True
    assert text == "Fallback when JS shell has no text."


def test_groups_to_clusters_builds_cluster_models(sample_raw_item):
    a = sample_raw_item(
        id="a",
        title="OpenAI launches Operator workflow agents for businesses",
        url="https://example.com/a",
    )
    b = sample_raw_item(
        id="b",
        title="OpenAI Operator agent workflow launch for enterprise",
        url="https://example.com/b",
    )
    clusters = groups_to_clusters(precluster_items([a, b]))
    assert len(clusters) == 1
    cluster = clusters[0]
    assert isinstance(cluster, Cluster)
    assert cluster.representative_title == a.title
    assert cluster.source_urls == ["https://example.com/a", "https://example.com/b"]
    assert len(cluster.items) == 2


@pytest.mark.asyncio
async def test_context_fetcher_falls_back_on_non_text_content_type(sample_raw_item):
    item = sample_raw_item(
        url="https://example.com/paper.pdf",
        summary="PDF paper abstract.",
    )
    transport = httpx.MockTransport(
        lambda req: httpx.Response(
            200,
            headers={"content-type": "application/pdf"},
            content=b"%PDF-1.4 fake",
        )
    )
    async with httpx.AsyncClient(transport=transport) as client:
        fetcher = ArticleContextFetcher(client)
        text, used_fallback = await fetcher.fetch_text(item)

    assert used_fallback is True
    assert text == "PDF paper abstract."
