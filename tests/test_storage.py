"""Tests for storage providers (GeekAPIStorageProvider and InMemoryStorageProvider)."""

from datetime import datetime, timedelta, timezone

import httpx
import pytest

from geek_news.models import (
    Cluster,
    LeadArticle,
    NewsBrief,
    NewspaperEdition,
    RawItem,
    RunSummary,
    ScoreResult,
)
from geek_news.storage.geek_api import GeekAPIStorageProvider, StorageError
from geek_news.storage.memory import InMemoryStorageProvider


def _make_edition(edition_date: str = "2026-12-24", headline: str = "Lead Story") -> NewspaperEdition:
    return NewspaperEdition(
        edition_date=edition_date,
        lead_article=LeadArticle(
            headline=headline,
            summary="Grounded lead summary.",
            business_value_angle="Saves 5 hours/week.",
            buildable_angle="Build with n8n + OCR.",
            source_urls=["https://example.com/lead"],
        ),
        other_news=[
            NewsBrief(
                headline="Brief 1",
                summary="Brief summary.",
                source_urls=["https://example.com/brief-1"],
                category="Automation",
            )
        ],
    )


@pytest.mark.asyncio
async def test_geek_api_storage_sends_x_api_key_header():
    seen_headers = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.update(dict(request.headers))
        return httpx.Response(200, json={"items": []})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        store = GeekAPIStorageProvider("https://api.geekatyourspot.com", "secret-key", client)
        items = await store.get_recent_items(hours=72)
        assert items == []
        assert seen_headers.get("x-api-key") == "secret-key"


@pytest.mark.asyncio
async def test_geek_api_storage_run_lifecycle_and_feeds():
    calls: list[tuple[str, str, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        body = json.loads(request.content.decode()) if request.content else {}
        calls.append((request.method, request.url.path, body))
        assert request.headers.get("x-api-key") == "secret-key"

        if request.url.path == "/api/news/runs":
            return httpx.Response(201, json={"id": "run-42"})
        return httpx.Response(200, json={"ok": True})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        store = GeekAPIStorageProvider("https://api.geekatyourspot.com/", "secret-key", client)
        run_id = await store.create_run("2026-12-24")
        assert run_id == "run-42"

        await store.record_feed_result(run_id, "OpenAI News", status="ok", items_count=5)
        summary = RunSummary(
            run_id=run_id,
            edition_date="2026-12-24",
            sources_fetched=1,
            raw_items_count=5,
            clusters_count=2,
            qualified_count=1,
            edition_published=True,
        )
        await store.complete_run(run_id, summary)
        await store.fail_run(run_id, "network timeout")

    assert [c[:2] for c in calls] == [
        ("POST", "/api/news/runs"),
        ("POST", "/api/news/v2/runs/run-42/feeds"),
        ("POST", "/api/news/runs/run-42/complete"),
        ("POST", "/api/news/runs/run-42/fail"),
    ]
    assert calls[1][2]["source_name"] == "OpenAI News"
    assert calls[2][2]["edition_published"] is True
    assert calls[3][2]["error"] == "network timeout"


@pytest.mark.asyncio
async def test_geek_api_storage_items_clusters_scores_and_editions(sample_raw_item):
    edition = _make_edition()
    item = sample_raw_item()
    cluster = Cluster(
        id="cluster-1",
        topic="AI Automation",
        items=[item],
        representative_title=item.title,
        source_urls=[item.url],
    )
    score = ScoreResult(
        cluster_id="cluster-1",
        score=8.5,
        rationale="High SMB value.",
        is_duplicate=False,
        business_relevance=9.0,
        buildability=8.0,
    )
    routes_hit: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        routes_hit.append((request.method, str(request.url)))
        path = request.url.path
        if path == "/api/news/v2/items/filter-unseen":
            return httpx.Response(200, json={"unseen_ids": [item.id]})
        if path == "/api/news/v2/items/recent":
            return httpx.Response(200, json={"items": [item.model_dump(mode="json")]})
        if path == "/api/news/clusters":
            if request.method == "GET":
                return httpx.Response(200, json={"clusters": [cluster.model_dump(mode="json")]})
            return httpx.Response(204)
        if path == "/api/news/scores":
            if request.method == "GET":
                return httpx.Response(200, json={"scores": [score.model_dump(mode="json")]})
            return httpx.Response(204)
        if path == "/api/news/editions/recent":
            return httpx.Response(200, json={"editions": [edition.model_dump(mode="json")]})
        if path == "/api/news/editions/latest":
            return httpx.Response(200, json=edition.model_dump(mode="json"))
        if path == "/api/news/runs/run-1":
            return httpx.Response(
                200,
                json={
                    "id": "run-1",
                    "started_at": "2026-12-24T00:00:00Z",
                    "status": "completed",
                    "feeds_read": 3,
                    "items_seen": 10,
                    "verified": 2,
                    "handed_off": 1,
                },
            )
        return httpx.Response(200, json={"ok": True})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        store = GeekAPIStorageProvider("https://api.geekatyourspot.com", "secret-key", client)

        unseen = await store.filter_unseen_items([item])
        assert len(unseen) == 1
        assert unseen[0].id == item.id

        await store.save_items([item], run_id="run-1")
        recent_items = await store.get_recent_items(hours=48)
        assert len(recent_items) == 1
        assert recent_items[0].url == item.url

        await store.save_clusters([cluster], run_id="run-1")
        loaded_clusters = await store.get_clusters(run_id="run-1")
        assert len(loaded_clusters) == 1
        assert loaded_clusters[0].id == "cluster-1"

        await store.save_scores([score], run_id="run-1")
        loaded_scores = await store.get_scores(run_id="run-1")
        assert len(loaded_scores) == 1
        assert loaded_scores[0].cluster_id == "cluster-1"

        await store.save_edition(edition, run_id="run-1")

        recent_editions = await store.get_recent_editions(limit=5)
        assert len(recent_editions) == 1
        assert recent_editions[0].edition_date == "2026-12-24"

        latest = await store.get_latest_edition()
        assert latest is not None
        assert latest.lead_article.headline == "Lead Story"

        run = await store.get_run("run-1")
        assert run is not None
        assert run.run_id == "run-1"
        assert run.edition_date == "2026-12-24"
        assert run.edition_published is True

    assert ("POST", "https://api.geekatyourspot.com/api/news/v2/items") in routes_hit
    assert ("POST", "https://api.geekatyourspot.com/api/news/v2/items/filter-unseen") in routes_hit
    assert ("GET", "https://api.geekatyourspot.com/api/news/v2/items/recent?hours=48") in routes_hit
    assert ("GET", "https://api.geekatyourspot.com/api/news/clusters?run_id=run-1") in routes_hit
    assert ("GET", "https://api.geekatyourspot.com/api/news/scores?run_id=run-1") in routes_hit
    assert ("GET", "https://api.geekatyourspot.com/api/news/editions/recent?limit=5") in routes_hit
    assert ("GET", "https://api.geekatyourspot.com/api/news/runs/run-1") in routes_hit


@pytest.mark.asyncio
async def test_geek_api_storage_latest_edition_returns_none_on_404():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"detail": "not found"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        store = GeekAPIStorageProvider("https://api.geekatyourspot.com", "secret-key", client)
        assert await store.get_latest_edition() is None


@pytest.mark.asyncio
async def test_geek_api_storage_raises_storage_error_on_500():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="Internal Server Error")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        store = GeekAPIStorageProvider("https://api.geekatyourspot.com", "secret-key", client)
        with pytest.raises(StorageError):
            await store.get_recent_items(hours=72)


@pytest.mark.asyncio
async def test_in_memory_storage_round_trips(sample_raw_item):
    store = InMemoryStorageProvider()
    now = datetime.now(timezone.utc)

    old_item = sample_raw_item(
        id="item-old",
        url="https://example.com/old",
        published_at=now - timedelta(hours=100),
    )
    fresh_item = sample_raw_item(
        id="item-fresh",
        url="https://example.com/fresh",
        published_at=now - timedelta(hours=2),
    )

    assert await store.filter_unseen_items([old_item, fresh_item]) == [old_item, fresh_item]
    await store.save_items([old_item])
    assert await store.filter_unseen_items([old_item, fresh_item]) == [fresh_item]

    await store.save_items([fresh_item])
    recent = await store.get_recent_items(hours=72)
    assert [i.id for i in recent] == ["item-fresh"]

    cluster = Cluster(
        id="c1",
        topic="Agents",
        items=[fresh_item],
        representative_title=fresh_item.title,
        source_urls=[fresh_item.url],
    )
    score = ScoreResult(cluster_id="c1", score=9.0, rationale="Great")
    await store.save_clusters([cluster])
    await store.save_scores([score])
    assert len(store.clusters) == 1
    assert len(store.scores) == 1

    assert await store.get_latest_edition() is None
    ed1 = _make_edition("2026-12-23", "Yesterday Lead")
    ed2 = _make_edition("2026-12-24", "Today Lead")
    await store.save_edition(ed1)
    await store.save_edition(ed2)

    latest = await store.get_latest_edition()
    assert latest is not None
    assert latest.edition_date == "2026-12-24"
    assert [e.edition_date for e in await store.get_recent_editions(limit=2)] == [
        "2026-12-24",
        "2026-12-23",
    ]
