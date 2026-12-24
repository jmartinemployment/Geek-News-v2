"""Tests for FileDeliveryProvider, PipelineRunner, and async Protocol alignment."""

from datetime import datetime, timezone
from pathlib import Path

import httpx
import pytest

from geek_news.delivery.file_delivery import FileDeliveryProvider
from geek_news.llm.gemini import GeminiLLMProvider
from geek_news.models import (
    Cluster,
    LeadArticle,
    NewsBrief,
    NewspaperEdition,
    RawItem,
    ScoreResult,
    SourceConfig,
)
from geek_news.pipeline.context_fetcher import ArticleContextFetcher
from geek_news.pipeline.runner import PipelineRunner
from geek_news.protocols import (
    DeliveryProvider,
    LLMProvider,
    SourceProvider,
    StorageProvider,
)
from geek_news.sources.hf_papers import HuggingFaceDailyPapersProvider
from geek_news.sources.rss import RssAtomSourceProvider
from geek_news.storage.geek_api import GeekAPIStorageProvider
from geek_news.storage.memory import InMemoryStorageProvider


class _FakeSource:
    def __init__(
        self,
        name: str,
        items: list[RawItem] | None = None,
        error: Exception | None = None,
        enabled: bool = True,
    ) -> None:
        self.config = SourceConfig(
            name=name, url=f"https://example.com/{name}.xml", kind="rss", enabled=enabled
        )
        self._items = items or []
        self._error = error

    async def fetch(self, since: datetime | None = None) -> list[RawItem]:
        if self._error is not None:
            raise self._error
        return list(self._items)


class _FakeLLM:
    def __init__(
        self,
        scores: list[float] | None = None,
        rehash_flags: list[tuple[bool, bool]] | None = None,
        raise_on_score: Exception | None = None,
    ) -> None:
        self._scores = list(scores or [8.5])
        self._rehash_flags = list(rehash_flags or [])
        self._raise_on_score = raise_on_score
        self.synthesized_calls: list[dict] = []

    async def refine_clusters(
        self,
        candidate_groups: list[list[RawItem]],
        recent_editions: list[NewspaperEdition],
    ) -> list[Cluster]:
        clusters: list[Cluster] = []
        for idx, group in enumerate(candidate_groups):
            clusters.append(
                Cluster(
                    id=f"cluster-{idx + 1}",
                    topic=group[0].title,
                    items=list(group),
                    representative_title=group[0].title,
                    source_urls=[item.url for item in group],
                )
            )
        return clusters

    async def score_cluster(
        self,
        cluster: Cluster,
        recent_editions: list[NewspaperEdition],
    ) -> ScoreResult:
        if self._raise_on_score is not None:
            raise self._raise_on_score
        idx = int(cluster.id.split("-")[-1]) - 1
        score_val = self._scores[idx] if idx < len(self._scores) else 5.0
        is_rehash, has_update = (
            self._rehash_flags[idx] if idx < len(self._rehash_flags) else (False, False)
        )
        return ScoreResult(
            cluster_id=cluster.id,
            score=score_val,
            rationale="test score",
            is_duplicate=is_rehash and not has_update,
            is_rehash=is_rehash,
            has_material_update=has_update,
            business_relevance=score_val,
            buildability=score_val,
        )

    async def synthesize_edition(
        self,
        edition_date: str,
        lead_cluster: Cluster,
        supporting_clusters: list[Cluster],
        retrieved_texts: dict[str, str],
    ) -> NewspaperEdition:
        self.synthesized_calls.append(
            {
                "edition_date": edition_date,
                "lead_cluster": lead_cluster,
                "supporting_clusters": supporting_clusters,
                "retrieved_texts": retrieved_texts,
            }
        )
        return NewspaperEdition(
            edition_date=edition_date,
            lead_article=LeadArticle(
                headline=f"Lead: {lead_cluster.representative_title}",
                summary="Lead summary.",
                business_value_angle="Saves SMB ops time.",
                buildable_angle="Build with n8n + webhook.",
                source_urls=lead_cluster.source_urls,
            ),
            other_news=[
                NewsBrief(
                    headline=f"Brief: {c.representative_title}",
                    summary="Brief summary.",
                    source_urls=c.source_urls,
                    category="Automation",
                )
                for c in supporting_clusters
            ],
        )


@pytest.fixture
def sample_edition():
    def _make(date: str = "2026-12-24", headline: str = "Headline") -> NewspaperEdition:
        return NewspaperEdition(
            edition_date=date,
            lead_article=LeadArticle(
                headline=headline,
                summary="Summary text",
                business_value_angle="Business value",
                buildable_angle="Buildable angle",
                source_urls=["https://example.com/lead"],
            ),
            other_news=[
                NewsBrief(
                    headline="Secondary Brief",
                    summary="Brief summary",
                    source_urls=["https://example.com/brief"],
                    category="Tools",
                )
            ],
        )

    return _make


@pytest.fixture
def fake_runner_deps(tmp_path):
    def _make(
        scores: list[float] | None = None,
        rehash_flags: list[tuple[bool, bool]] | None = None,
        delivery: DeliveryProvider | None = None,
        items: list[RawItem] | None = None,
        sources: list[SourceProvider] | None = None,
        raise_on_score: Exception | None = None,
        keyword_include: list[str] | None = None,
        keyword_exclude: list[str] | None = None,
    ) -> dict:
        default_items = items or [
            RawItem(
                id="item-1",
                source_name="feed-a",
                source_kind="rss",
                title="AI Invoice Workflow Automation for Accounting Firms",
                url="https://example.com/1",
                published_at=datetime.now(timezone.utc),
                summary="Automating invoice reconciliation.",
            ),
            RawItem(
                id="item-2",
                source_name="feed-b",
                source_kind="rss",
                title="Kubernetes Kernel Tuning Deep Dive",
                url="https://example.com/2",
                published_at=datetime.now(timezone.utc),
                summary="Low-level Linux sysctl settings.",
            ),
        ]
        transport = httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                headers={"content-type": "text/html"},
                text="<html><body><article>Full article body text.</article></body></html>",
            )
        )
        client = httpx.AsyncClient(transport=transport)
        return {
            "sources": sources or [_FakeSource("feed-a", default_items)],
            "storage": InMemoryStorageProvider(),
            "llm": _FakeLLM(
                scores=scores,
                rehash_flags=rehash_flags,
                raise_on_score=raise_on_score,
            ),
            "delivery": delivery or FileDeliveryProvider(tmp_path / "out"),
            "context_fetcher": ArticleContextFetcher(client=client),
            "keyword_include": keyword_include,
            "keyword_exclude": keyword_exclude,
        }

    return _make


@pytest.mark.asyncio
async def test_slow_day_zero_qualifying_items_skips_delivery(tmp_path, fake_runner_deps):
    latest = tmp_path / "latest-newspaper.json"
    latest.write_text('{"edition_date": "2026-12-23"}')
    runner = PipelineRunner(
        **fake_runner_deps(scores=[4.5, 6.2], delivery=FileDeliveryProvider(tmp_path))
    )
    summary = await runner.run_all()
    assert summary.status == "skipped_no_qualifying_items"
    assert summary.edition_published is False
    assert summary.qualified_count == 0
    assert '"2026-12-23"' in latest.read_text()


@pytest.mark.asyncio
async def test_slow_day_partial_edition_with_one_qualifying_cluster(
    tmp_path, fake_runner_deps
):
    deps = fake_runner_deps(
        scores=[7.5, 6.9], delivery=FileDeliveryProvider(tmp_path)
    )
    runner = PipelineRunner(**deps)
    summary = await runner.run_all(edition_date="2026-12-24")

    assert summary.status == "completed"
    assert summary.edition_published is True
    assert summary.qualified_count == 1
    assert runner.score_threshold == 7.0
    edition = await deps["storage"].get_latest_edition()
    assert edition is not None
    assert edition.other_news == []
    assert (tmp_path / "2026-12-24-newspaper.json").exists()
    assert (tmp_path / "latest-newspaper.md").exists()


@pytest.mark.asyncio
async def test_file_delivery_overwrites_same_date_idempotently(tmp_path, sample_edition):
    delivery = FileDeliveryProvider(tmp_path)
    await delivery.deliver(sample_edition(date="2026-12-24", headline="First"))
    receipt = await delivery.deliver(sample_edition(date="2026-12-24", headline="Updated"))
    assert receipt.provider == "file"
    assert receipt.status == "delivered"
    assert "Updated" in (tmp_path / "2026-12-24-newspaper.md").read_text()
    assert "Updated" in (tmp_path / "latest-newspaper.json").read_text()
    assert "First" not in (tmp_path / "2026-12-24-newspaper.json").read_text()


@pytest.mark.asyncio
async def test_rehash_without_material_update_is_excluded(tmp_path, fake_runner_deps):
    deps = fake_runner_deps(
        scores=[9.2, 8.1],
        rehash_flags=[(True, False), (True, True)],
        delivery=FileDeliveryProvider(tmp_path),
    )
    runner = PipelineRunner(**deps)
    summary = await runner.run_all(edition_date="2026-12-24")

    assert summary.status == "completed"
    assert summary.qualified_count == 1
    edition = await deps["storage"].get_latest_edition()
    assert edition is not None
    assert "Kubernetes" in edition.lead_article.headline


@pytest.mark.asyncio
async def test_collect_isolates_per_source_failures_and_applies_keyword_filter(
    fake_runner_deps,
):
    good_items = [
        RawItem(
            id="good-1",
            source_name="good-feed",
            source_kind="rss",
            title="AI Agent Workflow for Legal Intake",
            url="https://example.com/good-1",
            published_at=datetime.now(timezone.utc),
            summary="Automating client intake.",
        ),
        RawItem(
            id="banned-1",
            source_name="good-feed",
            source_kind="rss",
            title="Retell AI Voice Bot Demo",
            url="https://example.com/banned-1",
            published_at=datetime.now(timezone.utc),
            summary="Voice demo.",
        ),
    ]
    sources = [
        _FakeSource("broken-feed", error=RuntimeError("503 upstream")),
        _FakeSource("good-feed", items=good_items),
    ]
    deps = fake_runner_deps(
        sources=sources,
        scores=[8.5],
        keyword_exclude=["Retell AI"],
    )
    runner = PipelineRunner(**deps)
    summary = await runner.run_all(edition_date="2026-12-24")

    assert summary.status == "completed"
    assert summary.raw_items_count == 1
    assert any("broken-feed" in err for err in summary.errors)
    feed_results = deps["storage"].feed_results[summary.run_id]
    statuses = {entry["source_name"]: entry["status"] for entry in feed_results}
    assert statuses == {"broken-feed": "error", "good-feed": "ok"}


@pytest.mark.asyncio
async def test_run_all_failure_marks_run_failed(fake_runner_deps):
    deps = fake_runner_deps(raise_on_score=RuntimeError("Gemini outage"))
    runner = PipelineRunner(**deps)
    summary = await runner.run_all(edition_date="2026-12-24")

    assert summary.status == "failed"
    assert summary.edition_published is False
    assert deps["storage"].runs[summary.run_id]["status"] == "failed"
    assert any("Gemini outage" in err for err in summary.errors)


def test_protocols_runtime_checkable_alignment(tmp_path):
    client = httpx.AsyncClient()
    src_cfg = SourceConfig(name="test", url="https://example.com/rss", kind="rss")

    assert isinstance(RssAtomSourceProvider(src_cfg, client), SourceProvider)
    assert isinstance(HuggingFaceDailyPapersProvider(src_cfg, client), SourceProvider)
    assert isinstance(InMemoryStorageProvider(), StorageProvider)
    assert isinstance(
        GeekAPIStorageProvider("https://api.example.com", "key", client),
        StorageProvider,
    )
    assert isinstance(
        GeminiLLMProvider(api_key="test-key", client=object()), LLMProvider
    )
    assert isinstance(FileDeliveryProvider(tmp_path), DeliveryProvider)


@pytest.mark.asyncio
async def test_all_sources_failing_marks_run_failed(fake_runner_deps):
    deps = fake_runner_deps(
        sources=[_FakeSource("broken-a", error=RuntimeError("timeout"))],
    )
    runner = PipelineRunner(**deps)
    summary = await runner.run_all(edition_date="2026-12-24")

    assert summary.status == "failed"
    assert summary.sources_fetched == 0
    assert deps["storage"].runs[summary.run_id]["status"] == "failed"


@pytest.mark.asyncio
async def test_collect_guards_record_feed_result_failure_in_except(fake_runner_deps):
    class _FailingTelemetryStorage(InMemoryStorageProvider):
        async def record_feed_result(self, run_id: str, source_name: str, **kwargs) -> None:
            if kwargs.get("status") == "error":
                raise RuntimeError("telemetry down")
            await super().record_feed_result(run_id, source_name, **kwargs)

    good_item = RawItem(
        id="ok-1",
        source_name="good",
        source_kind="rss",
        title="Good Story",
        url="https://example.com/good",
        published_at=datetime.now(timezone.utc),
    )
    deps = fake_runner_deps(
        sources=[
            _FakeSource("broken", error=RuntimeError("503")),
            _FakeSource("good", items=[good_item]),
        ],
    )
    deps["storage"] = _FailingTelemetryStorage()
    runner = PipelineRunner(**deps)
    unseen = await runner.collect(run_id="run-1")

    assert [i.id for i in unseen] == ["ok-1"]
    assert runner._last_sources_fetched == 1


@pytest.mark.asyncio
async def test_standalone_score_and_synthesize_reload_from_storage_and_cap_supporting(
    tmp_path, fake_runner_deps
):
    items = [
        RawItem(
            id=f"item-{i}",
            source_name="feed-a",
            source_kind="rss",
            title=f"Unique Story Number {i} About Automation",
            url=f"https://example.com/{i}",
            published_at=datetime.now(timezone.utc),
        )
        for i in range(1, 9)
    ]
    deps = fake_runner_deps(items=items, scores=[9.0] * 8)
    storage: InMemoryStorageProvider = deps["storage"]
    clusters = [
        Cluster(
            id=f"cluster-{i}",
            topic=f"Topic {i}",
            items=[items[i - 1]],
            representative_title=items[i - 1].title,
            source_urls=[items[i - 1].url],
        )
        for i in range(1, 9)
    ]
    await storage.save_clusters(clusters, run_id="run-standalone")

    runner_score = PipelineRunner(**deps)
    scores = await runner_score.score(run_id="run-standalone")
    assert len(scores) == 8

    runner_synth = PipelineRunner(**deps)
    edition = await runner_synth.synthesize(
        edition_date="2026-12-24", run_id="run-standalone"
    )
    assert edition is not None
    assert len(edition.other_news) == 5
    # synthesize() no longer saves the edition before deliver()
    assert await storage.get_latest_edition() is None

    await runner_synth.deliver(edition, run_id="run-standalone")
    assert await storage.get_latest_edition() is not None
