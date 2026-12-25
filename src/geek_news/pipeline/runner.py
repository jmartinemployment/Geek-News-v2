"""Five-stage editorial pipeline runner with slow-day and rehash policies."""

import asyncio
from collections.abc import Sequence
from datetime import datetime, timezone
import logging

from geek_news.models import (
    Cluster,
    DeliveryReceipt,
    NewspaperEdition,
    RawItem,
    RunSummary,
    ScoreResult,
)
from geek_news.pipeline.clustering import precluster_items
from geek_news.pipeline.context_fetcher import ArticleContextFetcher
from geek_news.protocols import (
    DeliveryProvider,
    LLMProvider,
    SourceProvider,
    StorageProvider,
)
from geek_news.sources.filter import passes_keyword_filter

logger = logging.getLogger(__name__)


def _is_excluded_rehash(score: ScoreResult) -> bool:
    """Return True when a cluster is a rehash/duplicate without a material update."""
    return (score.is_rehash or score.is_duplicate) and not score.has_material_update


class PipelineRunner:
    """Orchestrates collect -> cluster -> score -> synthesize -> deliver."""

    def __init__(
        self,
        sources: Sequence[SourceProvider],
        storage: StorageProvider,
        llm: LLMProvider,
        delivery: DeliveryProvider,
        context_fetcher: ArticleContextFetcher,
        score_threshold: float = 7.0,
        keyword_include: list[str] | None = None,
        keyword_exclude: list[str] | None = None,
    ) -> None:
        self.sources = list(sources)
        self.storage = storage
        self.llm = llm
        self.delivery = delivery
        self.context_fetcher = context_fetcher
        self.score_threshold = score_threshold
        self.keyword_include = list(keyword_include or [])
        self.keyword_exclude = list(keyword_exclude or [])

        self._last_errors: list[str] = []
        self._last_sources_fetched: int = 0
        self._last_clusters: list[Cluster] = []
        self._last_scores: list[ScoreResult] = []
        self._last_qualified_count: int = 0

    async def collect(self, run_id: str | None = None) -> list[RawItem]:
        """Stage 1: Fetch from all enabled sources concurrently with per-source isolation."""
        enabled_sources = [source for source in self.sources if source.config.enabled]
        semaphore = asyncio.Semaphore(4)

        async def _fetch_source(
            source: SourceProvider,
        ) -> tuple[list[RawItem] | None, str | None]:
            source_name = source.config.name
            async with semaphore:
                try:
                    raw_items = await source.fetch()
                    filtered = [
                        item
                        for item in raw_items
                        if passes_keyword_filter(
                            item, self.keyword_include, self.keyword_exclude
                        )
                    ]
                    if run_id is not None:
                        await self.storage.record_feed_result(
                            run_id,
                            source_name,
                            status="ok",
                            items_count=len(filtered),
                        )
                    return filtered, None
                except Exception as exc:
                    error_msg = f"{source_name}: {exc}"
                    logger.exception("Source fetch failed for %s", source_name)
                    if run_id is not None:
                        try:
                            await self.storage.record_feed_result(
                                run_id,
                                source_name,
                                status="error",
                                items_count=0,
                                error=str(exc),
                            )
                        except Exception:
                            logger.warning(
                                "Failed to record feed error for %s",
                                source_name,
                                exc_info=True,
                            )
                    return None, error_msg

        results = await asyncio.gather(
            *[_fetch_source(source) for source in enabled_sources]
        )

        collected: list[RawItem] = []
        seen_keys: set[str] = set()
        sources_fetched = 0
        for filtered, error_msg in results:
            if error_msg is not None:
                self._last_errors.append(error_msg)
                continue
            sources_fetched += 1
            for item in filtered or []:
                key = item.url or item.id
                if key not in seen_keys:
                    seen_keys.add(key)
                    collected.append(item)

        self._last_sources_fetched = sources_fetched
        unseen = await self.storage.filter_unseen_items(collected)
        if unseen:
            await self.storage.save_items(unseen, run_id=run_id)
        return unseen

    async def cluster(self, run_id: str | None = None) -> list[Cluster]:
        """Stage 2: TF-IDF pre-clustering followed by LLM cluster refinement."""
        items = await self.storage.get_recent_items(hours=72)
        if not items:
            self._last_clusters = []
            return []

        groups = precluster_items(items)
        recent_editions = await self.storage.get_recent_editions(limit=7)
        clusters = await self.llm.refine_clusters(groups, recent_editions)
        if clusters:
            await self.storage.save_clusters(clusters, run_id=run_id)
        self._last_clusters = clusters
        return clusters

    async def score(self, run_id: str | None = None) -> list[ScoreResult]:
        """Stage 3: Score each cluster and detect rehashes against recent editions."""
        clusters = self._last_clusters or await self.storage.get_clusters(run_id=run_id)
        if not clusters:
            self._last_scores = []
            return []

        self._last_clusters = clusters
        recent_editions = await self.storage.get_recent_editions(limit=7)
        sem = asyncio.Semaphore(2)

        async def _score_one(cluster: Cluster) -> ScoreResult | None:
            async with sem:
                try:
                    result = await self.llm.score_cluster(cluster, recent_editions)
                    await asyncio.sleep(4.2)
                    return result
                except Exception as exc:  # noqa: BLE001
                    msg = f"Cluster score failed for {cluster.id}: {exc}"
                    logger.warning(msg)
                    self._last_errors.append(msg)
                    return None

        results = await asyncio.gather(*[_score_one(c) for c in clusters])
        scores = [r for r in results if r is not None]
        if not scores:
            raise RuntimeError("All cluster scoring calls failed.")

        await self.storage.save_scores(scores, run_id=run_id)
        self._last_scores = scores
        return scores

    async def synthesize(
        self,
        edition_date: str | None = None,
        run_id: str | None = None,
    ) -> NewspaperEdition | None:
        """Stage 4: Apply rehash & slow-day policy, fetch context, and synthesize."""
        date_str = edition_date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
        clusters = self._last_clusters or await self.storage.get_clusters(run_id=run_id)
        scores = self._last_scores or await self.storage.get_scores(run_id=run_id)
        scores_by_id = {score.cluster_id: score for score in scores}

        qualifying: list[tuple[Cluster, ScoreResult]] = []
        for cluster in clusters:
            score_result = scores_by_id.get(cluster.id)
            if score_result is None:
                continue
            if _is_excluded_rehash(score_result):
                continue
            if score_result.score < self.score_threshold:
                continue
            qualifying.append((cluster, score_result))

        qualifying.sort(key=lambda pair: pair[1].score, reverse=True)
        self._last_qualified_count = len(qualifying)
        if not qualifying:
            return None

        lead_cluster = qualifying[0][0]
        supporting_clusters = [cluster for cluster, _ in qualifying[1:6]]

        retrieved_texts: dict[str, str] = {}
        for cluster in [lead_cluster, *supporting_clusters]:
            for item in cluster.items:
                if item.url and item.url not in retrieved_texts:
                    text, used_fallback = await self.context_fetcher.fetch_text(item)
                    if used_fallback:
                        logger.info(
                            "Used fallback context for %s (%s)", item.id, item.url
                        )
                    retrieved_texts[item.url] = text

        edition = await self.llm.synthesize_edition(
            edition_date=date_str,
            lead_cluster=lead_cluster,
            supporting_clusters=supporting_clusters,
            retrieved_texts=retrieved_texts,
        )
        return edition

    async def deliver(
        self, edition: NewspaperEdition, run_id: str | None = None
    ) -> DeliveryReceipt:
        """Stage 5: Deliver the synthesized NewspaperEdition and persist it."""
        receipt = await self.delivery.deliver(edition)
        await self.storage.save_edition(edition, run_id=run_id)
        return receipt

    async def run_all(self, edition_date: str | None = None) -> RunSummary:
        """Execute all 5 pipeline stages with explicit terminal RunSummary status."""
        date_str = edition_date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
        run_id = await self.storage.create_run(date_str)

        self._last_errors = []
        self._last_sources_fetched = 0
        self._last_clusters = []
        self._last_scores = []
        self._last_qualified_count = 0

        items: list[RawItem] = []
        clusters: list[Cluster] = []

        try:
            items = await self.collect(run_id=run_id)
            if self._last_sources_fetched == 0 and self._last_errors:
                raise RuntimeError(
                    f"All enabled sources failed: {'; '.join(self._last_errors)}"
                )
            clusters = await self.cluster(run_id=run_id)
            await self.score(run_id=run_id)
            edition = await self.synthesize(edition_date=date_str, run_id=run_id)

            if edition is None:
                summary = RunSummary(
                    run_id=run_id,
                    edition_date=date_str,
                    sources_fetched=self._last_sources_fetched,
                    raw_items_count=len(items),
                    clusters_count=len(clusters),
                    qualified_count=0,
                    edition_published=False,
                    status="skipped_no_qualifying_items",
                    errors=list(self._last_errors),
                )
                await self.storage.complete_run(run_id, summary)
                return summary

            await self.deliver(edition, run_id=run_id)
            summary = RunSummary(
                run_id=run_id,
                edition_date=date_str,
                sources_fetched=self._last_sources_fetched,
                raw_items_count=len(items),
                clusters_count=len(clusters),
                qualified_count=self._last_qualified_count,
                edition_published=True,
                status="completed",
                errors=list(self._last_errors),
            )
            await self.storage.complete_run(run_id, summary)
            return summary
        except Exception as exc:
            logger.exception("Pipeline run %s failed", run_id)
            self._last_errors.append(str(exc))
            await self.storage.fail_run(run_id, str(exc))
            return RunSummary(
                run_id=run_id,
                edition_date=date_str,
                sources_fetched=self._last_sources_fetched,
                raw_items_count=len(items),
                clusters_count=len(clusters),
                qualified_count=self._last_qualified_count,
                edition_published=False,
                status="failed",
                errors=list(self._last_errors),
            )