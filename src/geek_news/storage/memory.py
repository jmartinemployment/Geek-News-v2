"""In-memory storage provider for unit tests and local dry runs."""

from datetime import datetime, timedelta, timezone
from typing import Any

from geek_news.models import (
    Cluster,
    NewspaperEdition,
    RawItem,
    RunSummary,
    ScoreResult,
)


def _to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class InMemoryStorageProvider:
    """In-memory implementation of the async storage interface."""

    def __init__(self) -> None:
        self.runs: dict[str, dict[str, Any]] = {}
        self.feed_results: dict[str, list[dict[str, Any]]] = {}
        self.run_summaries: list[RunSummary] = []
        self.items: dict[str, RawItem] = {}
        self._seen_urls: set[str] = set()
        self.clusters: list[Cluster] = []
        self._clusters_by_run: dict[str, list[Cluster]] = {}
        self.scores: list[ScoreResult] = []
        self._scores_by_run: dict[str, list[ScoreResult]] = {}
        self.editions: list[NewspaperEdition] = []

    async def create_run(
        self, edition_date: str, metadata: dict[str, Any] | None = None
    ) -> str:
        run_id = f"run-{len(self.runs) + 1}"
        self.runs[run_id] = {
            "id": run_id,
            "edition_date": edition_date,
            "metadata": metadata or {},
            "status": "running",
        }
        return run_id

    async def complete_run(self, run_id: str, summary: RunSummary) -> None:
        if run_id in self.runs:
            self.runs[run_id]["status"] = summary.status
            self.runs[run_id]["summary"] = summary
        self.run_summaries.append(summary)

    async def fail_run(self, run_id: str, error: str) -> None:
        if run_id in self.runs:
            self.runs[run_id]["status"] = "failed"
            self.runs[run_id]["error"] = error

    async def record_feed_result(
        self,
        run_id: str,
        source_name: str,
        *,
        status: str,
        items_count: int = 0,
        error: str | None = None,
    ) -> None:
        self.feed_results.setdefault(run_id, []).append(
            {
                "source_name": source_name,
                "status": status,
                "items_count": items_count,
                "error": error,
            }
        )

    async def save_run_summary(self, summary: RunSummary) -> None:
        self.run_summaries.append(summary)

    async def filter_unseen_items(self, items: list[RawItem]) -> list[RawItem]:
        return [
            item
            for item in items
            if item.id not in self.items and item.url not in self._seen_urls
        ]

    async def save_items(
        self, items: list[RawItem], run_id: str | None = None
    ) -> None:
        for item in items:
            self.items[item.id] = item
            self._seen_urls.add(item.url)

    async def get_recent_items(self, hours: int = 72) -> list[RawItem]:
        cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)
        return [
            item
            for item in self.items.values()
            if item.published_at is None or _to_utc(item.published_at) >= cutoff
        ]

    async def save_clusters(
        self, clusters: list[Cluster], run_id: str | None = None
    ) -> None:
        self.clusters.extend(clusters)
        if run_id is not None:
            self._clusters_by_run.setdefault(run_id, []).extend(clusters)

    async def get_clusters(self, run_id: str | None = None) -> list[Cluster]:
        if run_id is not None:
            return list(self._clusters_by_run.get(run_id, []))
        return list(self.clusters)

    async def save_scores(
        self, scores: list[ScoreResult], run_id: str | None = None
    ) -> None:
        self.scores.extend(scores)
        if run_id is not None:
            self._scores_by_run.setdefault(run_id, []).extend(scores)

    async def get_scores(self, run_id: str | None = None) -> list[ScoreResult]:
        if run_id is not None:
            return list(self._scores_by_run.get(run_id, []))
        return list(self.scores)

    async def get_run(self, run_id: str) -> RunSummary | None:
        run_entry = self.runs.get(run_id)
        if run_entry is not None and isinstance(run_entry.get("summary"), RunSummary):
            return run_entry["summary"]
        for summary in reversed(self.run_summaries):
            if summary.run_id == run_id:
                return summary
        return None

    async def save_edition(
        self, edition: NewspaperEdition, run_id: str | None = None
    ) -> None:
        self.editions = [
            existing
            for existing in self.editions
            if existing.edition_date != edition.edition_date
        ]
        self.editions.append(edition)

    async def get_recent_editions(self, limit: int = 7) -> list[NewspaperEdition]:
        if limit <= 0:
            return []
        return list(reversed(self.editions[-limit:]))

    async def get_latest_edition(self) -> NewspaperEdition | None:
        if not self.editions:
            return None
        return self.editions[-1]
