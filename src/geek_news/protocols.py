"""Async protocol interfaces for Geek-News-v2 components."""

from datetime import datetime
from typing import Any, Protocol, runtime_checkable

from geek_news.models import (
    AutomationRegistration,
    AutomationSchedule,
    Cluster,
    DeliveryReceipt,
    NewspaperEdition,
    RawItem,
    RunSummary,
    ScoreResult,
    SourceConfig,
)


@runtime_checkable
class SourceProvider(Protocol):
    """Fetches raw items from a configured source."""

    config: SourceConfig

    async def fetch(self, since: datetime | None = None) -> list[RawItem]:
        """Fetch and normalize items from the configured source."""
        ...


@runtime_checkable
class StorageProvider(Protocol):
    """Persists pipeline runs, raw items, clusters, scores, and editions."""

    async def create_run(
        self, edition_date: str, metadata: dict[str, Any] | None = None
    ) -> str:
        """Start a new pipeline run and return its run_id."""
        ...

    async def complete_run(self, run_id: str, summary: RunSummary) -> None:
        """Mark a run as completed (or skipped) and persist its summary."""
        ...

    async def fail_run(self, run_id: str, error: str) -> None:
        """Mark a run as failed with an error message."""
        ...

    async def record_feed_result(
        self,
        run_id: str,
        source_name: str,
        *,
        status: str,
        items_count: int = 0,
        error: str | None = None,
    ) -> None:
        """Record the outcome of fetching a single feed within a run."""
        ...

    async def save_run_summary(self, summary: RunSummary) -> None:
        """Persist a pipeline RunSummary."""
        ...

    async def filter_unseen_items(self, items: list[RawItem]) -> list[RawItem]:
        """Return only items that have not been seen previously."""
        ...

    async def save_items(
        self, items: list[RawItem], run_id: str | None = None
    ) -> None:
        """Persist normalized RawItems."""
        ...

    async def get_recent_items(self, hours: int = 72) -> list[RawItem]:
        """Retrieve recent RawItems within the lookback window."""
        ...

    async def save_clusters(
        self, clusters: list[Cluster], run_id: str | None = None
    ) -> None:
        """Persist refined story clusters."""
        ...

    async def get_clusters(self, run_id: str | None = None) -> list[Cluster]:
        """Retrieve persisted story clusters, optionally filtered by run_id."""
        ...

    async def save_scores(
        self, scores: list[ScoreResult], run_id: str | None = None
    ) -> None:
        """Persist editorial scores for clusters."""
        ...

    async def get_scores(self, run_id: str | None = None) -> list[ScoreResult]:
        """Retrieve persisted cluster scores, optionally filtered by run_id."""
        ...

    async def get_run(self, run_id: str) -> RunSummary | None:
        """Retrieve a RunSummary by run_id, or None if not found."""
        ...

    async def save_edition(
        self, edition: NewspaperEdition, run_id: str | None = None
    ) -> None:
        """Persist a NewspaperEdition."""
        ...

    async def get_recent_editions(self, limit: int = 7) -> list[NewspaperEdition]:
        """Retrieve recent editions for deduplication context."""
        ...

    async def get_latest_edition(self) -> NewspaperEdition | None:
        """Retrieve the most recent NewspaperEdition, or None if none exist."""
        ...


@runtime_checkable
class LLMProvider(Protocol):
    """Handles clustering refinement, scoring, and edition synthesis."""

    async def refine_clusters(
        self,
        candidate_groups: list[list[RawItem]],
        recent_editions: list[NewspaperEdition],
    ) -> list[Cluster]:
        """Merge or refine candidate item groups into coherent Cluster models."""
        ...

    async def score_cluster(
        self,
        cluster: Cluster,
        recent_editions: list[NewspaperEdition],
    ) -> ScoreResult:
        """Score a cluster for relevance and check for rehashes against recent editions."""
        ...

    async def synthesize_edition(
        self,
        edition_date: str,
        lead_cluster: Cluster,
        supporting_clusters: list[Cluster],
        retrieved_texts: dict[str, str],
    ) -> NewspaperEdition:
        """Synthesize a NewspaperEdition from qualified scored clusters."""
        ...


@runtime_checkable
class DeliveryProvider(Protocol):
    """Delivers a synthesized NewspaperEdition to a target destination."""

    async def deliver(self, edition: NewspaperEdition) -> DeliveryReceipt:
        """Deliver the edition and return a receipt."""
        ...


@runtime_checkable
class AutomationProvider(Protocol):
    """Registers and manages the scheduled trigger for running the pipeline."""

    def register(self, schedule: AutomationSchedule) -> AutomationRegistration:
        """Register or update the scheduled trigger."""
        ...

    def status(self, automation_id: str) -> AutomationRegistration | None:
        """Return the current trigger registration, or None if not configured."""
        ...

    def unregister(self, automation_id: str) -> bool:
        """Remove the scheduled trigger if present."""
        ...