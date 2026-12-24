"""Protocol interfaces for Geek-News-v2 components."""

from typing import Protocol, runtime_checkable

from geek_news.models import (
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

    def fetch(self, source: SourceConfig) -> list[RawItem]:
        """Fetch and normalize items from the given source."""
        ...


@runtime_checkable
class StorageProvider(Protocol):
    """Persists editions and run summaries."""

    def save_edition(self, edition: NewspaperEdition) -> None:
        """Persist a NewspaperEdition."""
        ...

    def get_recent_editions(self, limit: int = 7) -> list[NewspaperEdition]:
        """Retrieve recent editions for deduplication context."""
        ...

    def save_run_summary(self, summary: RunSummary) -> None:
        """Persist a pipeline RunSummary."""
        ...


@runtime_checkable
class LLMProvider(Protocol):
    """Handles clustering refinement, scoring, and edition synthesis."""

    def score_cluster(
        self, cluster: Cluster, recent_editions: list[NewspaperEdition]
    ) -> ScoreResult:
        """Score a cluster for relevance and check for duplicates against recent editions."""
        ...

    def refine_clusters(self, clusters: list[Cluster]) -> list[Cluster]:
        """Merge or refine candidate clusters."""
        ...

    def synthesize_edition(
        self,
        scored_clusters: list[tuple[Cluster, ScoreResult]],
        edition_date: str,
    ) -> NewspaperEdition:
        """Synthesize a NewspaperEdition from qualified scored clusters."""
        ...


@runtime_checkable
class DeliveryProvider(Protocol):
    """Delivers a synthesized NewspaperEdition to a target destination."""

    def deliver(self, edition: NewspaperEdition) -> DeliveryReceipt:
        """Deliver the edition and return a receipt."""
        ...
