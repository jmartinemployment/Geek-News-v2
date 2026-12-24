"""Domain models for Geek-News-v2."""

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field


class SourceConfig(BaseModel):
    """Configuration for a single news or paper source."""

    name: str
    url: str
    kind: Literal["rss", "hf_daily_papers"]
    enabled: bool = True


class RawItem(BaseModel):
    """A single normalized item fetched from a source."""

    id: str
    source_name: str
    source_kind: str
    title: str
    url: str
    published_at: datetime | None = None
    summary: str = ""
    content: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class Cluster(BaseModel):
    """A group of related RawItems about the same story or topic."""

    id: str
    topic: str
    items: list[RawItem] = Field(default_factory=list)
    representative_title: str = ""
    source_urls: list[str] = Field(default_factory=list)


class ScoreResult(BaseModel):
    """Editorial score and deduplication result for a Cluster."""

    cluster_id: str
    score: float
    rationale: str = ""
    is_duplicate: bool = False
    is_rehash: bool = False
    has_material_update: bool = False
    business_relevance: float = 0.0
    buildability: float = 0.0


class LeadArticle(BaseModel):
    """The primary featured article in a NewspaperEdition."""

    headline: str
    summary: str
    business_value_angle: str
    buildable_angle: str
    source_urls: list[str] = Field(default_factory=list)


class NewsBrief(BaseModel):
    """A secondary news brief in a NewspaperEdition."""

    headline: str
    summary: str
    source_urls: list[str] = Field(default_factory=list)
    category: str = ""


class NewspaperEdition(BaseModel):
    """A complete or partial daily edition."""

    edition_date: str
    lead_article: LeadArticle
    other_news: list[NewsBrief] = Field(default_factory=list)
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class RunSummary(BaseModel):
    """Execution telemetry and counts for a pipeline run."""

    run_id: str
    edition_date: str
    sources_fetched: int = 0
    raw_items_count: int = 0
    clusters_count: int = 0
    qualified_count: int = 0
    edition_published: bool = False
    status: Literal["completed", "failed", "skipped_no_qualifying_items"] = "completed"
    errors: list[str] = Field(default_factory=list)


class DeliveryReceipt(BaseModel):
    """Confirmation returned by a DeliveryProvider."""

    provider: str
    destination: str
    status: str
    delivered_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    details: dict[str, Any] = Field(default_factory=dict)


class AutomationTriggerRequest(BaseModel):
    """Event/workflow trigger payload passed to an AutomationProvider."""

    automation_id: str = "geek-news-v2-daily"
    edition_date: str | None = None
    prompt: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class AutomationTriggerResult(BaseModel):
    """Result returned by an AutomationProvider trigger invocation."""

    provider: str
    automation_id: str
    status: Literal["triggered", "completed", "failed"]
    run_id: str | None = None
    detail: str = ""
    triggered_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class AutomationRegistration(BaseModel):
    """Status of a configured AutomationProvider target."""

    provider: str
    automation_id: str
    enabled: bool
    endpoint: str
