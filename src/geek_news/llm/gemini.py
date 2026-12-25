"""Gemini LLM provider with two-tier model routing and rehash detection."""

import asyncio
import hashlib
from typing import Any, TypeVar

from google import genai
from google.genai import types
from pydantic import BaseModel, Field, ValidationError

from geek_news.llm.prompts import (
    build_refine_clusters_prompt,
    build_score_cluster_prompt,
    build_synthesize_edition_prompt,
)
from geek_news.models import (
    Cluster,
    LeadArticle,
    NewsBrief,
    NewspaperEdition,
    RawItem,
    ScoreResult,
)

T = TypeVar("T", bound=BaseModel)


class LLMProviderError(Exception):
    """Raised when the LLM provider returns an invalid response or fails."""


class _RefinedClusterItem(BaseModel):
    topic: str
    representative_title: str = ""
    item_ids: list[str] = Field(default_factory=list)


class _RefinedClustersPayload(BaseModel):
    clusters: list[_RefinedClusterItem] = Field(default_factory=list)


class _ScorePayload(BaseModel):
    score: float
    is_rehash: bool = False
    has_material_update: bool = False
    reason: str = ""
    business_relevance: float = 0.0
    buildability: float = 0.0


class _EditionPayload(BaseModel):
    lead_article: LeadArticle
    other_news: list[NewsBrief] = Field(default_factory=list)


class GeminiLLMProvider:
    """Two-tier Gemini LLM provider for clustering, scoring, and edition synthesis."""

    def __init__(
        self,
        api_key: str,
        fast_model: str = "gemini-3.5-flash-lite",
        strong_model: str = "gemini-3.5-flash",
        client: Any | None = None,
    ) -> None:
        self.api_key = api_key
        self.fast_model = fast_model
        self.strong_model = strong_model
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            if not self.api_key:
                raise LLMProviderError("GEMINI_API_KEY is not configured.")
            self._client = genai.Client(api_key=self.api_key)
        return self._client

    async def _generate_structured(
        self,
        *,
        model: str,
        prompt: str,
        response_schema: type[T],
        max_output_tokens: int = 4096,
    ) -> T:
        """Invoke the Gemini async models API and validate structured JSON output."""
        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=response_schema,
            temperature=0.2,
            max_output_tokens=max_output_tokens,
        )
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                response = await self._get_client().aio.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=config,
                )
                break
            except Exception as exc:
                last_exc = exc
                msg = str(exc)
                if attempt < 2 and (
                    "429" in msg
                    or "503" in msg
                    or "RESOURCE_EXHAUSTED" in msg
                    or "UNAVAILABLE" in msg
                ):
                    await asyncio.sleep(22 * (attempt + 1))
                    continue
                raise LLMProviderError(f"Gemini API call failed for model {model}: {exc}") from exc
        else:
            raise LLMProviderError(f"Gemini API call failed for model {model}: {last_exc}") from last_exc

        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, response_schema):
            return parsed

        raw_text = getattr(response, "text", None)
        if not raw_text:
            raise LLMProviderError(f"Empty response from Gemini model {model}")

        try:
            return response_schema.model_validate_json(raw_text)
        except ValidationError as exc:
            raise LLMProviderError(
                f"Invalid JSON payload from Gemini model {model}: {exc}"
            ) from exc

    async def refine_clusters(
        self,
        candidate_groups: list[list[RawItem]],
        recent_editions: list[NewspaperEdition],
    ) -> list[Cluster]:
        """Refine candidate item groups into coherent Cluster models using fast_model."""
        if not candidate_groups:
            return []

        items_by_id: dict[str, RawItem] = {
            item.id: item for group in candidate_groups for item in group
        }
        prompt = build_refine_clusters_prompt(candidate_groups, recent_editions)
        payload = await self._generate_structured(
            model=self.fast_model,
            prompt=prompt,
            response_schema=_RefinedClustersPayload,
            max_output_tokens=32768,
        )

        clusters: list[Cluster] = []
        for entry in payload.clusters:
            matched_items = [
                items_by_id[item_id] for item_id in entry.item_ids if item_id in items_by_id
            ]
            if not matched_items:
                continue
            source_urls = list(dict.fromkeys(item.url for item in matched_items if item.url))
            key_material = "|".join(item.id for item in matched_items)
            cluster_id = hashlib.sha256(key_material.encode("utf-8")).hexdigest()[:16]
            representative_title = entry.representative_title or matched_items[0].title
            clusters.append(
                Cluster(
                    id=cluster_id,
                    topic=entry.topic or representative_title,
                    items=matched_items,
                    representative_title=representative_title,
                    source_urls=source_urls,
                )
            )
        return clusters

    async def score_cluster(
        self,
        cluster: Cluster,
        recent_editions: list[NewspaperEdition],
    ) -> ScoreResult:
        """Score a cluster and detect rehashes against recent editions using fast_model."""
        prompt = build_score_cluster_prompt(cluster, recent_editions)
        payload = await self._generate_structured(
            model=self.fast_model,
            prompt=prompt,
            response_schema=_ScorePayload,
            max_output_tokens=1024,
        )
        return ScoreResult(
            cluster_id=cluster.id,
            score=payload.score,
            rationale=payload.reason,
            is_duplicate=payload.is_rehash and not payload.has_material_update,
            is_rehash=payload.is_rehash,
            has_material_update=payload.has_material_update,
            business_relevance=payload.business_relevance,
            buildability=payload.buildability,
        )

    async def synthesize_edition(
        self,
        edition_date: str,
        lead_cluster: Cluster,
        supporting_clusters: list[Cluster],
        retrieved_texts: dict[str, str],
    ) -> NewspaperEdition:
        """Synthesize a NewspaperEdition from qualified clusters using strong_model."""
        prompt = build_synthesize_edition_prompt(
            edition_date=edition_date,
            lead_cluster=lead_cluster,
            supporting_clusters=supporting_clusters,
            retrieved_texts=retrieved_texts,
        )
        payload = await self._generate_structured(
            model=self.strong_model,
            prompt=prompt,
            response_schema=_EditionPayload,
        )
        return NewspaperEdition(
            edition_date=edition_date,
            lead_article=payload.lead_article,
            other_news=payload.other_news,
        )
