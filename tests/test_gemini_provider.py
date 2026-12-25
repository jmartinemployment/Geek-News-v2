"""Tests for GeminiLLMProvider (two-tier scoring, rehash detection, clustering, and synthesis)."""

import json
from types import SimpleNamespace

import pytest

from geek_news.llm.gemini import GeminiLLMProvider, LLMProviderError
from geek_news.models import (
    Cluster,
    LeadArticle,
    NewsBrief,
    NewspaperEdition,
    RawItem,
)


class _FakeAsyncModels:
    """Fake async models interface mimicking google.genai.Client.aio.models."""

    def __init__(self, parent: "MockGenAIClient") -> None:
        self._parent = parent

    async def generate_content(self, *, model: str, contents: str, config=None):
        self._parent.last_model = model
        self._parent.last_contents = contents
        self._parent.last_config = config
        self._parent.calls.append({"model": model, "contents": contents, "config": config})
        if self._parent._error is not None:
            raise self._parent._error
        payload = self._parent._next_response
        return SimpleNamespace(text=payload if isinstance(payload, str) else json.dumps(payload))


class _FakeAio:
    def __init__(self, parent: "MockGenAIClient") -> None:
        self.models = _FakeAsyncModels(parent)


class MockGenAIClient:
    """Mock GenAI client supporting programmable JSON responses and call inspection."""

    def __init__(self) -> None:
        self.aio = _FakeAio(self)
        self.last_model: str | None = None
        self.last_contents: str | None = None
        self.last_config = None
        self.calls: list[dict] = []
        self._next_response: dict | str = {}
        self._error: Exception | None = None

    def set_score_response(
        self,
        *,
        score: float,
        is_rehash: bool = False,
        has_material_update: bool = False,
        reason: str = "",
        business_relevance: float = 8.0,
        buildability: float = 7.5,
    ) -> None:
        self._next_response = {
            "score": score,
            "is_rehash": is_rehash,
            "has_material_update": has_material_update,
            "reason": reason,
            "business_relevance": business_relevance,
            "buildability": buildability,
        }

    def set_refine_response(self, clusters: list[dict]) -> None:
        self._next_response = {"clusters": clusters}

    def set_edition_response(self, lead_article: dict, other_news: list[dict]) -> None:
        self._next_response = {
            "lead_article": lead_article,
            "other_news": other_news,
        }

    def set_raw_text(self, text: str) -> None:
        self._next_response = text

    def set_error(self, error: Exception) -> None:
        self._error = error


@pytest.fixture
def mock_genai_client() -> MockGenAIClient:
    return MockGenAIClient()


@pytest.fixture
def sample_cluster(sample_raw_item):
    def _factory(cluster_id: str = "cluster-1", title: str = "AI Invoice Automation for SMBs") -> Cluster:
        item = sample_raw_item(
            id="item-1",
            title=title,
            url="https://example.com/ai-invoice",
            summary="New workflow tool cuts AP processing time for small accounting teams.",
        )
        return Cluster(
            id=cluster_id,
            topic=title,
            items=[item],
            representative_title=title,
            source_urls=[item.url],
        )

    return _factory


@pytest.mark.asyncio
async def test_gemini_uses_fast_model_for_scoring_and_flags_rehash(
    mock_genai_client, sample_cluster
):
    mock_genai_client.set_score_response(
        score=8.2,
        is_rehash=True,
        has_material_update=False,
        reason="Duplicate of yesterday",
    )
    provider = GeminiLLMProvider(api_key="test", client=mock_genai_client)
    result = await provider.score_cluster(sample_cluster(), recent_editions=[])

    assert result.is_rehash is True
    assert result.has_material_update is False
    assert result.is_duplicate is True
    assert result.rationale == "Duplicate of yesterday"
    assert result.score == pytest.approx(8.2)
    assert mock_genai_client.last_model == "gemini-3.5-flash-lite"


@pytest.mark.asyncio
async def test_gemini_rehash_with_material_update_is_not_duplicate(
    mock_genai_client, sample_cluster
):
    mock_genai_client.set_score_response(
        score=8.7,
        is_rehash=True,
        has_material_update=True,
        reason="Now GA with pricing for small businesses",
    )
    recent = [
        NewspaperEdition(
            edition_date="2026-12-23",
            lead_article=LeadArticle(
                headline="Vendor announces beta",
                summary="Beta announcement.",
                business_value_angle="Saves time",
                buildable_angle="API integration",
                source_urls=["https://example.com/beta"],
            ),
            other_news=[],
        )
    ]
    provider = GeminiLLMProvider(api_key="test", client=mock_genai_client)
    result = await provider.score_cluster(sample_cluster(), recent_editions=recent)

    assert result.is_rehash is True
    assert result.has_material_update is True
    assert result.is_duplicate is False
    assert "Vendor announces beta" in (mock_genai_client.last_contents or "")


@pytest.mark.asyncio
async def test_gemini_refine_clusters_uses_fast_model_and_maps_items(
    mock_genai_client, sample_raw_item
):
    item1 = sample_raw_item(id="i1", title="SMB AI Bookkeeping", url="https://a.com/1")
    item2 = sample_raw_item(id="i2", title="AI Bookkeeping Launch", url="https://b.com/2")
    item3 = sample_raw_item(id="i3", title="Warehouse Robotics", url="https://c.com/3")

    mock_genai_client.set_refine_response(
        [
            {
                "topic": "AI Bookkeeping for SMBs",
                "representative_title": "SMB AI Bookkeeping",
                "item_ids": ["i1", "i2"],
            },
            {
                "topic": "Warehouse Robotics",
                "representative_title": "Warehouse Robotics",
                "item_ids": ["i3"],
            },
        ]
    )

    provider = GeminiLLMProvider(api_key="test", client=mock_genai_client)
    clusters = await provider.refine_clusters([[item1], [item2], [item3]], recent_editions=[])

    assert mock_genai_client.last_model == "gemini-3.5-flash-lite"
    assert len(clusters) == 2
    assert [item.id for item in clusters[0].items] == ["i1", "i2"]
    assert clusters[0].source_urls == ["https://a.com/1", "https://b.com/2"]
    assert [item.id for item in clusters[1].items] == ["i3"]


@pytest.mark.asyncio
async def test_gemini_refine_clusters_empty_input_skips_llm(mock_genai_client):
    provider = GeminiLLMProvider(api_key="test", client=mock_genai_client)
    clusters = await provider.refine_clusters([], recent_editions=[])

    assert clusters == []
    assert mock_genai_client.calls == []


@pytest.mark.asyncio
async def test_gemini_synthesize_edition_uses_strong_model(
    mock_genai_client, sample_cluster
):
    lead = sample_cluster(cluster_id="lead-1", title="Automated AP Workflow for Controllers")
    brief_cluster = sample_cluster(cluster_id="brief-1", title="Local CRM AI Assistant")
    retrieved_texts = {
        "https://example.com/ai-invoice": "Full article text about AP workflow automation for controllers.",
    }
    mock_genai_client.set_edition_response(
        lead_article={
            "headline": "Automated AP Cuts Month-End Close in Half",
            "summary": "Controllers can automate invoice matching using the new workflow.",
            "business_value_angle": "Reduces manual bookkeeping hours for small businesses.",
            "buildable_angle": "AI Automation Agency can deploy an ERP-to-QuickBooks pipeline.",
            "source_urls": ["https://example.com/ai-invoice"],
        },
        other_news=[
            {
                "headline": "CRM Adds Automated Follow-Ups",
                "summary": "Small sales teams get automated email drafting.",
                "source_urls": ["https://example.com/ai-invoice"],
                "category": "Operations",
            }
        ],
    )

    provider = GeminiLLMProvider(api_key="test", client=mock_genai_client)
    edition = await provider.synthesize_edition(
        edition_date="2026-12-24",
        lead_cluster=lead,
        supporting_clusters=[brief_cluster],
        retrieved_texts=retrieved_texts,
    )

    assert mock_genai_client.last_model == "gemini-3.5-flash"
    assert edition.edition_date == "2026-12-24"
    assert edition.lead_article.headline == "Automated AP Cuts Month-End Close in Half"
    assert len(edition.other_news) == 1
    assert isinstance(edition.other_news[0], NewsBrief)
    assert "AI Automation Agency" in (mock_genai_client.last_contents or "")
    assert "Retell AI" in (mock_genai_client.last_contents or "")


@pytest.mark.asyncio
async def test_gemini_raises_llm_provider_error_on_invalid_json(
    mock_genai_client, sample_cluster
):
    mock_genai_client.set_raw_text("not-valid-json")
    provider = GeminiLLMProvider(api_key="test", client=mock_genai_client)

    with pytest.raises(LLMProviderError):
        await provider.score_cluster(sample_cluster(), recent_editions=[])
