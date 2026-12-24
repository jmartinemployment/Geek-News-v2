from pathlib import Path
from geek_news.config import load_sources_config
from geek_news.models import NewspaperEdition, LeadArticle


def test_loads_all_16_sources():
    sources = load_sources_config(Path("config/sources.yaml"))
    assert len(sources) == 16
    kinds = {s.kind for s in sources}
    assert kinds == {"rss", "hf_daily_papers"}


def test_newspaper_edition_allows_partial_with_zero_briefs():
    lead = LeadArticle(
        headline="Example Lead",
        summary="Grounded summary.",
        business_value_angle="Saves 5 hours/week on AP.",
        buildable_angle="Build n8n + OCR workflow.",
        source_urls=["https://openai.com/news/example"],
    )
    edition = NewspaperEdition(edition_date="2026-12-24", lead_article=lead, other_news=[])
    assert edition.lead_article.headline == "Example Lead"
