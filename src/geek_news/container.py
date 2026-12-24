"""Dependency wiring container for Geek-News-v2."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import httpx

from geek_news.automation.antigravity import AntigravityAutomationProvider
from geek_news.config import Settings, load_sources_config
from geek_news.delivery.file_delivery import FileDeliveryProvider
from geek_news.llm.gemini import GeminiLLMProvider
from geek_news.models import SourceConfig
from geek_news.pipeline.context_fetcher import ArticleContextFetcher
from geek_news.pipeline.runner import PipelineRunner
from geek_news.protocols import AutomationProvider, SourceProvider, StorageProvider
from geek_news.sources.hf_papers import HuggingFaceDailyPapersProvider
from geek_news.sources.rss import RssAtomSourceProvider
from geek_news.storage.geek_api import GeekAPIStorageProvider
from geek_news.storage.memory import InMemoryStorageProvider

DEFAULT_SOURCES_PATH = Path("config/sources.yaml")


def _build_source_provider(
    config: SourceConfig,
    client: httpx.AsyncClient,
) -> SourceProvider:
    """Instantiate the matching SourceProvider for a SourceConfig entry."""
    if config.kind == "rss":
        return RssAtomSourceProvider(config=config, client=client)
    if config.kind == "hf_daily_papers":
        return HuggingFaceDailyPapersProvider(config=config, client=client)
    raise ValueError(f"Unsupported source kind: {config.kind}")


def _parse_keywords(raw: str) -> list[str]:
    return [part.strip() for part in raw.split(",") if part.strip()]


def build_automation_provider(
    settings: Settings,
    project_dir: Path | None = None,
    client: httpx.AsyncClient | None = None,
) -> AutomationProvider:
    """Instantiate the configured AutomationProvider (defaults to Antigravity)."""
    if settings.AUTOMATION_PROVIDER == "antigravity":
        return AntigravityAutomationProvider(
            agentapi_url=settings.ANTIGRAVITY_AGENTAPI_URL,
            project_dir=project_dir,
            client=client,
        )
    raise ValueError(f"Unsupported automation provider: {settings.AUTOMATION_PROVIDER}")


@asynccontextmanager
async def build_runner(
    settings: Settings,
    sources_path: Path = DEFAULT_SOURCES_PATH,
) -> AsyncIterator[PipelineRunner]:
    """Build a fully wired PipelineRunner and manage its HTTP client lifecycle."""
    source_configs = load_sources_config(sources_path)

    async with httpx.AsyncClient(
        timeout=30.0,
        headers={"User-Agent": settings.NEWS_USER_AGENT},
    ) as client:
        sources = [_build_source_provider(cfg, client) for cfg in source_configs]
        storage: StorageProvider = (
            GeekAPIStorageProvider(
                base_url=settings.GEEK_API_URL,
                api_key=settings.GEEK_API_KEY,
                client=client,
            )
            if settings.GEEK_API_URL
            else InMemoryStorageProvider()
        )
        llm = GeminiLLMProvider(
            api_key=settings.GEMINI_API_KEY,
            fast_model=settings.GEMINI_FAST_MODEL,
            strong_model=settings.GEMINI_STRONG_MODEL,
        )
        delivery = FileDeliveryProvider(output_dir=settings.OUTPUT_DIR)
        context_fetcher = ArticleContextFetcher(client=client)

        yield PipelineRunner(
            sources=sources,
            storage=storage,
            llm=llm,
            delivery=delivery,
            context_fetcher=context_fetcher,
            score_threshold=settings.SCORE_THRESHOLD,
            keyword_include=_parse_keywords(settings.KEYWORD_INCLUDE),
            keyword_exclude=_parse_keywords(settings.KEYWORD_EXCLUDE),
        )
