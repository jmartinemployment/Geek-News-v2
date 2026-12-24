"""Configuration loading and application settings for Geek-News-v2."""

from pathlib import Path

import yaml
from pydantic_settings import BaseSettings, SettingsConfigDict

from geek_news.models import SourceConfig


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or .env."""

    GEEK_API_URL: str = ""
    GEEK_API_KEY: str = ""
    GEMINI_API_KEY: str = ""
    GEMINI_FAST_MODEL: str = "gemini-2.5-flash"
    GEMINI_STRONG_MODEL: str = "gemini-2.5-pro"
    NEWS_USER_AGENT: str = "GeekNewsBot/2.0 (+https://geekatyourspot.com)"
    KEYWORD_INCLUDE: str = ""
    KEYWORD_EXCLUDE: str = "retell ai,vapi,bland ai"
    OUTPUT_DIR: Path = Path("output")
    SCORE_THRESHOLD: float = 7.0
    AUTOMATION_PROVIDER: str = "antigravity"
    AUTOMATION_ID: str = "geek-news-v2-daily"
    AUTOMATION_CRON: str = "0 6 * * *"
    AUTOMATION_TIMEZONE: str = "America/New_York"
    ANTIGRAVITY_CONFIG_DIR: Path = Path.home() / ".gemini" / "antigravity"

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
    )


def load_sources_config(path: Path) -> list[SourceConfig]:
    """Load and validate source definitions from a YAML file."""
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    if isinstance(raw, dict):
        items = raw.get("sources", [])
    elif isinstance(raw, list):
        items = raw
    else:
        raise ValueError(f"Unexpected sources config structure in {path}")

    return [SourceConfig.model_validate(item) for item in items]
