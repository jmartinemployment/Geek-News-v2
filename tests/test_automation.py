"""Tests for cron-free AutomationProvider, AntigravityAutomationProvider, and CLI commands."""

import httpx
import pytest
from typer.testing import CliRunner

from geek_news.automation.antigravity import AntigravityAutomationProvider
from geek_news.cli import app
from geek_news.config import Settings
from geek_news.container import build_automation_provider
from geek_news.models import AutomationTriggerRequest
from geek_news.protocols import AutomationProvider


def test_antigravity_provider_satisfies_protocol() -> None:
    provider = AntigravityAutomationProvider(agentapi_url="http://127.0.0.1:8787")
    assert isinstance(provider, AutomationProvider)


@pytest.mark.asyncio
async def test_antigravity_trigger_over_http() -> None:
    seen: list[tuple[str, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((str(request.url), request.read().decode("utf-8")))
        return httpx.Response(200, json={"conversationId": "conv-123"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = AntigravityAutomationProvider(
            agentapi_url="http://127.0.0.1:8787",
            client=client,
        )
        result = await provider.trigger(
            AutomationTriggerRequest(automation_id="geek-news-v2-daily", edition_date="2026-12-24")
        )
        assert result.status == "triggered"
        assert result.run_id == "conv-123"
        assert seen[0][0] == "http://127.0.0.1:8787/conversations"
        assert "geek-news run --edition-date 2026-12-24" in seen[0][1]

        reg = provider.status("geek-news-v2-daily")
        assert reg is not None
        assert reg.enabled is True
        assert reg.endpoint == "http://127.0.0.1:8787"


def test_build_automation_provider_selects_antigravity() -> None:
    settings = Settings(
        AUTOMATION_PROVIDER="antigravity",
        ANTIGRAVITY_AGENTAPI_URL="http://127.0.0.1:8787",
    )
    provider = build_automation_provider(settings)
    assert isinstance(provider, AntigravityAutomationProvider)

    bad = Settings(AUTOMATION_PROVIDER="unknown")
    with pytest.raises(ValueError, match="Unsupported automation provider"):
        build_automation_provider(bad)


def test_cli_automation_status_and_trigger(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUTOMATION_PROVIDER", "antigravity")
    monkeypatch.setenv("ANTIGRAVITY_AGENTAPI_URL", "http://127.0.0.1:8787")
    runner = CliRunner()

    res_status = runner.invoke(app, ["automation", "status"])
    assert res_status.exit_code == 0
    assert "http://127.0.0.1:8787" in res_status.stdout
