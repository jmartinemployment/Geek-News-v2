"""Tests for AutomationProvider protocol, AntigravityAutomationProvider, and CLI commands."""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from geek_news.automation.antigravity import AntigravityAutomationProvider
from geek_news.cli import app
from geek_news.config import Settings
from geek_news.container import build_automation_provider
from geek_news.models import AutomationSchedule
from geek_news.protocols import AutomationProvider


def test_antigravity_provider_satisfies_protocol(tmp_path: Path) -> None:
    provider = AntigravityAutomationProvider(config_dir=tmp_path)
    assert isinstance(provider, AutomationProvider)


def test_register_status_unregister_lifecycle(tmp_path: Path) -> None:
    provider = AntigravityAutomationProvider(
        config_dir=tmp_path,
        project_dir=Path("/Users/jeffmartin/development/Geek-News-v2"),
    )
    schedule = AutomationSchedule(
        automation_id="geek-news-v2-daily",
        cron="0 6 * * *",
        timezone="America/New_York",
    )

    reg = provider.register(schedule)
    sidecar_path = tmp_path / "sidecars" / "geek-news-v2-daily" / "sidecar.json"
    assert sidecar_path.exists()
    payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
    assert payload["builtin"] == "schedule"
    assert payload["disabled"] is True
    assert payload["args"][0] == "CRON_TZ=America/New_York 0 6 * * *"
    assert payload["args"][1:4] == ["agentapi", "new-conversation", "--"]
    assert "geek-news run" in payload["args"][4]
    assert reg.provider == "antigravity"
    assert reg.enabled is False

    loaded = provider.status("geek-news-v2-daily")
    assert loaded is not None
    assert loaded.automation_id == "geek-news-v2-daily"
    assert loaded.schedule == "CRON_TZ=America/New_York 0 6 * * *"

    assert provider.unregister("geek-news-v2-daily") is True
    assert provider.unregister("geek-news-v2-daily") is False
    assert provider.status("geek-news-v2-daily") is None


def test_build_automation_provider_selects_antigravity(tmp_path: Path) -> None:
    settings = Settings(
        AUTOMATION_PROVIDER="antigravity",
        ANTIGRAVITY_CONFIG_DIR=tmp_path,
    )
    provider = build_automation_provider(settings)
    assert isinstance(provider, AntigravityAutomationProvider)

    bad = Settings(AUTOMATION_PROVIDER="unknown")
    with pytest.raises(ValueError, match="Unsupported automation provider"):
        build_automation_provider(bad)


def test_cli_automation_commands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTIGRAVITY_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("AUTOMATION_PROVIDER", "antigravity")
    runner = CliRunner()

    res_reg = runner.invoke(
        app,
        ["automation", "register", "--cron", "0 6 * * *", "--timezone", "America/New_York"],
    )
    assert res_reg.exit_code == 0
    assert "antigravity" in res_reg.stdout

    res_status = runner.invoke(app, ["automation", "status"])
    assert res_status.exit_code == 0
    assert "CRON_TZ=America/New_York 0 6 * * *" in res_status.stdout

    res_unreg = runner.invoke(app, ["automation", "unregister"])
    assert res_unreg.exit_code == 0
    assert "removed" in res_unreg.stdout.lower()
