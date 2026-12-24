"""Antigravity scheduled automation provider (sidecar-based cron trigger)."""

import json
import shutil
from pathlib import Path

from geek_news.models import AutomationRegistration, AutomationSchedule


class AntigravityAutomationProvider:
    """Configures an Antigravity scheduled sidecar to trigger `geek-news run`."""

    provider_name = "antigravity"

    def __init__(
        self,
        config_dir: Path | None = None,
        project_dir: Path | None = None,
    ) -> None:
        self.config_dir = config_dir or (Path.home() / ".gemini" / "antigravity")
        self.project_dir = project_dir or Path.cwd()

    def _sidecar_path(self, automation_id: str) -> Path:
        return self.config_dir / "sidecars" / automation_id / "sidecar.json"

    def _build_prompt(self, schedule: AutomationSchedule) -> str:
        if schedule.prompt:
            return schedule.prompt
        return (
            f"Run the daily Geek-News-v2 editorial pipeline in {self.project_dir} "
            "using `.venv/bin/geek-news run` (loading credentials in memory, never writing "
            "secrets to disk) and report the resulting edition status and output path."
        )

    def register(self, schedule: AutomationSchedule) -> AutomationRegistration:
        """Write an Antigravity schedule sidecar.json (starts disabled by default)."""
        sidecar_path = self._sidecar_path(schedule.automation_id)
        sidecar_path.parent.mkdir(parents=True, exist_ok=True)
        cron_expr = f"CRON_TZ={schedule.timezone} {schedule.cron}"
        payload = {
            "builtin": "schedule",
            "disabled": not schedule.enabled,
            "args": [
                cron_expr,
                "agentapi",
                "new-conversation",
                "--",
                self._build_prompt(schedule),
            ],
        }
        sidecar_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return AutomationRegistration(
            provider=self.provider_name,
            automation_id=schedule.automation_id,
            schedule=cron_expr,
            enabled=schedule.enabled,
            location=str(sidecar_path),
        )

    def status(self, automation_id: str) -> AutomationRegistration | None:
        """Read the current Antigravity sidecar registration, or None if not registered."""
        sidecar_path = self._sidecar_path(automation_id)
        if not sidecar_path.exists():
            return None
        payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
        args = payload.get("args", [])
        cron_expr = str(args[0]) if args else ""
        return AutomationRegistration(
            provider=self.provider_name,
            automation_id=automation_id,
            schedule=cron_expr,
            enabled=not bool(payload.get("disabled", True)),
            location=str(sidecar_path),
        )

    def unregister(self, automation_id: str) -> bool:
        """Remove the Antigravity sidecar directory if present."""
        sidecar_path = self._sidecar_path(automation_id)
        if not sidecar_path.exists():
            return False
        shutil.rmtree(sidecar_path.parent)
        return True
