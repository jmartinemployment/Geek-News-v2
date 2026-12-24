"""Antigravity automation trigger provider (event/workflow-driven, zero cron)."""

import asyncio
import shutil
from pathlib import Path

import httpx

from geek_news.models import (
    AutomationRegistration,
    AutomationTriggerRequest,
    AutomationTriggerResult,
)


class AntigravityAutomationProvider:
    """Triggers an Antigravity agent conversation via HTTP (`agentapi`) or CLI."""

    provider_name = "antigravity"

    def __init__(
        self,
        agentapi_url: str = "",
        project_dir: Path | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.agentapi_url = agentapi_url.rstrip("/")
        self.project_dir = project_dir or Path.cwd()
        self.client = client

    def _build_prompt(self, request: AutomationTriggerRequest) -> str:
        if request.prompt:
            return request.prompt
        date_flag = f" --edition-date {request.edition_date}" if request.edition_date else ""
        return (
            f"Run the Geek-News-v2 editorial pipeline in {self.project_dir} "
            f"using `.venv/bin/geek-news run{date_flag}` (loading credentials in memory, "
            "never writing secrets to disk) and deliver the Newspaper Edition."
        )

    async def trigger(
        self, request: AutomationTriggerRequest
    ) -> AutomationTriggerResult:
        """Trigger an Antigravity automation run via agentapi HTTP or CLI."""
        prompt = self._build_prompt(request)
        if self.agentapi_url:
            endpoint = f"{self.agentapi_url}/conversations"
            payload = {
                "automationId": request.automation_id,
                "prompt": prompt,
                "metadata": request.metadata,
            }
            if self.client is not None:
                resp = await self.client.post(endpoint, json=payload)
            else:
                async with httpx.AsyncClient(timeout=30.0) as client:
                    resp = await client.post(endpoint, json=payload)
            if resp.status_code >= 400:
                return AutomationTriggerResult(
                    provider=self.provider_name,
                    automation_id=request.automation_id,
                    status="failed",
                    detail=f"HTTP {resp.status_code}: {resp.text}",
                )
            data = resp.json() if resp.content else {}
            return AutomationTriggerResult(
                provider=self.provider_name,
                automation_id=request.automation_id,
                status="triggered",
                run_id=data.get("conversationId") or data.get("id"),
                detail="Triggered via Antigravity agentapi HTTP.",
            )

        agentapi_bin = shutil.which("agentapi")
        if not agentapi_bin:
            return AutomationTriggerResult(
                provider=self.provider_name,
                automation_id=request.automation_id,
                status="failed",
                detail="ANTIGRAVITY_AGENTAPI_URL is unset and `agentapi` CLI was not found.",
            )

        proc = await asyncio.create_subprocess_exec(
            agentapi_bin,
            "new-conversation",
            "--",
            prompt,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await proc.communicate()
        if proc.returncode != 0:
            return AutomationTriggerResult(
                provider=self.provider_name,
                automation_id=request.automation_id,
                status="failed",
                detail=stderr.decode("utf-8", errors="replace").strip(),
            )
        return AutomationTriggerResult(
            provider=self.provider_name,
            automation_id=request.automation_id,
            status="triggered",
            detail=stdout.decode("utf-8", errors="replace").strip() or "Triggered via agentapi CLI.",
        )

    def status(self, automation_id: str) -> AutomationRegistration | None:
        """Return the configured Antigravity automation target status."""
        endpoint = self.agentapi_url or shutil.which("agentapi") or ""
        if not endpoint:
            return None
        return AutomationRegistration(
            provider=self.provider_name,
            automation_id=automation_id,
            enabled=True,
            endpoint=endpoint,
        )
