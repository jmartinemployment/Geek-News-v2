"""GeekAPI HTTP storage provider (zero direct database connections)."""

from typing import Any

import httpx

from geek_news.models import (
    Cluster,
    NewspaperEdition,
    RawItem,
    RunSummary,
    ScoreResult,
)


class StorageError(Exception):
    """Raised when a storage API request fails or returns invalid data."""


class GeekAPIStorageProvider:
    """Persists pipeline state via GeekAPI (`api/news/*`) using `X-API-Key`."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        client: httpx.AsyncClient,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.client = client

    def _headers(self) -> dict[str, str]:
        return {
            "X-API-Key": self.api_key,
            "Accept": "application/json",
        }

    async def _request(
        self,
        method: str,
        path: str,
        *,
        json: Any = None,
        params: dict[str, Any] | None = None,
        allow_404: bool = False,
    ) -> Any:
        url = f"{self.base_url}/{path.lstrip('/')}"
        try:
            response = await self.client.request(
                method,
                url,
                headers=self._headers(),
                json=json,
                params=params,
            )
        except httpx.HTTPError as exc:
            raise StorageError(f"{method} {path} failed: {exc}") from exc

        if allow_404 and response.status_code == 404:
            return None

        if response.status_code >= 400:
            raise StorageError(
                f"{method} {path} returned HTTP {response.status_code}: {response.text}"
            )

        if not response.content:
            return None

        try:
            return response.json()
        except ValueError as exc:
            raise StorageError(f"{method} {path} returned invalid JSON") from exc

    async def create_run(
        self, edition_date: str, metadata: dict[str, Any] | None = None
    ) -> str:
        data = await self._request(
            "POST",
            "api/news/runs",
            json={"edition_date": edition_date, "metadata": metadata or {}},
        )
        if isinstance(data, dict):
            run_id = data.get("id") or data.get("run_id")
            if isinstance(run_id, str) and run_id:
                return run_id
        raise StorageError("POST api/news/runs response missing run id")

    async def complete_run(self, run_id: str, summary: RunSummary) -> None:
        await self._request(
            "POST",
            f"api/news/runs/{run_id}/complete",
            json=summary.model_dump(mode="json"),
        )

    async def fail_run(self, run_id: str, error: str) -> None:
        await self._request(
            "POST",
            f"api/news/runs/{run_id}/fail",
            json={"error": error},
        )

    async def record_feed_result(
        self,
        run_id: str,
        source_name: str,
        *,
        status: str,
        items_count: int = 0,
        error: str | None = None,
    ) -> None:
        await self._request(
            "POST",
            f"api/news/v2/runs/{run_id}/feeds",
            json={
                "source_name": source_name,
                "status": status,
                "items_count": items_count,
                "error": error,
            },
        )

    async def get_run(self, run_id: str) -> RunSummary | None:
        data = await self._request(
            "GET",
            f"api/news/runs/{run_id}",
            allow_404=True,
        )
        if data is None or not isinstance(data, dict):
            return None
        if "run_id" in data and "edition_date" in data:
            return RunSummary.model_validate(data)
        raw_status = data.get("status")
        status = (
            raw_status
            if raw_status in {"completed", "failed", "skipped_no_qualifying_items"}
            else "completed"
        )
        error = data.get("error")
        return RunSummary(
            run_id=str(data.get("id") or run_id),
            edition_date=str(data.get("started_at") or "")[:10],
            sources_fetched=int(data.get("feeds_read") or 0),
            raw_items_count=int(data.get("items_seen") or 0),
            clusters_count=0,
            qualified_count=int(data.get("verified") or 0),
            edition_published=bool(data.get("handed_off") or 0),
            status=status,
            errors=[str(error)] if error else [],
        )

    async def save_run_summary(self, summary: RunSummary) -> None:
        await self.complete_run(summary.run_id, summary)

    async def filter_unseen_items(self, items: list[RawItem]) -> list[RawItem]:
        if not items:
            return []
        data = await self._request(
            "POST",
            "api/news/v2/items/filter-unseen",
            json={"items": [item.model_dump(mode="json") for item in items]},
        )
        if isinstance(data, dict):
            if "unseen_ids" in data or "ids" in data:
                unseen_ids = set(data.get("unseen_ids") or data.get("ids") or [])
                return [item for item in items if item.id in unseen_ids]
            raw_items = data.get("items", [])
        elif isinstance(data, list):
            raw_items = data
        else:
            return []
        return [RawItem.model_validate(entry) for entry in raw_items]

    async def save_items(
        self, items: list[RawItem], run_id: str | None = None
    ) -> None:
        if not items:
            return
        payload: dict[str, Any] = {
            "items": [item.model_dump(mode="json") for item in items]
        }
        if run_id is not None:
            payload["run_id"] = run_id
        await self._request("POST", "api/news/v2/items", json=payload)

    async def get_recent_items(self, hours: int = 72) -> list[RawItem]:
        data = await self._request(
            "GET",
            "api/news/v2/items/recent",
            params={"hours": hours},
        )
        if isinstance(data, dict):
            raw_items = data.get("items", [])
        elif isinstance(data, list):
            raw_items = data
        else:
            return []
        return [RawItem.model_validate(entry) for entry in raw_items]

    async def save_clusters(
        self, clusters: list[Cluster], run_id: str | None = None
    ) -> None:
        if not clusters:
            return
        payload: dict[str, Any] = {
            "clusters": [cluster.model_dump(mode="json") for cluster in clusters]
        }
        if run_id is not None:
            payload["run_id"] = run_id
        await self._request("POST", "api/news/clusters", json=payload)

    async def get_clusters(self, run_id: str | None = None) -> list[Cluster]:
        params = {"run_id": run_id} if run_id is not None else None
        data = await self._request("GET", "api/news/clusters", params=params)
        if isinstance(data, dict):
            raw_clusters = data.get("clusters", [])
        elif isinstance(data, list):
            raw_clusters = data
        else:
            return []
        return [Cluster.model_validate(entry) for entry in raw_clusters]

    async def save_scores(
        self, scores: list[ScoreResult], run_id: str | None = None
    ) -> None:
        if not scores:
            return
        payload: dict[str, Any] = {
            "scores": [score.model_dump(mode="json") for score in scores]
        }
        if run_id is not None:
            payload["run_id"] = run_id
        await self._request("POST", "api/news/scores", json=payload)

    async def get_scores(self, run_id: str | None = None) -> list[ScoreResult]:
        params = {"run_id": run_id} if run_id is not None else None
        data = await self._request("GET", "api/news/scores", params=params)
        if isinstance(data, dict):
            raw_scores = data.get("scores", [])
        elif isinstance(data, list):
            raw_scores = data
        else:
            return []
        return [ScoreResult.model_validate(entry) for entry in raw_scores]

    async def save_edition(
        self, edition: NewspaperEdition, run_id: str | None = None
    ) -> None:
        payload = edition.model_dump(mode="json")
        if run_id is not None:
            payload["run_id"] = run_id
        await self._request("POST", "api/news/editions", json=payload)

    async def get_recent_editions(self, limit: int = 7) -> list[NewspaperEdition]:
        data = await self._request(
            "GET",
            "api/news/editions/recent",
            params={"limit": limit},
        )
        if isinstance(data, dict):
            raw_editions = data.get("editions", [])
        elif isinstance(data, list):
            raw_editions = data
        else:
            return []
        return [NewspaperEdition.model_validate(entry) for entry in raw_editions]

    async def get_latest_edition(self) -> NewspaperEdition | None:
        data = await self._request(
            "GET",
            "api/news/editions/latest",
            allow_404=True,
        )
        if data is None:
            return None
        if isinstance(data, dict) and "edition" in data:
            edition_data = data["edition"]
            if edition_data is None:
                return None
            return NewspaperEdition.model_validate(edition_data)
        return NewspaperEdition.model_validate(data)
