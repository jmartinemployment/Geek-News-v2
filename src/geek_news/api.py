"""FastAPI HTTP service trigger for Geek-News-v2."""

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
import inspect
import logging
from typing import Any

from fastapi import Body, FastAPI, HTTPException
import httpx
from pydantic import BaseModel

from geek_news.config import Settings
from geek_news.container import build_runner
from geek_news.models import NewspaperEdition, RunSummary
from geek_news.pipeline.runner import PipelineRunner

logger = logging.getLogger(__name__)

_SUPPORTED_STAGES = frozenset({"collect", "cluster", "score", "synthesize", "deliver"})


class RunRequest(BaseModel):
    """Optional request body for POST /runs."""

    edition_date: str | None = None
    callback_url: str | None = None


class StageRequest(BaseModel):
    """Optional request body for POST /runs/stages/{stage}."""

    edition_date: str | None = None


@asynccontextmanager
async def _open_runner(
    runner_factory: Callable[[], Any],
) -> AsyncIterator[PipelineRunner]:
    """Normalize sync, async, or async-context-manager runner factories."""
    candidate = runner_factory()
    if hasattr(candidate, "__aenter__"):
        async with candidate as runner:
            yield runner
        return
    if inspect.isawaitable(candidate):
        yield await candidate
        return
    yield candidate


async def _send_callback(callback_url: str, summary: RunSummary) -> None:
    """Best-effort POST of terminal RunSummary to an optional callback URL."""
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            await client.post(callback_url, json=summary.model_dump(mode="json"))
    except Exception:
        logger.warning("Failed to deliver run callback to %s", callback_url, exc_info=True)


def create_app(runner_factory: Callable[[], Any] | None = None) -> FastAPI:
    """Create the FastAPI application wired to the provided runner factory."""
    factory = runner_factory or (lambda: build_runner(Settings()))
    app = FastAPI(title="Geek-News-v2", version="0.1.0")
    runs_store: dict[str, RunSummary] = {}

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/runs", response_model=RunSummary)
    async def trigger_run(
        body: RunRequest | None = Body(default=None),
    ) -> RunSummary:
        edition_date = body.edition_date if body else None
        callback_url = body.callback_url if body else None

        async with _open_runner(factory) as runner:
            summary = await runner.run_all(edition_date=edition_date)

        runs_store[summary.run_id] = summary
        if callback_url:
            await _send_callback(callback_url, summary)
        return summary

    @app.post("/runs/stages/{stage}")
    async def trigger_stage(
        stage: str,
        body: StageRequest | None = Body(default=None),
    ) -> dict[str, Any]:
        if stage not in _SUPPORTED_STAGES:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported stage '{stage}'. Expected one of: {sorted(_SUPPORTED_STAGES)}",
            )

        edition_date = body.edition_date if body else None
        async with _open_runner(factory) as runner:
            if stage == "collect":
                items = await runner.collect()
                return {"stage": stage, "count": len(items)}
            if stage == "cluster":
                clusters = await runner.cluster()
                return {"stage": stage, "count": len(clusters)}
            if stage == "score":
                scores = await runner.score()
                return {"stage": stage, "count": len(scores)}
            if stage == "deliver":
                edition = await runner.storage.get_latest_edition()
                if edition is None:
                    raise HTTPException(
                        status_code=404, detail="No edition available to deliver"
                    )
                receipt = await runner.deliver(edition)
                return {"stage": stage, "receipt": receipt.model_dump(mode="json")}
            edition = await runner.synthesize(edition_date=edition_date)
            return {
                "stage": stage,
                "edition": edition.model_dump(mode="json") if edition else None,
            }

    @app.get("/runs/{run_id}", response_model=RunSummary)
    async def get_run(run_id: str) -> RunSummary:
        async with _open_runner(factory) as runner:
            summary = await runner.storage.get_run(run_id)
        if summary is None:
            summary = runs_store.get(run_id)
        if summary is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
        return summary

    @app.get("/editions/latest", response_model=NewspaperEdition)
    async def get_latest_edition() -> NewspaperEdition:
        async with _open_runner(factory) as runner:
            edition = await runner.storage.get_latest_edition()
        if edition is None:
            raise HTTPException(status_code=404, detail="No editions found")
        return edition

    return app


app = create_app()
