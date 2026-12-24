"""Typer CLI trigger for Geek-News-v2."""

import asyncio
from pathlib import Path
from typing import Optional

import typer

from geek_news.config import Settings, load_sources_config
from geek_news.container import (
    DEFAULT_SOURCES_PATH,
    build_automation_provider,
    build_runner,
)
from geek_news.models import AutomationSchedule, NewspaperEdition

app = typer.Typer(
    name="geek-news",
    help="AI news aggregation, clustering, scoring, and edition synthesis CLI.",
    no_args_is_help=True,
)
sources_app = typer.Typer(
    name="sources",
    help="Inspect configured news sources.",
    no_args_is_help=True,
)
app.add_typer(sources_app, name="sources")
automation_app = typer.Typer(
    name="automation",
    help="Register, inspect, or remove the scheduled automation trigger.",
    no_args_is_help=True,
)
app.add_typer(automation_app, name="automation")


@app.command("run")
def run_pipeline(
    edition_date: Optional[str] = typer.Option(
        None, "--edition-date", help="Edition date (YYYY-MM-DD)."
    ),
) -> None:
    """Execute the full 5-stage editorial pipeline."""

    async def _execute() -> int:
        async with build_runner(Settings()) as runner:
            summary = await runner.run_all(edition_date=edition_date)
        typer.echo(summary.model_dump_json(indent=2))
        return 1 if summary.status == "failed" else 0

    exit_code = asyncio.run(_execute())
    if exit_code:
        raise typer.Exit(code=exit_code)


@app.command("collect")
def collect_stage() -> None:
    """Run Stage 1: collect and persist unseen items from configured sources."""

    async def _execute() -> None:
        async with build_runner(Settings()) as runner:
            items = await runner.collect()
        typer.echo(f"Collected {len(items)} unseen items.")

    asyncio.run(_execute())


@app.command("cluster")
def cluster_stage() -> None:
    """Run Stage 2: cluster recent items."""

    async def _execute() -> None:
        async with build_runner(Settings()) as runner:
            clusters = await runner.cluster()
        typer.echo(f"Created {len(clusters)} clusters.")

    asyncio.run(_execute())


@app.command("score")
def score_stage() -> None:
    """Run Stage 3: score clusters and flag rehashes."""

    async def _execute() -> None:
        async with build_runner(Settings()) as runner:
            scores = await runner.score()
        typer.echo(f"Scored {len(scores)} clusters.")

    asyncio.run(_execute())


@app.command("synthesize")
def synthesize_stage(
    edition_date: Optional[str] = typer.Option(
        None, "--edition-date", help="Edition date (YYYY-MM-DD)."
    ),
) -> None:
    """Run Stage 4: synthesize a NewspaperEdition from qualified clusters."""

    async def _execute() -> None:
        async with build_runner(Settings()) as runner:
            edition = await runner.synthesize(edition_date=edition_date)
        if edition is None:
            typer.echo("No qualifying clusters; edition skipped.")
        else:
            typer.echo(edition.model_dump_json(indent=2))

    asyncio.run(_execute())


@app.command("deliver")
def deliver_stage(
    edition_file: Optional[Path] = typer.Option(
        None, "--edition-file", help="Path to an existing NewspaperEdition JSON file."
    ),
) -> None:
    """Run Stage 5: deliver an edition from file or latest stored edition."""

    async def _execute() -> None:
        async with build_runner(Settings()) as runner:
            if edition_file is not None:
                edition = NewspaperEdition.model_validate_json(
                    edition_file.read_text(encoding="utf-8")
                )
            else:
                edition = await runner.storage.get_latest_edition()
                if edition is None:
                    typer.echo("No edition available to deliver.", err=True)
                    raise typer.Exit(code=1)
            receipt = await runner.deliver(edition)
        typer.echo(receipt.model_dump_json(indent=2))

    asyncio.run(_execute())


@sources_app.command("list")
def list_sources(
    config: Path = typer.Option(
        DEFAULT_SOURCES_PATH, "--config", help="Path to sources.yaml."
    ),
) -> None:
    """List all configured news and paper sources."""
    sources = load_sources_config(config)
    for src in sources:
        state = "enabled" if src.enabled else "disabled"
        typer.echo(f"{src.name} [{src.kind}] ({state}) -> {src.url}")


@automation_app.command("register")
def automation_register(
    cron: Optional[str] = typer.Option(None, "--cron", help="5-field cron expression."),
    timezone: Optional[str] = typer.Option(None, "--timezone", help="IANA timezone name."),
    enabled: bool = typer.Option(False, "--enabled", help="Enable the trigger immediately."),
) -> None:
    """Register the scheduled automation trigger via the configured AutomationProvider."""
    settings = Settings()
    provider = build_automation_provider(settings)
    reg = provider.register(
        AutomationSchedule(
            automation_id=settings.AUTOMATION_ID,
            cron=cron or settings.AUTOMATION_CRON,
            timezone=timezone or settings.AUTOMATION_TIMEZONE,
            enabled=enabled,
        )
    )
    typer.echo(reg.model_dump_json(indent=2))


@automation_app.command("status")
def automation_status() -> None:
    """Inspect the configured automation trigger status."""
    settings = Settings()
    provider = build_automation_provider(settings)
    reg = provider.status(settings.AUTOMATION_ID)
    if reg is None:
        typer.echo("No automation trigger registered.")
        return
    typer.echo(reg.model_dump_json(indent=2))


@automation_app.command("unregister")
def automation_unregister() -> None:
    """Remove the configured automation trigger."""
    settings = Settings()
    provider = build_automation_provider(settings)
    removed = provider.unregister(settings.AUTOMATION_ID)
    if removed:
        typer.echo(f"Removed automation trigger '{settings.AUTOMATION_ID}'.")
    else:
        typer.echo(f"No automation trigger '{settings.AUTOMATION_ID}' found.")
