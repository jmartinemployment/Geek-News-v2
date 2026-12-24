"""Tests for container wiring, Typer CLI, and FastAPI HTTP triggers."""

from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi.testclient import TestClient
import httpx
import pytest
from typer.testing import CliRunner

from geek_news.api import create_app
from geek_news.cli import app as cli_app
from geek_news.config import Settings
from geek_news.container import build_runner
from geek_news.delivery.file_delivery import FileDeliveryProvider
from geek_news.llm.gemini import GeminiLLMProvider
from geek_news.models import (
    Cluster,
    LeadArticle,
    NewsBrief,
    NewspaperEdition,
    RawItem,
    ScoreResult,
    SourceConfig,
)
from geek_news.pipeline.context_fetcher import ArticleContextFetcher
from geek_news.pipeline.runner import PipelineRunner
from geek_news.sources.hf_papers import HuggingFaceDailyPapersProvider
from geek_news.sources.rss import RssAtomSourceProvider
from geek_news.storage.geek_api import GeekAPIStorageProvider
from geek_news.storage.memory import InMemoryStorageProvider


class _FakeSource:
    def __init__(self, name: str, items: list[RawItem]) -> None:
        self.config = SourceConfig(
            name=name,
            url=f"https://example.com/{name}.xml",
            kind="rss",
            enabled=True,
        )
        self._items = items

    async def fetch(self, since: datetime | None = None) -> list[RawItem]:
        return list(self._items)


class _FakeLLM:
    async def refine_clusters(
        self,
        candidate_groups: list[list[RawItem]],
        recent_editions: list[NewspaperEdition],
    ) -> list[Cluster]:
        return [
            Cluster(
                id=f"cluster-{idx + 1}",
                topic=group[0].title,
                items=list(group),
                representative_title=group[0].title,
                source_urls=[item.url for item in group],
            )
            for idx, group in enumerate(candidate_groups)
        ]

    async def score_cluster(
        self,
        cluster: Cluster,
        recent_editions: list[NewspaperEdition],
    ) -> ScoreResult:
        return ScoreResult(
            cluster_id=cluster.id,
            score=8.5,
            rationale="High relevance and buildability.",
            is_duplicate=False,
            is_rehash=False,
            has_material_update=False,
            business_relevance=8.0,
            buildability=9.0,
        )

    async def synthesize_edition(
        self,
        edition_date: str,
        lead_cluster: Cluster,
        supporting_clusters: list[Cluster],
        retrieved_texts: dict[str, str],
    ) -> NewspaperEdition:
        return NewspaperEdition(
            edition_date=edition_date,
            lead_article=LeadArticle(
                headline=lead_cluster.representative_title or "Lead Story",
                summary="Synthesized lead summary.",
                business_value_angle="Enables faster workflows.",
                buildable_angle="Build a CLI wrapper.",
                source_urls=lead_cluster.source_urls,
            ),
            other_news=[
                NewsBrief(
                    headline=c.representative_title or "Brief",
                    summary="Brief summary.",
                    source_urls=c.source_urls,
                    category="AI",
                )
                for c in supporting_clusters
            ],
        )


@pytest.fixture
def fake_runner(tmp_path: Path) -> PipelineRunner:
    items = [
        RawItem(
            id="item-1",
            source_name="Fake Feed",
            source_kind="rss",
            title="Open-source agent framework v2 released",
            url="https://example.com/agent-v2",
            published_at=datetime.now(timezone.utc),
            summary="A major release for building reliable agents.",
        )
    ]
    storage = InMemoryStorageProvider()
    delivery = FileDeliveryProvider(output_dir=tmp_path / "output")
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, text="<html><body><article>Full text.</article></body></html>")
        )
    )
    return PipelineRunner(
        sources=[_FakeSource("Fake Feed", items)],
        storage=storage,
        llm=_FakeLLM(),
        delivery=delivery,
        context_fetcher=ArticleContextFetcher(client=client),
        score_threshold=7.0,
    )


def test_health_and_post_runs_returns_terminal_summary(fake_runner: PipelineRunner) -> None:
    client = TestClient(create_app(lambda: fake_runner))
    assert client.get("/health").status_code == 200

    resp = client.post("/runs")
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["status"] in {"completed", "skipped_no_qualifying_items"}
    assert payload["status"] == "completed"
    assert payload["edition_published"] is True

    run_resp = client.get(f"/runs/{payload['run_id']}")
    assert run_resp.status_code == 200
    assert run_resp.json()["run_id"] == payload["run_id"]

    assert client.get("/runs/does-not-exist").status_code == 404


def test_get_editions_latest_and_404_when_empty(fake_runner: PipelineRunner) -> None:
    client = TestClient(create_app(lambda: fake_runner))

    empty_resp = client.get("/editions/latest")
    assert empty_resp.status_code == 404

    run_resp = client.post("/runs", json={"edition_date": "2026-12-24"})
    assert run_resp.status_code == 200

    latest_resp = client.get("/editions/latest")
    assert latest_resp.status_code == 200
    assert latest_resp.json()["edition_date"] == "2026-12-24"
    assert latest_resp.json()["lead_article"]["headline"] == "Open-source agent framework v2 released"


def test_post_runs_stages_and_invalid_stage(fake_runner: PipelineRunner) -> None:
    client = TestClient(create_app(lambda: fake_runner))

    for stage in ("collect", "cluster", "score", "synthesize", "deliver"):
        resp = client.post(f"/runs/stages/{stage}")
        if stage == "deliver":
            # No edition saved yet before a run/deliver
            assert resp.status_code in {200, 404}
        else:
            assert resp.status_code == 200
            assert resp.json()["stage"] == stage

    # After a full run produces an edition, deliver stage succeeds
    assert client.post("/runs").status_code == 200
    deliver_resp = client.post("/runs/stages/deliver")
    assert deliver_resp.status_code == 200
    assert deliver_resp.json()["stage"] == "deliver"

    bad_resp = client.post("/runs/stages/unknown")
    assert bad_resp.status_code == 400


@pytest.mark.asyncio
async def test_container_build_runner_wires_all_providers(tmp_path: Path) -> None:
    sources_yaml = tmp_path / "sources.yaml"
    sources_yaml.write_text(
        "sources:\n"
        "  - name: Test RSS\n"
        "    url: https://example.com/rss.xml\n"
        "    kind: rss\n"
        "  - name: HF Papers\n"
        "    url: https://huggingface.co/api/daily_papers\n"
        "    kind: hf_daily_papers\n",
        encoding="utf-8",
    )
    settings = Settings(
        GEEK_API_URL="https://api.example.com",
        GEEK_API_KEY="test-key",
        GEMINI_API_KEY="gemini-key",
        GEMINI_FAST_MODEL="gemini-2.5-flash",
        GEMINI_STRONG_MODEL="gemini-2.5-pro",
        NEWS_USER_AGENT="CustomBot/2.0",
        KEYWORD_INCLUDE="agent,workflow",
        KEYWORD_EXCLUDE="retell ai,vapi",
        OUTPUT_DIR=tmp_path / "out",
        SCORE_THRESHOLD=7.5,
    )
    async with build_runner(settings, sources_path=sources_yaml) as runner:
        assert isinstance(runner, PipelineRunner)
        assert isinstance(runner.sources[0], RssAtomSourceProvider)
        assert isinstance(runner.sources[1], HuggingFaceDailyPapersProvider)
        assert isinstance(runner.storage, GeekAPIStorageProvider)
        assert isinstance(runner.llm, GeminiLLMProvider)
        assert runner.llm.fast_model == "gemini-2.5-flash"
        assert runner.llm.strong_model == "gemini-2.5-pro"
        assert isinstance(runner.delivery, FileDeliveryProvider)
        assert isinstance(runner.context_fetcher, ArticleContextFetcher)
        assert runner.score_threshold == 7.5
        assert runner.keyword_include == ["agent", "workflow"]
        assert runner.keyword_exclude == ["retell ai", "vapi"]


def test_cli_sources_list_and_run(
    fake_runner: PipelineRunner,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cli_runner = CliRunner()

    sources_result = cli_runner.invoke(
        cli_app, ["sources", "list", "--config", "config/sources.yaml"]
    )
    assert sources_result.exit_code == 0
    assert "OpenAI Blog" in sources_result.stdout
    assert "HF Daily Papers" in sources_result.stdout

    @asynccontextmanager
    async def _fake_build_runner(settings: Settings):
        yield fake_runner

    monkeypatch.setattr("geek_news.cli.build_runner", _fake_build_runner)

    run_result = cli_runner.invoke(cli_app, ["run", "--edition-date", "2026-12-24"])
    assert run_result.exit_code == 0
    assert "completed" in run_result.stdout
