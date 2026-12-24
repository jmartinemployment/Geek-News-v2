"""Local filesystem delivery provider for daily NewspaperEditions."""

from pathlib import Path

from geek_news.models import DeliveryReceipt, NewspaperEdition


def _render_markdown(edition: NewspaperEdition) -> str:
    """Render a NewspaperEdition into readable Markdown."""
    lead = edition.lead_article
    lines: list[str] = [
        f"# Geek News — {edition.edition_date}",
        "",
        f"## Lead Story: {lead.headline}",
        "",
        lead.summary,
        "",
        f"**Business Value Angle:** {lead.business_value_angle}",
        "",
        f"**Buildable Angle:** {lead.buildable_angle}",
    ]
    if lead.source_urls:
        lines.append("")
        lines.append("**Sources:**")
        for url in lead.source_urls:
            lines.append(f"- {url}")

    if edition.other_news:
        lines.extend(["", "## Other News", ""])
        for brief in edition.other_news:
            prefix = f"[{brief.category}] " if brief.category else ""
            lines.append(f"### {prefix}{brief.headline}")
            lines.append("")
            lines.append(brief.summary)
            if brief.source_urls:
                lines.append("")
                for url in brief.source_urls:
                    lines.append(f"- {url}")
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


class FileDeliveryProvider:
    """Writes dated and latest JSON/Markdown edition files idempotently."""

    def __init__(self, output_dir: Path | str) -> None:
        self.output_dir = Path(output_dir)

    async def deliver(self, edition: NewspaperEdition) -> DeliveryReceipt:
        """Write YYYY-MM-DD and latest JSON/Markdown files, overwriting same-day outputs."""
        self.output_dir.mkdir(parents=True, exist_ok=True)

        json_payload = edition.model_dump_json(indent=2) + "\n"
        md_payload = _render_markdown(edition)

        targets = {
            f"{edition.edition_date}-newspaper.json": json_payload,
            f"{edition.edition_date}-newspaper.md": md_payload,
            "latest-newspaper.json": json_payload,
            "latest-newspaper.md": md_payload,
        }

        written_paths: list[str] = []
        for filename, content in targets.items():
            path = self.output_dir / filename
            path.write_text(content, encoding="utf-8")
            written_paths.append(str(path))

        return DeliveryReceipt(
            provider="file",
            destination=str(self.output_dir),
            status="delivered",
            details={"files": written_paths, "edition_date": edition.edition_date},
        )