"""Prompt templates and formatting helpers for GeminiLLMProvider."""

import json

from geek_news.models import Cluster, NewspaperEdition, RawItem

EDITORIAL_BRAND_RULES = """Editorial & Brand Rules:
- You are writing for an AI Automation Agency (never refer to it as an "AI consulting practice").
- Target small businesses and budget-holding decision-makers (owners, founders, managing partners, controllers).
- Exclude banned developer voice tools: Retell AI, Vapi, Bland AI.
- Ground every summary strictly in the provided retrieved texts and include original source_urls.
- Rehash rule: flag is_rehash=True when a story matches a topic already covered in recent editions, and set has_material_update=True only if there is a meaningful new development (e.g., general availability, pricing, major release); otherwise set has_material_update=False."""


def _format_recent_editions(recent_editions: list[NewspaperEdition]) -> str:
    """Format recent editions into a concise reference block for deduplication."""
    if not recent_editions:
        return "No recent editions."

    lines: list[str] = []
    for edition in recent_editions:
        lines.append(f"Edition {edition.edition_date}:")
        lines.append(
            f"  Lead: {edition.lead_article.headline} | URLs: {', '.join(edition.lead_article.source_urls)}"
        )
        for brief in edition.other_news:
            lines.append(
                f"  Brief: {brief.headline} | URLs: {', '.join(brief.source_urls)}"
            )
    return "\n".join(lines)


def _format_cluster_block(cluster: Cluster, retrieved_texts: dict[str, str] | None = None) -> str:
    """Format a Cluster and optional retrieved full texts for prompt inclusion."""
    items_payload = []
    for item in cluster.items:
        entry: dict[str, str] = {
            "id": item.id,
            "title": item.title,
            "source_name": item.source_name,
            "url": item.url,
            "summary": item.summary,
        }
        if retrieved_texts is not None and item.url in retrieved_texts:
            entry["retrieved_text"] = retrieved_texts[item.url]
        items_payload.append(entry)

    if retrieved_texts is not None:
        for url in cluster.source_urls:
            if url in retrieved_texts and all(entry["url"] != url for entry in items_payload):
                items_payload.append({"url": url, "retrieved_text": retrieved_texts[url]})

    return json.dumps(
        {
            "cluster_id": cluster.id,
            "topic": cluster.topic,
            "representative_title": cluster.representative_title,
            "source_urls": cluster.source_urls,
            "items": items_payload,
        },
        indent=2,
    )


def build_refine_clusters_prompt(
    candidate_groups: list[list[RawItem]],
    recent_editions: list[NewspaperEdition],
) -> str:
    """Build the prompt for refining candidate TF-IDF groups into coherent clusters."""
    serialized_groups = [
        [
            {
                "id": item.id,
                "title": item.title,
                "source_name": item.source_name,
                "url": item.url,
                "summary": item.summary,
            }
            for item in group
        ]
        for group in candidate_groups
    ]
    recent_block = _format_recent_editions(recent_editions)

    return (
        f"{EDITORIAL_BRAND_RULES}\n\n"
        "Task: Merge or split the candidate news groups below into clean, single-topic story clusters. "
        "Each cluster must reference valid item IDs from the input.\n\n"
        f"Recent Editions:\n{recent_block}\n\n"
        f"Candidate Groups:\n{json.dumps(serialized_groups, indent=2)}\n\n"
        'Return JSON matching: {"clusters": [{"topic": str, "representative_title": str, "item_ids": [str]}]}.'
    )


def build_score_cluster_prompt(
    cluster: Cluster,
    recent_editions: list[NewspaperEdition],
) -> str:
    """Build the prompt for scoring a cluster and checking for rehashes."""
    recent_block = _format_recent_editions(recent_editions)
    cluster_block = _format_cluster_block(cluster)

    return (
        f"{EDITORIAL_BRAND_RULES}\n\n"
        "Task: Score this story cluster from 0.0 to 10.0 for an AI Automation Agency serving "
        "small businesses and budget-holding decision-makers (owners, founders, managing partners, controllers). "
        "Penalize or reject stories centered on banned developer voice tools (Retell AI, Vapi, Bland AI). "
        "Check against Recent Editions to set is_rehash and has_material_update.\n\n"
        f"Recent Editions:\n{recent_block}\n\n"
        f"Cluster:\n{cluster_block}\n\n"
        'Return JSON matching: {"score": float, "business_relevance": float, "buildability": float, '
        '"is_rehash": bool, "has_material_update": bool, "reason": str}.'
    )


def build_synthesize_edition_prompt(
    edition_date: str,
    lead_cluster: Cluster,
    supporting_clusters: list[Cluster],
    retrieved_texts: dict[str, str],
) -> str:
    """Build the prompt for synthesizing a NewspaperEdition from qualified clusters."""
    lead_block = _format_cluster_block(lead_cluster, retrieved_texts=retrieved_texts)
    supporting_blocks = [
        _format_cluster_block(cluster, retrieved_texts=retrieved_texts)
        for cluster in supporting_clusters
    ]

    return (
        f"{EDITORIAL_BRAND_RULES}\n\n"
        f"Task: Synthesize the daily NewspaperEdition for {edition_date}. "
        "Write one LeadArticle from the lead cluster and concise NewsBrief entries from the supporting clusters. "
        "Ground every factual claim strictly in the provided retrieved_text/summaries and preserve original source_urls.\n\n"
        f"Lead Cluster:\n{lead_block}\n\n"
        f"Supporting Clusters:\n{json.dumps([json.loads(b) for b in supporting_blocks], indent=2)}\n\n"
        'Return JSON matching: {"lead_article": {"headline": str, "summary": str, '
        '"business_value_angle": str, "buildable_angle": str, "source_urls": [str]}, '
        '"other_news": [{"headline": str, "summary": str, "source_urls": [str], "category": str}]}.'
    )
