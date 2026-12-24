"""Keyword filtering for raw news and paper items."""

from geek_news.models import RawItem


def passes_keyword_filter(
    item: RawItem, include: list[str], exclude: list[str]
) -> bool:
    """Return True if item matches include terms (when provided) and no exclude terms."""
    haystack = " ".join(
        part for part in (item.title, item.summary, item.content) if part
    ).lower()

    exclude_terms = [term.strip().lower() for term in exclude if term and term.strip()]
    if any(term in haystack for term in exclude_terms):
        return False

    include_terms = [term.strip().lower() for term in include if term and term.strip()]
    if not include_terms:
        return True

    return any(term in haystack for term in include_terms)
