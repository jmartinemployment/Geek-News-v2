"""Two-stage article context fetcher using DOM parsing with RSS fallback."""

from bs4 import BeautifulSoup
import httpx

from geek_news.models import RawItem

_NOISE_TAGS = (
    "script",
    "style",
    "noscript",
    "template",
    "svg",
    "iframe",
    "nav",
    "header",
    "footer",
    "aside",
    "form",
    "button",
)

_TEXT_CONTENT_TYPES = ("text/html", "application/xhtml+xml", "text/plain")


def _extract_dom_text(html: str) -> str:
    """Extract main readable text from HTML using BeautifulSoup + lxml (no regex)."""
    if not html or not html.strip():
        return ""

    soup = BeautifulSoup(html, "lxml")
    for tag_name in _NOISE_TAGS:
        for tag in soup.find_all(tag_name):
            tag.decompose()

    candidates = soup.find_all(["article", "main"])
    if candidates:
        container = max(
            candidates,
            key=lambda node: len(" ".join(node.get_text(separator=" ").split())),
        )
    elif soup.body is not None:
        container = soup.body
    else:
        container = soup

    return " ".join(container.get_text(separator=" ").split())


def _rss_fallback_text(item: RawItem) -> str:
    """Return the best available RSS-provided text for an item."""
    content = (item.content or "").strip()
    if content:
        return content
    return (item.summary or "").strip()


class ArticleContextFetcher:
    """Fetches article text with a primary HTTP + DOM stage and RSS fallback."""

    def __init__(self, client: httpx.AsyncClient, max_chars: int = 20_000) -> None:
        self.client = client
        self.max_chars = max_chars

    async def fetch_text(self, item: RawItem) -> tuple[str, bool]:
        """Fetch full article text for an item, falling back to RSS summary/content.

        Args:
            item: Normalized RawItem whose URL should be fetched.

        Returns:
            Tuple of `(text, used_fallback)` where `used_fallback` is True if the
            primary HTTP fetch or DOM extraction failed and RSS text was returned.
        """
        if not item.url:
            return _rss_fallback_text(item), True

        try:
            response = await self.client.get(item.url, follow_redirects=True)
            response.raise_for_status()
        except httpx.HTTPError:
            return _rss_fallback_text(item), True

        content_type = response.headers.get("content-type", "").lower()
        if content_type and not any(ct in content_type for ct in _TEXT_CONTENT_TYPES):
            return _rss_fallback_text(item), True

        if "text/plain" in content_type:
            extracted = " ".join(response.text.split())
        else:
            extracted = _extract_dom_text(response.text)

        if not extracted:
            return _rss_fallback_text(item), True

        if len(extracted) > self.max_chars:
            extracted = extracted[: self.max_chars]

        return extracted, False
