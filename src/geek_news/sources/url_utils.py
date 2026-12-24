"""URL canonicalization and deterministic hashing utilities."""

import hashlib
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

_TRACKING_EXACT_PARAMS = frozenset(
    {
        "fbclid",
        "gclid",
        "dclid",
        "gbraid",
        "wbraid",
        "msclkid",
        "mc_cid",
        "mc_eid",
        "mkt_tok",
        "yclid",
        "_hsenc",
        "_hsmi",
        "igshid",
        "ref_src",
        "ref_url",
        "spm",
        "vero_conv",
        "vero_id",
    }
)


def _is_tracking_param(key: str) -> bool:
    lowered = key.lower()
    return lowered.startswith("utm_") or lowered in _TRACKING_EXACT_PARAMS


def canonicalize_url(url: str) -> str:
    """Normalize a URL by removing tracking query params, fragments, default ports, and trailing slashes."""
    raw = url.strip()
    if not raw:
        return ""

    parts = urlsplit(raw)
    scheme = parts.scheme.lower()
    hostname = (parts.hostname or "").lower()
    port = parts.port

    if not hostname:
        netloc = ""
    else:
        host_part = (
            f"[{hostname}]"
            if ":" in hostname and not hostname.startswith("[")
            else hostname
        )
        if port is not None and not (
            (scheme == "http" and port == 80) or (scheme == "https" and port == 443)
        ):
            netloc = f"{host_part}:{port}"
        else:
            netloc = host_part

    path = parts.path.rstrip("/")

    filtered_query = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if not _is_tracking_param(k)
    ]
    filtered_query.sort()
    query = urlencode(filtered_query, doseq=True)

    return urlunsplit((scheme, netloc, path, query, ""))


def url_hash(canonical_url: str) -> str:
    """Return a deterministic SHA-256 hex digest for a canonical URL."""
    return hashlib.sha256(canonical_url.encode("utf-8")).hexdigest()
