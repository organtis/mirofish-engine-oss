"""
Research sources sent as JSON by the calling service, instead of uploaded files.

Mirai app fork, 2026-11-16 (see MODIFICATIONS.md). Each source keeps its number, url
and publication date. Chunks never span two sources, and every chunk carries its
source's provenance into the Zep episode metadata, so graph facts can be traced back to
the page they came from.
"""

import re
from datetime import datetime
from typing import Any, Dict, List, Tuple
from urllib.parse import urlparse

from .text_processor import TextProcessor

MAX_SOURCES = 50
MAX_SOURCE_NUMBER = 1000
MAX_SOURCE_TEXT_CHARS = 200_000
# Bounds the paid work per request (ontology prompt, Zep episodes), not just its size.
MAX_TOTAL_TEXT_CHARS = 1_000_000
MAX_TITLE_CHARS = 300
MAX_URL_CHARS = 2048


def _valid_date(value: str) -> bool:
    try:
        datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return False
    return re.match(r"^\d{4}-\d{2}-\d{2}", value) is not None


def _valid_url(value: str) -> bool:
    if len(value) > MAX_URL_CHARS or re.search(r"\s", value):
        return False
    try:
        parsed = urlparse(value)
    except ValueError:  # e.g. a broken IPv6 host
        return False
    return parsed.scheme.lower() in ("http", "https") and bool(parsed.netloc)


class SourceValidationError(ValueError):
    """A malformed sources payload. Messages never include source text."""


def parse_sources(payload: Any) -> List[Dict[str, Any]]:
    """Validates and normalises the `sources` list from a JSON ontology request."""
    if not isinstance(payload, list) or not payload:
        raise SourceValidationError("sources must be a non-empty list")
    if len(payload) > MAX_SOURCES:
        raise SourceValidationError(f"at most {MAX_SOURCES} sources")
    seen = set()
    sources = []
    total_chars = 0
    for index, item in enumerate(payload):
        where = f"sources[{index}]"
        if not isinstance(item, dict):
            raise SourceValidationError(f"{where} must be an object")
        number = item.get("number")
        if (
            not isinstance(number, int)
            or isinstance(number, bool)
            or not 1 <= number <= MAX_SOURCE_NUMBER
        ):
            raise SourceValidationError(
                f"{where}.number must be an integer from 1 to {MAX_SOURCE_NUMBER}"
            )
        if number in seen:
            raise SourceValidationError(f"{where}.number is repeated")
        seen.add(number)
        url = item.get("url")
        if not isinstance(url, str) or not _valid_url(url):
            raise SourceValidationError(f"{where}.url must be an http(s) url")
        title = item.get("title")
        if not isinstance(title, str) or not title.strip():
            raise SourceValidationError(f"{where}.title is required")
        published_at = item.get("published_at")
        if published_at is not None and (
            not isinstance(published_at, str) or not _valid_date(published_at)
        ):
            raise SourceValidationError(f"{where}.published_at must be an ISO date or null")
        text = item.get("text")
        if not isinstance(text, str) or not text.strip():
            raise SourceValidationError(f"{where}.text is required")
        if len(text) > MAX_SOURCE_TEXT_CHARS:
            raise SourceValidationError(f"{where}.text is too long")
        total_chars += len(text)
        if total_chars > MAX_TOTAL_TEXT_CHARS:
            raise SourceValidationError("sources text is too long in total")
        sources.append({
            "number": number,
            "url": url,
            # One line: the title goes into prompt headers.
            "title": " ".join(title.split())[:MAX_TITLE_CHARS],
            "published_at": published_at,
            "text": TextProcessor.preprocess_text(text),
        })
    return sorted(sources, key=lambda s: s["number"])


def source_header(source: Dict[str, Any]) -> str:
    date = f", published {source['published_at'][:10]}" if source.get("published_at") else ""
    return f"[Source {source['number']}] {source['title']} ({source['url']}{date})"


def document_text(source: Dict[str, Any]) -> str:
    """One source as a document for the ontology step, with its header."""
    return f"{source_header(source)}\n{source['text']}"


def chunk_sources(
    sources: List[Dict[str, Any]],
    chunk_size: int,
    overlap: int,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """Chunks per source, each with its provenance metadata (same order).

    Provenance lives only in the metadata: a "[Source N]" label in the text would be
    extracted by Zep as an entity. A missing date is left out, because Zep documents
    episode metadata values as strings, numbers, booleans or arrays, not null.
    """
    chunks: List[str] = []
    metadata: List[Dict[str, Any]] = []
    for source in sources:
        meta: Dict[str, Any] = {"source_number": source["number"], "source_url": source["url"]}
        if source.get("published_at"):
            meta["source_published_at"] = source["published_at"]
        for piece in TextProcessor.split_text(source["text"], chunk_size=chunk_size, overlap=overlap):
            chunks.append(piece)
            metadata.append(dict(meta))
    return chunks, metadata
