"""Verify quoted evidence against indexed document chunks."""

from __future__ import annotations

import json
import logging
import unicodedata
from pathlib import Path

from ..config import load_config, path
from . import cache

logger = logging.getLogger(__name__)


def _normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _source_matches(source: str, chunk: dict) -> bool:
    requested = _normalize(source)
    candidates = {
        _normalize(str(chunk.get("doc_name", ""))),
        _normalize(str(chunk.get("source", ""))),
        _normalize(str(chunk.get("doc_path", ""))),
    }
    # Retriever citations use: document name | date | section.
    candidates.add(_normalize(str(chunk.get("doc_name", "")) + " | " +
                              str(chunk.get("doc_date", chunk.get("date", "date unavailable"))) + " | " +
                              str(chunk.get("section_heading", "section unavailable"))))
    return requested in candidates or requested.split(" | ", 1)[0] in candidates


def verify_quote(source: str, page: int, quote: str) -> bool:
    """Check whether normalized quote text occurs in a stored chunk.

    Matching is constrained to the supplied source and physical PDF page.
    Missing or unreadable indexes produce ``False`` rather than an exception.
    """
    if not isinstance(source, str) or not source.strip() or not isinstance(quote, str) or not quote.strip():
        return False
    try:
        physical_page = int(page)
    except (TypeError, ValueError):
        return False
    if physical_page < 1:
        return False

    config = load_config()
    chunks_path = path(config["paths"]["vector_store"]) / cache.CHUNKS_FILE
    if not chunks_path.is_file():
        return False
    normalized_quote = _normalize(quote)
    try:
        with chunks_path.open(encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue
                chunk = json.loads(line)
                if int(chunk.get("page", -1)) != physical_page or not _source_matches(source, chunk):
                    continue
                if normalized_quote in _normalize(str(chunk.get("text", ""))):
                    return True
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        logger.exception("Could not verify quote against the RAG chunk store")
        return False
    return False
