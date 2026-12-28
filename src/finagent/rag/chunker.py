"""Split page records into heading-aware, traceable text chunks."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping

from ..config import load_config

_HEADING_PATTERNS = (
    re.compile(r"^\s*(?:regulation|reg\.)\s+\d+[A-Za-z]?(?:\b|\s*[:.-])", re.I),
    re.compile(r"^\s*annex(?:ure|ure\s+[A-Z0-9]+)?\b", re.I),
    re.compile(r"^\s*part\s+(?:[IVXLC]+|\d+|[A-Z])\b", re.I),
    re.compile(r"^\s*(?:\d+(?:\.\d+)+\.?|\d+[.)]|\([a-z]\)|\([ivxlcdm]+\))\s+\S", re.I),
)
_TOC_LINE = re.compile(r"(?:\.{3,}|…{2,}|·{3,})\s*\d+\s*$")


def _is_heading(line: str) -> bool:
    return any(pattern.match(line) for pattern in _HEADING_PATTERNS)


def _sections(text: str) -> list[tuple[str | None, str]]:
    """Separate text at recognized headings while retaining heading lines."""
    sections: list[tuple[str | None, list[str]]] = []
    heading = None
    lines: list[str] = []
    for line in text.splitlines():
        clean = line.strip()
        if clean and _is_heading(clean):
            if lines:
                sections.append((heading, lines))
            heading = clean
            lines = []
        elif clean:
            lines.append(clean)
    if lines:
        sections.append((heading, lines))
    return [(section_heading, "\n".join(section_lines)) for section_heading, section_lines in sections]


def _is_table_line(line: str) -> bool:
    """Recognize common PDF text representations of tabular rows."""
    return "\t" in line or "|" in line or bool(re.search(r"\S {2,}\S", line))


def _units(text: str, size: int) -> list[str]:
    """Keep adjacent table rows together where they fit; retain prose lines."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    result: list[str] = []
    prose: list[str] = []
    table: list[str] = []

    def flush_prose() -> None:
        if prose:
            result.extend(prose)
            prose.clear()

    def flush_table() -> None:
        if table:
            block = "\n".join(table)
            if len(block) <= size:
                result.append(block)
            else:
                result.extend(table)
            table.clear()

    for line in lines:
        if _is_table_line(line):
            flush_prose()
            table.append(line)
        else:
            flush_table()
            prose.append(line)
    flush_prose()
    flush_table()
    return result


def _split_long_text(text: str, size: int) -> list[str]:
    """Split an oversized line or row on word boundaries when possible."""
    words = text.split()
    if not words:
        return []
    pieces: list[str] = []
    current = ""
    for word in words:
        if len(word) > size:
            if current:
                pieces.append(current)
                current = ""
            pieces.extend(word[i:i + size] for i in range(0, len(word), size))
        elif not current:
            current = word
        elif len(current) + 1 + len(word) <= size:
            current += " " + word
        else:
            pieces.append(current)
            current = word
    if current:
        pieces.append(current)
    return pieces


def _is_noise(text: str, section_heading: str | None) -> bool:
    """Drop mostly non-language text and table-of-contents entries."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if section_heading and lines and lines[0].casefold() == section_heading.casefold():
        lines = lines[1:]
    if not lines:
        return True
    lines = [line for line in lines if not re.fullmatch(r"table of contents|contents", line, re.I)]
    if not lines or all(_TOC_LINE.search(line) for line in lines):
        return True
    content = " ".join(lines)
    visible = [char for char in content if not char.isspace()]
    if not visible:
        return True
    meaningful = sum(char.isalpha() for char in visible)
    return meaningful / len(visible) < 0.45


def _overlap_tail(text: str, overlap: int) -> str:
    """Get a word-aligned suffix for the next chunk."""
    if overlap <= 0:
        return ""
    tail = text[-overlap:]
    if len(text) > overlap and " " in tail:
        tail = tail[tail.find(" ") + 1:]
    return tail


def _chunk_section(text: str, size: int, overlap: int) -> list[str]:
    """Apply a sliding size limit to section lines and table groups."""
    units: list[str] = []
    for unit in _units(text, size):
        is_table = all(_is_table_line(line) for line in unit.splitlines())
        if len(unit) > size:
            units.extend(_split_long_text(unit, size))
        elif overlap and not is_table and len(unit) > size - overlap:
            units.extend(_split_long_text(unit, max(1, size - overlap - 1)))
        else:
            units.append(unit)
    chunks: list[str] = []
    current = ""
    for unit in units:
        candidate = f"{current}\n{unit}" if current else unit
        if len(candidate) <= size:
            current = candidate
            continue
        if current:
            chunks.append(current)
            prefix = _overlap_tail(current, overlap)
            if prefix and len(prefix) + 1 + len(unit) <= size:
                current = prefix + "\n" + unit
            else:
                current = unit
        else:
            current = unit
    if current:
        chunks.append(current)
    return chunks


def _chunk_id(doc_name: str, page: int, text: str) -> str:
    """Return a deterministic SHA-256 identifier for this chunk payload."""
    payload = f"{doc_name}\0{page}\0{text}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def chunk_pages(page_records: Iterable[Mapping]) -> list[dict]:
    """Chunk loader page records using configured size and overlap.

    Each result contains ``doc_name``, ``page``, ``section_heading``,
    ``chunk_id``, and ``text``. Headings begin new chunks sections; table rows
    are kept together when their combined text fits within ``chunk_size``.
    """
    rag_config = load_config().get("rag", {})
    size = max(1, int(rag_config.get("chunk_size", 800)))
    overlap = min(max(0, int(rag_config.get("chunk_overlap", 120))), size - 1)
    result = []
    for record in page_records:
        doc_name = str(record.get("doc_name", ""))
        page = int(record.get("page", 0))
        source_text = str(record.get("text", "") or "")
        if not source_text.strip():
            continue
        for section_heading, section_text in _sections(source_text):
            for text in _chunk_section(section_text, size, overlap):
                if _is_noise(text, section_heading):
                    continue
                result.append({
                    "doc_name": doc_name,
                    **({"doc_path": str(record["doc_path"])} if record.get("doc_path") else {}),
                    **({"folder": str(record["folder"])} if record.get("folder") else {}),
                    "page": page,
                    "section_heading": section_heading,
                    "chunk_id": _chunk_id(doc_name, page, text),
                    "text": text,
                })
    return result
