"""Fingerprint PDF inputs and validate a persisted vector-store generation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

INDEX_VERSION_FILE = "index_version.txt"
INDEX_FILE = "faiss.index"
CHUNKS_FILE = "chunks.jsonl"
BM25_FILE = "bm25_corpus.jsonl"


def compute_index_version(
    pdf_paths: Iterable[Path],
    docs_root: Path,
    model_name: str,
    chunk_size: int,
    chunk_overlap: int,
) -> str:
    """Hash PDF path/content and every setting that changes index contents."""
    digest = hashlib.sha256()
    settings = {
        "model_name": model_name,
        "chunk_size": int(chunk_size),
        "chunk_overlap": int(chunk_overlap),
        "format_version": 1,
    }
    digest.update(json.dumps(settings, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    for pdf_path in sorted(Path(item) for item in pdf_paths):
        try:
            relative_path = pdf_path.relative_to(docs_root).as_posix()
        except ValueError:
            relative_path = pdf_path.name
        digest.update(b"\0" + relative_path.encode("utf-8") + b"\0")
        with pdf_path.open("rb") as file:
            for block in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(block)
    return f"sha256:{digest.hexdigest()}"


def is_cache_valid(
    store_dir: Path, expected_version: str, require_dense: bool = True
) -> bool:
    """Check index version and required metadata files before reuse."""
    store_dir = Path(store_dir)
    version_path = store_dir / INDEX_VERSION_FILE
    chunks_path = store_dir / CHUNKS_FILE
    bm25_path = store_dir / BM25_FILE
    if not version_path.is_file() or not chunks_path.is_file() or not bm25_path.is_file():
        return False
    try:
        if version_path.read_text(encoding="utf-8").strip() != expected_version:
            return False
        has_chunks = chunks_path.stat().st_size > 0
        if require_dense and has_chunks and not (store_dir / INDEX_FILE).is_file():
            return False
        return True
    except OSError:
        return False
