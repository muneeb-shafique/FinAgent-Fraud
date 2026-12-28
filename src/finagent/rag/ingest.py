"""Build a cached FAISS and BM25 index from configured AML PDFs."""

from __future__ import annotations

import json
import importlib.util
import logging
import re
import time
from pathlib import Path

import numpy as np

try:
    import faiss
except ImportError:  # BM25 ingestion remains available without FAISS.
    faiss = None

from ..config import load_config, path
from . import cache, chunker, embedder, loader

logger = logging.getLogger(__name__)


def _write_jsonl(path: Path, records: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    temporary.replace(path)


def _tokens(text: str) -> list[str]:
    return re.findall(r"[\w]+", text.casefold())


def _read_chunk_count(path: Path) -> int:
    with path.open(encoding="utf-8") as file:
        return sum(1 for line in file if line.strip())


def build_index() -> int:
    """Build or reuse the vector store and return the number of chunks."""
    started = time.perf_counter()
    config = load_config()
    rag_config = config.get("rag", {})
    docs_dir = path(config["paths"]["rag_docs"])
    store_dir = path(config["paths"]["vector_store"])
    chunk_size = int(rag_config.get("chunk_size", 800))
    chunk_overlap = int(rag_config.get("chunk_overlap", 120))
    model_name = str(rag_config.get("embedding_model", embedder.DEFAULT_MODEL))
    pdf_paths = sorted(docs_dir.rglob("*.pdf")) if docs_dir.is_dir() else []
    version = cache.compute_index_version(
        pdf_paths, docs_dir, model_name, chunk_size, chunk_overlap
    )
    store_dir.mkdir(parents=True, exist_ok=True)

    chunks_path = store_dir / cache.CHUNKS_FILE
    dense_available = faiss is not None
    if cache.is_cache_valid(store_dir, version, require_dense=dense_available):
        count = _read_chunk_count(chunks_path)
        print(
            f"RAG index cache hit: docs={len(pdf_paths)}, chunks={count}, "
            f"time={time.perf_counter() - started:.2f}s"
        )
        return count

    pages = loader.load_pages()
    chunks = chunker.chunk_pages(pages)
    for chunk in chunks:
        chunk.setdefault("source", chunk.get("doc_name", ""))
    if chunks and dense_available:
        try:
            vectors = np.asarray(embedder.encode_documents(
                [chunk["text"] for chunk in chunks], model_name=model_name
            ), dtype=np.float32)
            if vectors.ndim != 2 or vectors.shape[0] != len(chunks) or vectors.shape[1] == 0:
                raise ValueError("Document encoder returned an invalid embedding matrix")
            faiss.normalize_L2(vectors)
            index = faiss.IndexFlatIP(vectors.shape[1])
            index.add(vectors)
            index_tmp = store_dir / (cache.INDEX_FILE + ".tmp")
            faiss.write_index(index, str(index_tmp))
            index_tmp.replace(store_dir / cache.INDEX_FILE)
        except Exception:
            logger.warning("Dense RAG indexing unavailable; building a BM25-only index", exc_info=True)
            dense_available = False
    if not chunks or not dense_available:
        (store_dir / cache.INDEX_FILE).unlink(missing_ok=True)

    bm25_records = [
        {"chunk_id": chunk["chunk_id"], "tokens": _tokens(chunk["text"])}
        for chunk in chunks
    ]
    _write_jsonl(chunks_path, chunks)
    _write_jsonl(store_dir / cache.BM25_FILE, bm25_records)
    version_tmp = store_dir / (cache.INDEX_VERSION_FILE + ".tmp")
    version_tmp.write_text(version + "\n", encoding="utf-8")
    version_tmp.replace(store_dir / cache.INDEX_VERSION_FILE)

    elapsed = time.perf_counter() - started
    print(f"RAG index built: docs={len(pdf_paths)}, chunks={len(chunks)}, time={elapsed:.2f}s")
    return len(chunks)


if __name__ == "__main__":
    build_index()
