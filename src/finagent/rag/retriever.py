"""Hybrid dense and BM25 retrieval with Reciprocal Rank Fusion."""

from __future__ import annotations

import json
import logging
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

try:
    import faiss
except ImportError:  # BM25 remains available when the optional dense stack is absent.
    faiss = None
import numpy as np

from ..config import load_config, path
from ..schemas import RetrievedChunk
from . import cache, embedder

logger = logging.getLogger(__name__)
_RRF_K = 60
_cache_warning_logged = False
_DATE_RE = re.compile(r"(?<!\d)((?:19|20)\d{2}(?:[-_/](?:0[1-9]|1[0-2])(?:[-_/](?:0[1-9]|[12]\d|3[01]))?)?)(?!\d)")


def get_index_version() -> str | None:
    """Return the persisted vector-store version, or None if it is absent."""
    config = load_config()
    version_path = path(config["paths"]["vector_store"]) / cache.INDEX_VERSION_FILE
    try:
        version = version_path.read_text(encoding="utf-8").strip()
        return version or None
    except OSError:
        return None


@lru_cache(maxsize=4)
def _query_cache(cache_dir: str):
    """Open the diskcache database, returning None if diskcache is unavailable."""
    global _cache_warning_logged
    try:
        from diskcache import Cache

        return Cache(cache_dir)
    except ImportError:
        if not _cache_warning_logged:
            logger.warning("diskcache is not installed; RAG query caching is disabled")
            _cache_warning_logged = True
        return None


def _read_jsonl(file_path: Path) -> list[dict]:
    with file_path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def _bm25_scores(query_tokens: list[str], corpus: list[dict]) -> list[float]:
    if not corpus or not query_tokens:
        return [0.0] * len(corpus)
    token_lists = [record["tokens"] for record in corpus]
    lengths = [len(tokens) for tokens in token_lists]
    average_length = sum(lengths) / len(lengths) or 1.0
    document_frequency = Counter(token for tokens in token_lists for token in set(tokens))
    scores = []
    for tokens, length in zip(token_lists, lengths):
        frequencies = Counter(tokens)
        score = 0.0
        for token in query_tokens:
            frequency = frequencies[token]
            if not frequency:
                continue
            df = document_frequency[token]
            inverse_frequency = math.log(1 + (len(corpus) - df + 0.5) / (df + 0.5))
            denominator = frequency + 1.5 * (1 - 0.75 + 0.75 * length / average_length)
            score += inverse_frequency * frequency * 2.5 / denominator
        scores.append(score)
    return scores


def _source_label(chunk: dict) -> str:
    """Format document name, available publication date, and section citation."""
    doc_name = str(chunk.get("doc_name") or chunk.get("source") or "Unknown document")
    date = chunk.get("doc_date") or chunk.get("date")
    if not date:
        date_match = _DATE_RE.search(f"{doc_name} {chunk.get('doc_path', '')}")
        date = date_match.group(1) if date_match else "date unavailable"
    section = str(chunk.get("section_heading") or "section unavailable")
    return f"{doc_name} | {date} | {section}"


def _load_results(query: str, top_k: int, index_version: str, rag_config: dict, store_dir: Path):
    index_path = store_dir / cache.INDEX_FILE
    chunks_path = store_dir / cache.CHUNKS_FILE
    corpus_path = store_dir / cache.BM25_FILE
    if not chunks_path.is_file() or not corpus_path.is_file():
        logger.warning("RAG corpus files are missing; retrieval returns no results")
        return []

    try:
        chunks = _read_jsonl(chunks_path)
        corpus = _read_jsonl(corpus_path)
        if not chunks or len(corpus) != len(chunks):
            logger.warning("RAG corpus is empty or inconsistent")
            return []

        min_score = max(0.0, float(rag_config.get("min_score", 0.35)))
        model_name = str(rag_config.get("embedding_model", embedder.DEFAULT_MODEL))
        dense_values, dense_rows = None, None
        if faiss is not None and index_path.is_file():
            try:
                index = faiss.read_index(str(index_path))
                query_vector = np.asarray(embedder.encode_queries([query], model_name), dtype=np.float32)
                if query_vector.ndim == 2 and query_vector.shape == (1, index.d):
                    faiss.normalize_L2(query_vector)
                    dense_values, dense_rows = index.search(query_vector, index.ntotal)
            except Exception:
                logger.warning("Dense RAG search unavailable; using BM25", exc_info=True)
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        logger.exception("Could not read RAG corpus")
        return []

    # Keep only semantically relevant dense candidates; FAISS returns every row.
    dense_ranked = []
    if dense_values is not None:
        for score, row in zip(dense_values[0], dense_rows[0]):
            if row >= 0 and float(score) >= min_score:
                dense_ranked.append(int(row))

    query_tokens = re.findall(r"[\w]+", query.casefold())
    lexical_scores = _bm25_scores(query_tokens, corpus)
    chunk_row_by_id = {str(chunk.get("chunk_id")): row for row, chunk in enumerate(chunks)}
    lexical_ranked = [
        row for _, row in sorted(
            (
                (score, chunk_row_by_id.get(str(record.get("chunk_id")), -1))
                for record, score in zip(corpus, lexical_scores)
                if score > 0
            ),
            key=lambda pair: (-pair[0], pair[1]),
        )
        if row >= 0
    ]

    fused_scores: dict[int, float] = {}
    for rank, row in enumerate(dense_ranked, start=1):
        fused_scores[row] = fused_scores.get(row, 0.0) + 1 / (_RRF_K + rank)
    for rank, row in enumerate(lexical_ranked, start=1):
        fused_scores[row] = fused_scores.get(row, 0.0) + 1 / (_RRF_K + rank)
    if not fused_scores:
        return []

    # Normalize two rank lists to a [0, 1] scale for rag.min_score.
    max_rrf = 2 / (_RRF_K + 1)
    ranked_rows = sorted(fused_scores, key=lambda row: (-fused_scores[row], row))
    results = []
    for row in ranked_rows:
        score = fused_scores[row] / max_rrf
        if score < min_score:
            continue
        chunk = chunks[row]
        results.append(RetrievedChunk(
            source=_source_label(chunk),
            page=chunk.get("page"),
            text=str(chunk["text"]),
            score=float(score),
        ))
        if len(results) >= top_k:
            break
    return results


def retrieve(query: str, top_k: int = 4) -> list[RetrievedChunk]:
    """Return relevant dense/BM25 results fused by Reciprocal Rank Fusion."""
    if not isinstance(query, str) or not query.strip() or top_k <= 0:
        return []

    config = load_config()
    rag_config = config.get("rag", {})
    store_dir = path(config["paths"]["vector_store"])
    index_version = get_index_version()
    index_path = store_dir / cache.INDEX_FILE
    chunks_path = store_dir / cache.CHUNKS_FILE
    corpus_path = store_dir / cache.BM25_FILE
    version_path = store_dir / cache.INDEX_VERSION_FILE
    if not chunks_path.is_file() or not corpus_path.is_file():
        logger.warning("RAG corpus is missing; returning no results")
        return []
    if index_version is None:
        index_version = "bm25-only"

    normalized_query = " ".join(query.casefold().split())
    cache_dir = str(store_dir / "query_cache")
    query_cache = _query_cache(cache_dir)
    cache_key = f"{normalized_query}|{top_k}|{index_version}"
    if query_cache is not None:
        try:
            cached = query_cache.get(cache_key)
            if cached is not None:
                return [RetrievedChunk(**item) for item in cached]
        except Exception:
            logger.warning("Could not read RAG query cache", exc_info=True)

    results = _load_results(normalized_query, top_k, index_version, rag_config, store_dir)
    if query_cache is not None:
        try:
            query_cache.set(cache_key, [item.model_dump() for item in results])
        except Exception:
            logger.warning("Could not write RAG query cache", exc_info=True)
    return results
