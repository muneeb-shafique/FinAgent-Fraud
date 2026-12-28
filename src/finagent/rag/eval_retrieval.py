"""Evaluate retrieval models and ranking strategies on labeled RAG queries."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
from pathlib import Path

import numpy as np
import yaml

from ..config import load_config, path
from . import cache, embedder, retriever

logger = logging.getLogger(__name__)
_RRF_K = 60
_METHODS = ("dense", "bm25", "hybrid")


def _read_jsonl(file_path: Path) -> list[dict]:
    with file_path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def _doc_key(name: str) -> str:
    stem = Path(str(name).replace("\\", "/")).stem
    return re.sub(r"[^a-z0-9]+", "", stem.casefold())


def _valid_queries(file_path: Path) -> list[dict]:
    with file_path.open(encoding="utf-8") as file:
        raw = yaml.safe_load(file) or []
    if not isinstance(raw, list):
        raise ValueError("Retrieval evaluation YAML must contain a list of query entries")
    valid = []
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        query = entry.get("query")
        expected_doc = entry.get("expected_doc")
        expected_pages = entry.get("expected_pages")
        if (not isinstance(query, str) or not query.strip()
                or not isinstance(expected_doc, str) or not expected_doc.strip()
                or "TODO" in expected_doc.upper() or "TODO" in query.upper()
                or not isinstance(expected_pages, list) or not expected_pages):
            continue
        try:
            pages = sorted({int(page) for page in expected_pages if int(page) > 0})
        except (TypeError, ValueError):
            continue
        if pages:
            valid.append({"query": query.strip(), "expected_doc": expected_doc, "expected_pages": pages})
    return valid


def _rank_dense(query_vector: np.ndarray, document_vectors: np.ndarray) -> list[int]:
    scores = (document_vectors @ query_vector).ravel()
    return sorted(range(len(scores)), key=lambda row: (-float(scores[row]), row))


def _rank_bm25(query: str, corpus: list[dict]) -> list[int]:
    scores = retriever._bm25_scores(re.findall(r"[\w]+", query.casefold()), corpus)
    return sorted(
        (row for row, score in enumerate(scores) if score > 0),
        key=lambda row: (-scores[row], row),
    )


def _rank_hybrid(dense_rows: list[int], bm25_rows: list[int]) -> list[int]:
    fused: dict[int, float] = {}
    for rank, row in enumerate(dense_rows, start=1):
        fused[row] = fused.get(row, 0.0) + 1 / (_RRF_K + rank)
    for rank, row in enumerate(bm25_rows, start=1):
        fused[row] = fused.get(row, 0.0) + 1 / (_RRF_K + rank)
    return sorted(fused, key=lambda row: (-fused[row], row))


def _page_ranking(rows: list[int], chunks: list[dict]) -> list[tuple[str, int]]:
    ranked_pages = []
    seen = set()
    for row in rows:
        chunk = chunks[row]
        doc = chunk.get("doc_name") or chunk.get("doc_path") or chunk.get("source", "")
        try:
            page = int(chunk["page"])
        except (KeyError, TypeError, ValueError):
            continue
        key = (_doc_key(str(doc)), page)
        if key not in seen:
            seen.add(key)
            ranked_pages.append(key)
    return ranked_pages


def _query_metrics(ranking: list[tuple[str, int]], expected_doc: str, expected_pages: list[int]) -> dict:
    expected = {(_doc_key(expected_doc), page) for page in expected_pages}
    top_hits = {k: len(expected.intersection(ranking[:k])) / len(expected) for k in (1, 4, 8)}
    reciprocal_rank = next(
        (1 / rank for rank, item in enumerate(ranking, start=1) if item in expected), 0.0
    )
    return {"Recall@1": top_hits[1], "Recall@4": top_hits[4], "Recall@8": top_hits[8], "MRR": reciprocal_rank}


def _save_csv(rows: list[dict], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    columns = ["model", "method", "queries", "Recall@1", "Recall@4", "Recall@8", "MRR"]
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def run_evaluation(
    models: list[str] | None = None,
    methods: list[str] | None = None,
    queries_path: Path | None = None,
    output_path: Path | None = None,
) -> list[dict]:
    """Evaluate labeled page retrieval and save aggregate metrics as CSV."""
    config = load_config()
    rag_config = config.get("rag", {})
    store_dir = path(config["paths"]["vector_store"])
    queries_path = Path(queries_path) if queries_path else path(config["paths"]["rules"]).parent / "rag_eval_queries.yaml"
    output_path = Path(output_path) if output_path else path(config["paths"]["reports"]) / "rag_retrieval_eval.csv"
    selected_models = models or [str(rag_config.get("embedding_model", embedder.DEFAULT_MODEL))]
    selected_methods = methods or list(_METHODS)
    unknown_methods = sorted(set(selected_methods) - set(_METHODS))
    if unknown_methods:
        raise ValueError(f"Unknown retrieval methods: {', '.join(unknown_methods)}")

    chunks_path = store_dir / cache.CHUNKS_FILE
    corpus_path = store_dir / cache.BM25_FILE
    if not chunks_path.is_file() or not corpus_path.is_file():
        raise FileNotFoundError(f"RAG chunks or BM25 corpus missing under {store_dir}; build the index first")
    chunks = _read_jsonl(chunks_path)
    corpus_records = _read_jsonl(corpus_path)
    corpus_by_id = {str(item.get("chunk_id")): item for item in corpus_records}
    corpus = [corpus_by_id.get(str(chunk.get("chunk_id")), {"tokens": []}) for chunk in chunks]
    queries = _valid_queries(queries_path)
    if not queries:
        logger.warning("No labeled retrieval queries found; TODO entries are skipped")

    summaries = []
    for model_name in selected_models:
        needs_dense = any(method in {"dense", "hybrid"} for method in selected_methods)
        if needs_dense and chunks:
            document_vectors = np.asarray(embedder.encode_documents(
                [str(chunk.get("text", "")) for chunk in chunks], model_name=model_name
            ), dtype=np.float32)
            if document_vectors.ndim != 2 or document_vectors.shape[0] != len(chunks):
                raise ValueError(f"Invalid document embeddings for model {model_name}")
            norms = np.linalg.norm(document_vectors, axis=1, keepdims=True)
            document_vectors = document_vectors / np.maximum(norms, 1e-12)
        else:
            document_vectors = np.empty((len(chunks), 0), dtype=np.float32)

        per_method = {method: [] for method in selected_methods}
        for query in queries:
            dense_rows = []
            if needs_dense and chunks:
                query_vector = np.asarray(embedder.encode_queries(
                    [query["query"]], model_name=model_name
                ), dtype=np.float32)
                if query_vector.ndim != 2 or query_vector.shape[0] != 1 or query_vector.shape[1] != document_vectors.shape[1]:
                    raise ValueError(f"Invalid query embedding for model {model_name}")
                query_vector /= max(float(np.linalg.norm(query_vector)), 1e-12)
                dense_rows = _rank_dense(query_vector[0], document_vectors)
            bm25_rows = _rank_bm25(query["query"], corpus)
            ranked_by_method = {
                "dense": dense_rows,
                "bm25": bm25_rows,
                "hybrid": _rank_hybrid(dense_rows, bm25_rows),
            }
            for method in selected_methods:
                pages = _page_ranking(ranked_by_method[method], chunks)
                per_method[method].append(_query_metrics(pages, query["expected_doc"], query["expected_pages"]))

        for method, values in per_method.items():
            count = len(values)
            summaries.append({
                "model": model_name,
                "method": method,
                "queries": count,
                "Recall@1": sum(row["Recall@1"] for row in values) / count if count else 0.0,
                "Recall@4": sum(row["Recall@4"] for row in values) / count if count else 0.0,
                "Recall@8": sum(row["Recall@8"] for row in values) / count if count else 0.0,
                "MRR": sum(row["MRR"] for row in values) / count if count else 0.0,
            })
    _save_csv(summaries, output_path)
    print(f"Saved retrieval evaluation for {len(queries)} queries to {output_path}")
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", help="Embedding model names to compare")
    parser.add_argument("--methods", nargs="+", choices=_METHODS, help="Ranking methods to compare")
    parser.add_argument("--queries", type=Path, help="Labeled query YAML path")
    parser.add_argument("--output", type=Path, help="CSV destination (default: outputs/reports/rag_retrieval_eval.csv)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    run_evaluation(args.models, args.methods, args.queries, args.output)


if __name__ == "__main__":
    main()
