from __future__ import annotations

import csv
import json

import numpy as np
import yaml

from finagent.rag import cache, embedder, eval_retrieval


def test_evaluation_compares_models_and_methods_and_saves_csv(tmp_path, monkeypatch):
    store = tmp_path / "store"
    store.mkdir()
    chunks = [
        {"chunk_id": "a1", "doc_name": "guide-a", "page": 1, "text": "customer identity verification"},
        {"chunk_id": "a2", "doc_name": "guide-a", "page": 1, "text": "verify the identity of customer"},
        {"chunk_id": "b1", "doc_name": "guide-b", "page": 2, "text": "merchant account transfers"},
    ]
    corpus = [
        {"chunk_id": "a1", "tokens": ["customer", "identity", "verification"]},
        {"chunk_id": "a2", "tokens": ["verify", "identity", "customer"]},
        {"chunk_id": "b1", "tokens": ["merchant", "account", "transfers"]},
    ]
    for filename, records in ((cache.CHUNKS_FILE, chunks), (cache.BM25_FILE, corpus)):
        (store / filename).write_text(
            "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
        )
    query_file = tmp_path / "queries.yaml"
    query_file.write_text(yaml.safe_dump([{
        "query": "customer identity",
        "expected_doc": "guide-a.pdf",
        "expected_pages": [1],
    }]), encoding="utf-8")
    output_file = tmp_path / "reports" / "metrics.csv"
    config = {"paths": {"vector_store": "store", "reports": "reports"}, "rag": {}}
    monkeypatch.setattr(eval_retrieval, "load_config", lambda: config)
    monkeypatch.setattr(eval_retrieval, "path", lambda _: store)

    def fake_documents(texts, model_name):
        if model_name == "model-a":
            return np.asarray([[1, 0], [0.8, 0.2], [0, 1]], dtype=np.float32)
        return np.asarray([[0, 1], [0, 0.8], [1, 0]], dtype=np.float32)

    monkeypatch.setattr(embedder, "encode_documents", fake_documents)
    monkeypatch.setattr(embedder, "encode_queries", lambda queries, model_name: np.asarray([[1, 0]], dtype=np.float32))

    results = eval_retrieval.run_evaluation(
        models=["model-a", "model-b"],
        methods=["dense", "bm25", "hybrid"],
        queries_path=query_file,
        output_path=output_file,
    )

    assert len(results) == 6
    assert results[0]["Recall@1"] == 1.0
    model_b_dense = next(row for row in results if row["model"] == "model-b" and row["method"] == "dense")
    assert model_b_dense["Recall@1"] == 0.0
    assert model_b_dense["Recall@4"] == 1.0
    assert model_b_dense["MRR"] == 0.5
    with output_file.open(encoding="utf-8", newline="") as file:
        csv_rows = list(csv.DictReader(file))
    assert len(csv_rows) == 6
    assert {row["method"] for row in csv_rows} == {"dense", "bm25", "hybrid"}


def test_local_eval_queries_have_labeled_documents_and_pages():
    from pathlib import Path

    path = Path("data/rules/rag_eval_queries.yaml")
    with path.open(encoding="utf-8") as file:
        entries = yaml.safe_load(file)
    assert len(entries) == 7
    queries = eval_retrieval._valid_queries(path)
    assert len(queries) == 7
    assert all(query["expected_pages"] for query in queries)
