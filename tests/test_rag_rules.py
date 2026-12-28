from __future__ import annotations

import json
import logging

import faiss
import numpy as np
import yaml

from finagent.rag import ingest, retriever, cache
from finagent.rules import engine


def test_build_index_returns_zero_when_document_folder_is_empty(tmp_path, monkeypatch):
    docs = tmp_path / "docs"
    docs.mkdir()
    store = tmp_path / "store"
    monkeypatch.setattr(ingest, "load_config", lambda: {
        "paths": {"rag_docs": "docs", "vector_store": "store"},
        "rag": {"chunk_size": 20, "chunk_overlap": 2},
    })
    monkeypatch.setattr(ingest, "path", lambda name: {"docs": docs, "store": store}[name])
    monkeypatch.setattr(ingest.loader, "load_pages", lambda: [])

    assert ingest.build_index() == 0
    assert not (store / "rag_index.joblib").exists()


def test_retrieve_returns_ranked_chunks_with_citations(tmp_path, monkeypatch):
    store = tmp_path / "store"
    store.mkdir()
    texts = ["suspicious transfer account monitoring", "unrelated agriculture report"]
    index = faiss.IndexFlatIP(2)
    index.add(np.asarray([[1, 0], [0, 1]], dtype=np.float32))
    faiss.write_index(index, str(store / cache.INDEX_FILE))
    chunks = [
        {"chunk_id": "1", "doc_name": "verified-guidance", "doc_date": "2021",
         "section_heading": "Regulation 5", "page": 7, "text": texts[0]},
        {"chunk_id": "2", "doc_name": "other-document", "doc_date": "2020",
         "section_heading": "Annexure A", "page": 2, "text": texts[1]},
    ]
    corpus = [
        {"chunk_id": "1", "tokens": ["suspicious", "transfer", "account", "monitoring"]},
        {"chunk_id": "2", "tokens": ["unrelated", "agriculture", "report"]},
    ]
    for name, rows in ((cache.CHUNKS_FILE, chunks), (cache.BM25_FILE, corpus)):
        (store / name).write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    (store / cache.INDEX_VERSION_FILE).write_text("sha256:test-version\n", encoding="utf-8")
    monkeypatch.setattr(retriever, "load_config", lambda: {
        "paths": {"vector_store": "store"},
        "rag": {"min_score": 0.1, "bm25_weight": 0.25, "embedding_model": "unit-test"},
    })
    monkeypatch.setattr(retriever, "path", lambda _: store)
    encoded_queries = []
    monkeypatch.setattr(retriever.embedder, "encode_queries", lambda queries, *args: (
        encoded_queries.append(queries) or np.asarray([[1, 0]], dtype=np.float32)
    ))

    class MemoryCache(dict):
        def set(self, key, value):
            self[key] = value

    query_cache = MemoryCache()
    monkeypatch.setattr(retriever, "_query_cache", lambda _: query_cache)

    result = retriever.retrieve("suspicious transfer", top_k=1)
    assert len(result) == 1
    assert result[0].source == "verified-guidance | 2021 | Regulation 5"
    assert result[0].page == 7
    assert result[0].score == 1.0
    assert retriever.retrieve(" SUSPICIOUS   TRANSFER ", top_k=1) == result
    assert len(encoded_queries) == 1
    assert "suspicious transfer|1|sha256:test-version" in query_cache
    assert retriever.retrieve("", top_k=1) == []


def test_source_label_extracts_year_after_underscore():
    source = retriever._source_label({
        "doc_name": "SBP_AML_CFT_Regulations_2012_Annexure_II",
        "doc_path": "sbp/SBP_AML_CFT_Regulations_2012_Annexure_II.pdf",
    })

    assert source == (
        "SBP_AML_CFT_Regulations_2012_Annexure_II | 2012 | section unavailable"
    )


def test_missing_index_returns_no_results_and_warns(tmp_path, monkeypatch, caplog):
    store = tmp_path / "store"
    store.mkdir()
    monkeypatch.setattr(retriever, "load_config", lambda: {
        "paths": {"vector_store": "store"}, "rag": {},
    })
    monkeypatch.setattr(retriever, "path", lambda _: store)

    with caplog.at_level(logging.WARNING):
        results = retriever.retrieve("suspicious transaction")

    assert results == []
    assert "RAG corpus is missing" in caplog.text
    assert retriever.get_index_version() is None


def test_no_dense_or_bm25_match_returns_no_filler(tmp_path, monkeypatch):
    store = tmp_path / "store"
    store.mkdir()
    index = faiss.IndexFlatIP(2)
    index.add(np.asarray([[1, 0]], dtype=np.float32))
    faiss.write_index(index, str(store / cache.INDEX_FILE))
    chunk = {"chunk_id": "1", "doc_name": "guide", "page": 2, "text": "customer identity verification"}
    corpus = {"chunk_id": "1", "tokens": ["customer", "identity", "verification"]}
    (store / cache.CHUNKS_FILE).write_text(json.dumps(chunk) + "\n", encoding="utf-8")
    (store / cache.BM25_FILE).write_text(json.dumps(corpus) + "\n", encoding="utf-8")
    (store / cache.INDEX_VERSION_FILE).write_text("v1", encoding="utf-8")
    monkeypatch.setattr(retriever, "load_config", lambda: {
        "paths": {"vector_store": "store"},
        "rag": {"min_score": 0.35, "embedding_model": "test"},
    })
    monkeypatch.setattr(retriever, "path", lambda _: store)
    monkeypatch.setattr(retriever, "_query_cache", lambda _: None)
    monkeypatch.setattr(retriever.embedder, "encode_queries", lambda *args: np.zeros((1, 2), dtype=np.float32))

    assert retriever.retrieve("unrelated concept", top_k=3) == []


def test_evaluate_rules_uses_yaml_source_reference(tmp_path, monkeypatch):
    rules_file = tmp_path / "rules.yaml"
    rules_file.write_text(yaml.safe_dump({"rules": [
        {"id": "R2", "name": "Verified rule", "unique_senders_threshold": 2,
         "source_ref": "FMU guideline, page 3"},
    ]}), encoding="utf-8")
    monkeypatch.setattr(engine, "load_config", lambda: {"paths": {"rules": "rules"}})
    monkeypatch.setattr(engine, "path", lambda _: rules_file)
    monkeypatch.setattr(engine, "env", lambda _name, default=None: default)

    hits = engine.evaluate_rules({}, {"unique_senders_to_dest": 3})
    assert [hit.rule_id for hit in hits] == ["R2"]
    assert hits[0].source_ref == "FMU guideline, page 3"


def test_project_rule_hit_uses_verified_source(monkeypatch):
    monkeypatch.setattr(engine, "env", lambda _name, default=None: default)
    hits = engine.evaluate_rules({"amount": 1}, {"unique_senders_to_dest": 20})
    assert [hit.rule_id for hit in hits] == ["R2"]
    assert "section 4(ii), PDF p. 30" in hits[0].source_ref
    assert "project heuristic" in hits[0].source_ref
