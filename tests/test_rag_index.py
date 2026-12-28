from __future__ import annotations

import json

import faiss
import numpy as np
from pypdf import PdfWriter

from finagent.rag import chunker, embedder, ingest, loader


_PAGE_TEXT = (
    "Reporting entities retain transaction records and verify customer identity "
    "during account opening. The sample policy describes record keeping duties."
)


def _make_pdf(path, suffix=""):
    try:
        import fitz

        document = fitz.open()
        page = document.new_page()
        page.insert_text((50, 50), _PAGE_TEXT + suffix)
        document.save(str(path))
        document.close()
        return True
    except ImportError:
        pass
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=300)
    if suffix:
        writer.add_metadata({"/Title": suffix})
    with path.open("wb") as file:
        writer.write(file)
    return False


def test_build_index_persists_faiss_bm25_and_reuses_unchanged_cache(tmp_path, monkeypatch, capsys):
    docs = tmp_path / "docs"
    folder = docs / "fmu"
    folder.mkdir(parents=True)
    pdf_path = folder / "tiny.pdf"
    _make_pdf(pdf_path)
    store = tmp_path / "vector_store"
    config = {
        "paths": {"rag_docs": "docs", "vector_store": "store"},
        "rag": {
            "chunk_size": 300,
            "chunk_overlap": 30,
            "embedding_model": "unit-test-model",
            "min_score": 0.1,
            "bm25_weight": 0.25,
        },
    }
    path_map = {"docs": docs, "store": store}
    monkeypatch.setattr(ingest, "load_config", lambda: config)
    monkeypatch.setattr(ingest, "path", lambda name: path_map[name])
    monkeypatch.setattr(chunker, "load_config", lambda: config)
    monkeypatch.setattr(
        ingest.importlib.util,
        "find_spec",
        lambda name: object() if name in {"sentence_transformers", "torch"} else None,
    )
    monkeypatch.setattr(loader, "load_pages", lambda: [{
        "doc_name": "tiny",
        "doc_path": "fmu/tiny.pdf",
        "folder": "fmu",
        "page": 1,
        "text": _PAGE_TEXT,
    }])
    calls = []

    def fake_encode(texts, model_name=None):
        calls.append((list(texts), model_name))
        return np.tile(np.asarray([[1.0, 0.0]], dtype=np.float32), (len(texts), 1))

    monkeypatch.setattr(ingest.embedder, "encode_documents", fake_encode)

    assert ingest.build_index() == 1
    assert len(calls) == 1
    assert (store / "faiss.index").is_file()
    assert (store / "chunks.jsonl").is_file()
    assert (store / "bm25_corpus.jsonl").is_file()
    assert (store / "index_version.txt").read_text(encoding="utf-8").startswith("sha256:")
    assert faiss.read_index(str(store / "faiss.index")).ntotal == 1
    chunk = json.loads((store / "chunks.jsonl").read_text(encoding="utf-8").strip())
    assert chunk["doc_path"] == "fmu/tiny.pdf"
    assert chunk["folder"] == "fmu"
    assert json.loads((store / "bm25_corpus.jsonl").read_text(encoding="utf-8"))["tokens"]

    assert ingest.build_index() == 1
    assert len(calls) == 1
    assert "cache hit" in capsys.readouterr().out.lower()

    _make_pdf(pdf_path, " Additional guidance.")
    assert ingest.build_index() == 1
    assert len(calls) == 2


def test_embedder_uses_no_document_prefix_and_bge_query_prefix(monkeypatch):
    calls = []

    class FakeModel:
        def encode(self, texts, **kwargs):
            calls.append((texts, kwargs))
            return np.asarray([[1.0, 0.0]] * len(texts), dtype=np.float32)

    monkeypatch.setattr(embedder, "_model", lambda name: FakeModel())

    embedder.encode_documents(["document body"], model_name="BAAI/bge-small-en-v1.5", batch_size=8)
    embedder.encode_queries(["find a passage"], model_name="BAAI/bge-small-en-v1.5", batch_size=4)

    assert calls[0][0] == ["document body"]
    assert calls[1][0] == [embedder.QUERY_PREFIX + "find a passage"]
    assert calls[0][1]["normalize_embeddings"] is True
    assert calls[0][1]["batch_size"] == 8
    assert calls[1][1]["batch_size"] == 4
