from __future__ import annotations

from finagent.rag import chunker


def _config(monkeypatch, size=80, overlap=15):
    monkeypatch.setattr(chunker, "load_config", lambda: {
        "rag": {"chunk_size": size, "chunk_overlap": overlap},
    })


def test_chunks_split_on_headings_and_keep_page_metadata(monkeypatch):
    _config(monkeypatch)
    pages = [{
        "doc_name": "aml-guide",
        "page": 12,
        "text": (
            "Regulation 5: Customer checks\n"
            "Reporting entities must verify customer identity before providing service.\n"
            "Annexure A\n"
            "This annexure describes the records that entities must retain."
        ),
    }]

    chunks = chunker.chunk_pages(pages)

    assert [chunk["section_heading"] for chunk in chunks] == [
        "Regulation 5: Customer checks", "Annexure A",
    ]
    assert all(chunk["doc_name"] == "aml-guide" and chunk["page"] == 12 for chunk in chunks)
    assert "Reporting entities" in chunks[0]["text"]


def test_size_overlap_and_ids_are_stable(monkeypatch):
    _config(monkeypatch, size=60, overlap=12)
    words = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima " * 5
    record = {"doc_name": "stable", "page": 4, "text": "Part II\n" + words}

    first = chunker.chunk_pages([record])
    second = chunker.chunk_pages([record])

    assert len(first) > 2
    assert [chunk["chunk_id"] for chunk in first] == [chunk["chunk_id"] for chunk in second]
    assert all(len(chunk["text"]) <= 60 for chunk in first)
    assert any(
        left["text"].splitlines()[-1].split()[-1] in right["text"].split()
        for left, right in zip(first, first[1:])
    )


def test_drops_numeric_dot_and_contents_lines(monkeypatch):
    _config(monkeypatch, size=100, overlap=10)
    records = [
        {"doc_name": "toc", "page": 1, "text": (
            "................. 14\n"
            "12345678901234567890\n"
            "Regulation 5 .......... 22"
        )},
        {"doc_name": "toc", "page": 2, "text": "Table of Contents"},
    ]

    assert chunker.chunk_pages(records) == []


def test_keeps_small_table_rows_together(monkeypatch):
    _config(monkeypatch, size=120, overlap=20)
    table = "Obligation | Period\nCustomer records | Five years\nTransaction logs | Seven years"
    chunks = chunker.chunk_pages([{
        "doc_name": "records", "page": 3, "text": "Record retention requirements\n" + table,
    }])

    assert len(chunks) == 1
    assert "Customer records | Five years" in chunks[0]["text"]
    assert "Transaction logs | Seven years" in chunks[0]["text"]
