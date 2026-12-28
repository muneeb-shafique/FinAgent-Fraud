from __future__ import annotations

import logging
import sys
from types import SimpleNamespace

from pypdf import PdfWriter

from finagent.rag import loader


class FakePage:
    def __init__(self, text, header=None):
        self.text = text
        self.rect = SimpleNamespace(height=100)
        self.header = header

    def get_text(self, kind):
        if kind == "text":
            return self.text
        if kind == "blocks":
            return [(0, 2, 80, 10, self.header, 0, 0)] if self.header else []
        raise ValueError(kind)


class FakeDocument(list):
    def close(self):
        pass


def _make_pdf(path, pages=3):
    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=200, height=300)
    with path.open("wb") as file:
        writer.write(file)


def test_load_pages_normalizes_text_removes_repeated_header_and_warns_for_sparse_page(
    tmp_path, monkeypatch, caplog
):
    root = tmp_path / "rag_docs"
    folder = root / "sbp"
    folder.mkdir(parents=True)
    pdf_path = folder / "sample.pdf"
    _make_pdf(pdf_path)
    long_text = "\ufb01nancial sus-\npicious transaction " + "supporting evidence " * 8
    fake_doc = FakeDocument([
        FakePage("Annual Header\n" + long_text, "Annual Header"),
        FakePage("Annual Header\n" + long_text, "Annual Header"),
        FakePage("tiny", None),
    ])
    monkeypatch.setitem(sys.modules, "fitz", SimpleNamespace(open=lambda _: fake_doc))
    monkeypatch.setattr(loader.importlib.util, "find_spec", lambda _: None)
    monkeypatch.setattr(loader, "_documents_root", lambda: root)

    with caplog.at_level(logging.WARNING):
        records = loader.load_pages()

    assert len(records) == 3
    assert records[0]["doc_name"] == "sample"
    assert records[0]["doc_path"] == "sbp/sample.pdf"
    assert records[0]["folder"] == "sbp"
    assert records[0]["page"] == 1
    assert "Annual Header" not in records[0]["text"]
    assert "financial suspicious transaction" in records[0]["text"]
    assert records[2]["text"] == "tiny"
    assert "page 3" in caplog.text


def test_bad_pdf_does_not_prevent_loading_other_documents(tmp_path, monkeypatch, caplog):
    root = tmp_path / "rag_docs"
    folder = root / "fmu"
    folder.mkdir(parents=True)
    bad_pdf = folder / "bad.pdf"
    bad_pdf.write_bytes(b"not a pdf")
    good_pdf = folder / "good.pdf"
    _make_pdf(good_pdf, pages=1)
    good_doc = FakeDocument([FakePage("A valid extracted page " + "details " * 8)])

    def fake_open(path):
        if str(path).endswith("bad.pdf"):
            raise RuntimeError("broken PDF")
        return good_doc

    monkeypatch.setitem(sys.modules, "fitz", SimpleNamespace(open=fake_open))
    monkeypatch.setattr(loader.importlib.util, "find_spec", lambda _: None)
    monkeypatch.setattr(loader, "_documents_root", lambda: root)

    with caplog.at_level(logging.ERROR):
        records = loader.load_pages()

    assert len(records) == 1
    assert records[0]["doc_name"] == "good"
    assert "skipping it" in caplog.text


def test_cli_prints_document_page_and_ocr_summary(tmp_path, monkeypatch, capsys):
    root = tmp_path / "rag_docs"
    folder = root / "fatf"
    folder.mkdir(parents=True)
    pdf_path = folder / "brief.pdf"
    _make_pdf(pdf_path, pages=1)
    fake_doc = FakeDocument([FakePage("short")])
    monkeypatch.setitem(sys.modules, "fitz", SimpleNamespace(open=lambda _: fake_doc))
    monkeypatch.setattr(loader.importlib.util, "find_spec", lambda _: None)

    loader._print_summary(root)

    output = capsys.readouterr().out
    assert "brief.pdf: pages=1" in output
    assert "empty_pages=[1]" in output
    assert "ocr_pages=[]" in output


def test_pypdf_fallback_keeps_physical_page_record_when_pymupdf_missing(tmp_path, monkeypatch, caplog):
    root = tmp_path / "rag_docs"
    folder = root / "law"
    folder.mkdir(parents=True)
    pdf_path = folder / "blank.pdf"
    _make_pdf(pdf_path, pages=1)
    monkeypatch.setitem(sys.modules, "fitz", None)

    records, ocr_pages = loader._load_pdf(pdf_path, root)

    assert len(records) == 1
    assert records[0]["page"] == 1
    assert records[0]["doc_path"] == "law/blank.pdf"
    assert records[0]["text"] == ""
    assert ocr_pages == []


def test_normalization_preserves_table_column_delimiters():
    assert loader._normalize_text("Column A     Column B\nvalue 1     value 2") == (
        "Column A\tColumn B\nvalue 1\tvalue 2"
    )


def test_table_extraction_serializes_cells_with_separators():
    class MockTable:
        def extract(self):
            return [["Field", "Value"], ["Record period", "Five years"]]

    class MockPage:
        def find_tables(self):
            return SimpleNamespace(tables=[MockTable()])

    assert loader._table_text(MockPage()) == "Field | Value\nRecord period | Five years"


def test_configure_tesseract_finds_conda_language_data(tmp_path, monkeypatch):
    tessdata = tmp_path / "share" / "tessdata"
    tessdata.mkdir(parents=True)
    (tessdata / "eng.traineddata").write_bytes(b"test")
    monkeypatch.setattr(loader.sys, "prefix", str(tmp_path))
    monkeypatch.delenv("TESSDATA_PREFIX", raising=False)

    loader._configure_tesseract(object())

    assert loader.os.environ["TESSDATA_PREFIX"] == str(tessdata)
