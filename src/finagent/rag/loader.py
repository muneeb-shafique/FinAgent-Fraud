"""Load page-level text from AML PDFs, with optional OCR for sparse pages."""

from __future__ import annotations

import importlib.util
import logging
import os
import re
import shutil
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

from ..config import load_config, path as config_path

logger = logging.getLogger(__name__)
_HEADER_FOOTER_FRACTION = 0.12
_REPEAT_FRACTION = 0.30
_MIN_PAGE_CHARACTERS = 50


def _normalize_text(text: str) -> str:
    """Normalize Unicode while preserving column separators in table-like lines."""
    text = unicodedata.normalize("NFKC", text or "")
    text = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", text)
    normalized_lines = []
    for line in text.replace("\r", "\n").splitlines():
        line = re.sub(r" {2,}", "\t", line.strip())
        line = re.sub(r"\t+", "\t", line)
        if line:
            normalized_lines.append(line)
    return "\n".join(normalized_lines)


def _page_text(page: Any) -> str:
    """Extract page text without allowing malformed blocks to break a PDF."""
    try:
        return page.get_text("text") or ""
    except Exception:
        logger.exception("Could not extract text from PDF page")
        return ""


def _table_text(page: Any) -> str:
    """Convert detected PDF tables to explicit pipe-separated rows."""
    try:
        finder = page.find_tables()
        tables = finder.tables
    except Exception:
        return ""
    rendered = []
    for table in tables:
        try:
            rows = table.extract()
        except Exception:
            logger.debug("Could not extract a PDF table", exc_info=True)
            continue
        for row in rows or []:
            cells = [re.sub(r"\s+", " ", str(cell or "")).strip() for cell in row]
            if any(cells):
                rendered.append(" | ".join(cells))
    return "\n".join(rendered)


def _configure_tesseract(pytesseract: Any) -> None:
    """Point Tesseract at language data installed in the active Conda env."""
    if os.environ.get("TESSDATA_PREFIX"):
        return
    prefix = Path(sys.prefix)
    candidates = (
        prefix / "share" / "tessdata",
        prefix / "Library" / "share" / "tessdata",
        prefix / "share" / "tesseract-ocr" / "5" / "tessdata",
        prefix / "share" / "tesseract-ocr" / "4.00" / "tessdata",
    )
    for directory in candidates:
        if (directory / "eng.traineddata").is_file():
            os.environ["TESSDATA_PREFIX"] = str(directory)
            logger.debug("Using Tesseract language data at %s", directory)
            return


def _tesseract_available() -> bool:
    """Whether the optional Tesseract executable is available on PATH."""
    return shutil.which("tesseract") is not None


def _ocr_image_text(page: Any, page_number: int) -> str:
    """OCR substantial embedded images on mixed text/image pages if available."""
    try:
        if importlib.util.find_spec("pytesseract") is None or not _tesseract_available():
            return ""
        import pytesseract
        from PIL import Image
        from io import BytesIO

        _configure_tesseract(pytesseract)
        page_area = float(page.rect.width) * float(page.rect.height)
        if page_area <= 0:
            return ""
        extracted = []
        for image_info in page.get_images(full=True):
            xref = image_info[0]
            rects = page.get_image_rects(xref)
            visible_area = sum(float(rect.width) * float(rect.height) for rect in rects)
            if visible_area / page_area < 0.03:
                continue
            image_data = page.parent.extract_image(xref)["image"]
            with Image.open(BytesIO(image_data)) as image:
                text = pytesseract.image_to_string(image) or ""
            if text.strip():
                extracted.append(text.strip())
        return "\n".join(extracted)
    except Exception:
        logger.warning("Image OCR failed for page %s", page_number, exc_info=True)
        return ""


def _record(pdf_path: Path, root: Path, page_number: int, text: str) -> dict:
    relative = pdf_path.relative_to(root)
    return {
        "doc_name": pdf_path.stem,
        "doc_path": relative.as_posix(),
        "folder": relative.parts[0] if len(relative.parts) > 1 else "",
        "page": page_number,
        "text": _normalize_text(text),
    }


def _load_pdf_pypdf(pdf_path: Path, root: Path) -> tuple[list[dict], list[int]]:
    """Extract text as a fallback when PyMuPDF is not installed."""
    try:
        from pypdf import PdfReader

        reader = PdfReader(str(pdf_path), strict=False)
        texts = []
        for page_number, page in enumerate(reader.pages, start=1):
            try:
                text = page.extract_text(extraction_mode="layout") or ""
            except (TypeError, ValueError):
                text = page.extract_text() or ""
            texts.append(text)
            if len(text.strip()) < _MIN_PAGE_CHARACTERS:
                logger.warning(
                    "PDF page %s has fewer than %s extracted characters; "
                    "install PyMuPDF and pytesseract/Tesseract for OCR",
                    page_number, _MIN_PAGE_CHARACTERS,
                )
        candidates = []
        for text in texts:
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            candidates.append(set(lines[:2] + lines[-2:]))
        occurrences = Counter(line for page_lines in candidates for line in page_lines)
        repeated = {line.casefold() for line, count in occurrences.items()
                    if count / max(len(texts), 1) > _REPEAT_FRACTION}
        records = []
        for page_number, text in enumerate(texts, start=1):
            kept = [line for line in text.splitlines() if line.strip().casefold() not in repeated]
            records.append(_record(pdf_path, root, page_number, "\n".join(kept)))
        return records, []
    except Exception:
        logger.exception("Could not extract PDF with pypdf: %s; skipping it", pdf_path)
        return [], []


def _header_footer_lines(page: Any) -> set[str]:
    """Return text lines located in the top or bottom 12% of a page."""
    try:
        height = float(page.rect.height)
        blocks = page.get_text("blocks")
    except Exception:
        return set()
    found = set()
    for block in blocks:
        if len(block) < 5:
            continue
        try:
            y0, y1 = float(block[1]), float(block[3])
        except (TypeError, ValueError):
            continue
        if y1 <= height * _HEADER_FOOTER_FRACTION or y0 >= height * (1 - _HEADER_FOOTER_FRACTION):
            for line in str(block[4]).splitlines():
                key = _normalize_text(line).casefold()
                if key:
                    found.add(key)
    return found


def _ocr_page(page: Any, page_number: int) -> str:
    """OCR a page only when pytesseract is importable."""
    try:
        if importlib.util.find_spec("pytesseract") is None or not _tesseract_available():
            return ""
        import pytesseract
        from PIL import Image

        from io import BytesIO

        _configure_tesseract(pytesseract)
        image_bytes = page.get_pixmap().tobytes("png")
        with Image.open(BytesIO(image_bytes)) as image:
            return pytesseract.image_to_string(image) or ""
    except Exception:
        logger.warning("OCR failed for page %s", page_number, exc_info=True)
        return ""


def _load_pdf(pdf_path: Path, root: Path) -> tuple[list[dict], list[int]]:
    """Read one PDF; return page records and page numbers that used OCR."""
    try:
        import fitz
    except Exception:
        logger.warning("PyMuPDF is unavailable; using pypdf text extraction for %s", pdf_path)
        return _load_pdf_pypdf(pdf_path, root)
    try:
        document = fitz.open(str(pdf_path))
    except Exception:
        logger.exception("Could not open PDF %s; skipping it", pdf_path)
        return [], []

    page_records: list[dict] = []
    page_objects = []
    ocr_pages: list[int] = []
    try:
        for page_number, page in enumerate(document, start=1):
            text = _page_text(page)
            if len(text.strip()) < _MIN_PAGE_CHARACTERS:
                logger.warning("PDF page %s has fewer than %s characters", page_number, _MIN_PAGE_CHARACTERS)
                ocr_text = _ocr_page(page, page_number)
                if ocr_text:
                    text = ocr_text
                    ocr_pages.append(page_number)
            else:
                image_text = _ocr_image_text(page, page_number)
                if image_text:
                    text = f"{text}\n{image_text}"
                    ocr_pages.append(page_number)
            table_text = _table_text(page)
            if table_text and "|" not in text:
                text = f"{text}\n{table_text}"
            page_objects.append(page)
            page_records.append(_record(pdf_path, root, page_number, text))
    except Exception:
        logger.exception("Error while reading PDF %s; keeping pages already extracted", pdf_path)
    finally:
        try:
            document.close()
        except Exception:
            logger.debug("Could not close PDF %s", pdf_path, exc_info=True)

    # Count each candidate at most once per page. Require strictly more than 30%.
    occurrences = Counter(line for page in page_objects for line in _header_footer_lines(page))
    repeated = {line for line, count in occurrences.items() if count / max(len(page_objects), 1) > _REPEAT_FRACTION}
    if repeated:
        for record in page_records:
            record["text"] = "\n".join(
                line for line in record["text"].splitlines()
                if _normalize_text(line).casefold() not in repeated
            ).strip()
    return page_records, ocr_pages


def _documents_root() -> Path:
    """Resolve the configured RAG documents directory."""
    return config_path(load_config()["paths"]["rag_docs"])


def load_pages() -> list[dict]:
    """Load all PDF pages below the configured RAG docs directory.

    Each record contains ``doc_name``, relative ``doc_path``, top-level
    ``folder``, 1-based physical ``page``, and normalized ``text``.
    """
    root = _documents_root()
    if not root.is_dir():
        logger.warning("RAG document directory does not exist: %s", root)
        return []
    records = []
    for pdf_path in sorted(root.rglob("*.pdf")):
        pdf_records, _ = _load_pdf(pdf_path, root)
        records.extend(pdf_records)
    return records


def _print_summary(root: Path) -> None:
    """Print page, empty-page, and OCR counts for every discovered PDF."""
    pdfs = sorted(root.rglob("*.pdf")) if root.is_dir() else []
    if not pdfs:
        print(f"No PDFs found under {root}")
        return
    for pdf_path in pdfs:
        records, ocr_pages = _load_pdf(pdf_path, root)
        empty_pages = [record["page"] for record in records if len(record["text"]) < _MIN_PAGE_CHARACTERS]
        print(
            f"{pdf_path.relative_to(root).as_posix()}: pages={len(records)}, "
            f"empty_pages={empty_pages}, ocr_pages={ocr_pages}"
        )


def main() -> None:
    """CLI entry point for a per-document extraction summary."""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    _print_summary(_documents_root())


if __name__ == "__main__":
    main()
