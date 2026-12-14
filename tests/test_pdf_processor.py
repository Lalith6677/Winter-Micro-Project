"""Tests for PDF validation, extraction, cleaning, and error handling."""

from __future__ import annotations

import pymupdf
import pytest

from modules.pdf_processor import (
    CorruptedPDFError,
    EmptyPDFError,
    EncryptedPDFError,
    ScannedPDFError,
    clean_text,
    extract_text_from_pdf,
)
from utils.helpers import FileValidationError, safe_temp_pdf


def _build_pdf_bytes(pages_text: list[str], encrypt_password: str | None = None) -> bytes:
    """Create a valid PDF in memory with the specified page texts."""
    doc = pymupdf.open()
    try:
        for text in pages_text:
            page = doc.new_page()
            if text:
                page.insert_text((72, 72), text, fontsize=11)
        if encrypt_password:
            return doc.tobytes(
                encryption=pymupdf.PDF_ENCRYPT_AES_256,
                user_pw=encrypt_password,
                owner_pw=encrypt_password,
            )
        return doc.tobytes()
    finally:
        doc.close()


def _build_image_only_pdf_bytes() -> bytes:
    """Create a PDF containing an embedded raster image and zero text (simulating a scan)."""
    doc = pymupdf.open()
    try:
        page = doc.new_page()
        pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 100, 100), False)
        pixmap.clear_with(255)
        page.insert_image(pymupdf.Rect(50, 50, 150, 150), pixmap=pixmap)
        return doc.tobytes()
    finally:
        doc.close()


def test_extract_valid_single_and_multi_page_pdf() -> None:
    """Scenario 1 & 5: Valid multi-page PDF extracts cleaned text with page numbers."""
    pdf_bytes = _build_pdf_bytes(
        [
            "Page one covers neural networks and gradient descent.",
            "Page two covers FAISS vector similarity search and indexing.",
            "Page three summarizes evaluation metrics.",
        ]
    )
    progress_calls: list[tuple[int, int]] = []
    result = extract_text_from_pdf(
        file_bytes=pdf_bytes,
        filename="ml_guide.pdf",
        progress_callback=lambda cur, tot: progress_calls.append((cur, tot)),
    )

    assert result.filename == "ml_guide.pdf"
    assert result.total_pages == 3
    assert result.extracted_pages == 3
    assert [p.page_number for p in result.pages] == [1, 2, 3]
    assert "neural networks" in result.pages[0].text
    assert "FAISS vector similarity" in result.pages[1].text
    assert progress_calls == [(1, 3), (2, 3), (3, 3)]


def test_reject_invalid_file_extension_and_non_pdf_bytes() -> None:
    """Scenario 3: Reject invalid file extensions and spoofed PDFs."""
    with pytest.raises(FileValidationError, match="Only PDF"):
        extract_text_from_pdf(b"plain text data", "notes.txt")

    with pytest.raises(FileValidationError, match="valid PDF"):
        extract_text_from_pdf(b"not actually a pdf", "fake.pdf")

    with pytest.raises(FileValidationError, match="empty"):
        extract_text_from_pdf(b"", "zero.pdf")


def test_reject_corrupted_pdf() -> None:
    """Corrupted PDF bytes with PDF header raise CorruptedPDFError."""
    corrupted = b"%PDF-1.7\n%corrupted-stream-bytes-invalid-xref"
    with pytest.raises(CorruptedPDFError):
        extract_text_from_pdf(corrupted, "broken.pdf")


def test_reject_empty_pdf() -> None:
    """Scenario 4: A PDF with blank pages and no text/images raises EmptyPDFError."""
    empty_pdf = _build_pdf_bytes([""])
    with pytest.raises(EmptyPDFError, match="no extractable text"):
        extract_text_from_pdf(empty_pdf, "blank.pdf")


def test_detect_scanned_pdf_requires_ocr() -> None:
    """Image-only PDFs raise ScannedPDFError mentioning OCR."""
    scanned_pdf = _build_image_only_pdf_bytes()
    with pytest.raises(ScannedPDFError, match="OCR"):
        extract_text_from_pdf(scanned_pdf, "scanned_invoice.pdf")


def test_mixed_image_and_text_pdf_succeeds() -> None:
    """PDFs with some image-only pages and some text pages still index their text."""
    doc = pymupdf.open()
    try:
        p1 = doc.new_page()
        pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 100, 100), False)
        pixmap.clear_with(255)
        p1.insert_image(pymupdf.Rect(50, 50, 150, 150), pixmap=pixmap)

        p2 = doc.new_page()
        p2.insert_text((72, 72), "Technologies Used: Python 3.11, Streamlit, FAISS, Gemini.", fontsize=11)
        mixed_bytes = doc.tobytes()
    finally:
        doc.close()

    result = extract_text_from_pdf(mixed_bytes, "mixed_slides.pdf")
    assert result.total_pages == 2
    assert result.extracted_pages == 1
    assert result.skipped_image_pages == [1]
    assert "Streamlit" in result.pages[0].text


def test_detect_encrypted_pdf() -> None:
    """Password-protected PDFs raise EncryptedPDFError."""
    encrypted_pdf = _build_pdf_bytes(["Secret content"], encrypt_password="topsecret")
    with pytest.raises(EncryptedPDFError, match="encrypted"):
        extract_text_from_pdf(encrypted_pdf, "locked.pdf")


def test_clean_text_normalization() -> None:
    """Text cleaning collapses extra spaces, soft hyphens, and excessive newlines."""
    raw = "Intro-\nduction\u00ad   to   RAG\r\n\r\n\r\n\r\nSecond   line  "
    cleaned = clean_text(raw)
    assert cleaned == "Introduction to RAG\n\nSecond line"


def test_safe_temp_pdf_cleanup() -> None:
    """Temporary files created via safe_temp_pdf are removed on context exit."""
    with safe_temp_pdf(b"%PDF-1.4\n%%EOF") as temp_path:
        assert temp_path.exists()
    assert not temp_path.exists()
