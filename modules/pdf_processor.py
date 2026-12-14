"""PDF text extraction and cleaning using PyMuPDF."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import pymupdf as fitz  # PyMuPDF

from utils.helpers import compute_file_hash, validate_uploaded_file


class PDFProcessingError(Exception):
    """Base exception for PDF extraction failures."""


class CorruptedPDFError(PDFProcessingError):
    """Raised when a PDF file cannot be parsed or is structurally damaged."""


class EncryptedPDFError(PDFProcessingError):
    """Raised when a PDF is password-protected and cannot be read."""


class EmptyPDFError(PDFProcessingError):
    """Raised when a PDF has no pages or no extractable text and no scanned content."""


class ScannedPDFError(PDFProcessingError):
    """Raised when a PDF appears to be scanned/image-only and requires OCR."""


@dataclass(frozen=True)
class PageContent:
    """Cleaned text content extracted from a single PDF page."""

    filename: str
    page_number: int
    text: str
    char_count: int


@dataclass
class ProcessedDocument:
    """Structured extraction result for an entire PDF document."""

    filename: str
    file_hash: str
    total_pages: int
    extracted_pages: int
    pages: List[PageContent] = field(default_factory=list)
    total_chars: int = 0
    skipped_image_pages: List[int] = field(default_factory=list)


def clean_text(raw_text: str) -> str:
    """Normalize extracted PDF text by removing artifacts and redundant whitespace.

    Preserves paragraph boundaries (double newlines) while collapsing excessive
    horizontal spaces, trailing whitespace, and soft hyphens.
    """
    if not raw_text:
        return ""

    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    # Remove soft hyphens and zero-width characters common in PDF exports
    text = text.replace("\u00ad", "").replace("\u200b", "").replace("\ufeff", "")
    # Rejoin words hyphenated across line breaks (e.g., "infor-\nmation" -> "information")
    text = re.sub(r"([A-Za-z])-\n([A-Za-z])", r"\1\2", text)
    # Collapse runs of spaces/tabs/non-breaking spaces into a single space
    text = re.sub(r"[^\S\n]+", " ", text)
    # Strip spaces around newlines
    text = re.sub(r" *\n *", "\n", text)
    # Limit consecutive blank lines to at most one blank line
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_text_from_pdf(
    file_bytes: bytes,
    filename: str,
    min_total_chars: int = 15,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> ProcessedDocument:
    """Extract and clean page-level text from PDF bytes using PyMuPDF.

    Args:
        file_bytes: Raw binary content of the PDF.
        filename: Original name of the uploaded PDF file.
        min_total_chars: Minimum total characters required across the whole PDF when
            images are present before treating it as an image-only scanned PDF.
        progress_callback: Optional callback receiving `(current_page, total_pages)`.

    Returns:
        ProcessedDocument containing cleaned PageContent entries and metadata.

    Raises:
        FileValidationError: If file type, size, or header validation fails.
        CorruptedPDFError: If PyMuPDF cannot open or read the PDF.
        EncryptedPDFError: If the PDF requires a password.
        EmptyPDFError: If the PDF contains no pages or no extractable content.
        ScannedPDFError: If the PDF contains images with no meaningful extractable text.
    """
    validate_uploaded_file(filename=filename, file_bytes=file_bytes)
    file_hash = compute_file_hash(file_bytes)

    doc: Optional[fitz.Document] = None
    try:
        try:
            doc = fitz.open(stream=file_bytes, filetype="pdf")
        except Exception as exc:
            raise CorruptedPDFError(
                f"Could not open '{filename}'. The file may be corrupted or not a valid PDF."
            ) from exc

        if doc.needs_pass:
            # Attempt empty-password authentication for owner-only restricted PDFs
            if not doc.authenticate(""):
                raise EncryptedPDFError(
                    f"'{filename}' is encrypted or password-protected. "
                    "Please unlock the PDF and upload it again."
                )

        total_pages = doc.page_count
        if total_pages == 0:
            raise EmptyPDFError(f"'{filename}' contains zero pages.")

        pages: List[PageContent] = []
        skipped_image_pages: List[int] = []
        total_chars = 0
        has_images = False

        for page_idx in range(total_pages):
            try:
                page = doc.load_page(page_idx)
                raw_text = page.get_text("text") or ""
                page_has_images = bool(page.get_images(full=False))
                if page_has_images:
                    has_images = True
            except Exception as exc:
                raise CorruptedPDFError(
                    f"Failed reading page {page_idx + 1} of '{filename}': {exc}"
                ) from exc

            cleaned = clean_text(raw_text)
            if cleaned:
                char_count = len(cleaned)
                total_chars += char_count
                pages.append(
                    PageContent(
                        filename=filename,
                        page_number=page_idx + 1,
                        text=cleaned,
                        char_count=char_count,
                    )
                )
            elif page_has_images:
                skipped_image_pages.append(page_idx + 1)

            if progress_callback is not None:
                progress_callback(page_idx + 1, total_pages)

        if total_chars == 0 or (has_images and total_chars < min_total_chars):
            if has_images:
                raise ScannedPDFError(
                    f"No extractable text found in '{filename}' "
                    f"({total_chars} characters across {total_pages} page(s)). "
                    "This appears to be a scanned or image-only PDF. "
                    "Please run OCR (Optical Character Recognition) on the document before uploading."
                )
            raise EmptyPDFError(
                f"'{filename}' contains no extractable text across its {total_pages} page(s)."
            )

        return ProcessedDocument(
            filename=filename,
            file_hash=file_hash,
            total_pages=total_pages,
            extracted_pages=len(pages),
            pages=pages,
            total_chars=total_chars,
            skipped_image_pages=skipped_image_pages,
        )
    finally:
        if doc is not None:
            doc.close()
