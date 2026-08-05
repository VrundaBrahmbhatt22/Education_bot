"""Utilities for safely extracting page-level text from uploaded PDF files."""

from __future__ import annotations

import re
from typing import Protocol, TypedDict

from pypdf import PdfReader


class UploadedPDF(Protocol):
    """Type description for a binary uploaded file that also has a name."""

    name: str

    def read(self, size: int = -1) -> bytes:
        """Read bytes from the uploaded file."""
        ...

    def seek(self, offset: int, whence: int = 0) -> int:
        """Move to a position in the uploaded file."""
        ...


class PDFPage(TypedDict):
    """Text and source metadata extracted from one readable PDF page."""

    source: str
    page_number: int
    text: str


class ProcessingInfo(TypedDict):
    """Summary information produced while processing one PDF."""

    file_name: str
    total_pdf_pages: int
    pages_with_text: int
    total_extracted_characters: int
    errors: list[str]


def _clean_page_text(text: str) -> str:
    """Normalize repeated spaces and blank lines without joining paragraphs."""
    normalized_text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Clean each line separately so useful paragraph boundaries remain intact.
    cleaned_lines = [re.sub(r"[ \t]+", " ", line).strip() for line in normalized_text.split("\n")]
    cleaned_text = "\n".join(cleaned_lines)

    # More than one empty line usually adds no meaning to extracted PDF text.
    return re.sub(r"\n{3,}", "\n\n", cleaned_text).strip()


def extract_pdf_pages(uploaded_file: UploadedPDF) -> tuple[list[PDFPage], ProcessingInfo]:
    """Extract clean, page-level text and processing details from an uploaded PDF.

    Each readable page is returned with the uploaded filename and its original
    one-based page number. Empty pages are skipped. A failure on one page is
    recorded in ``errors`` and does not stop extraction from the remaining pages.

    Args:
        uploaded_file: A Streamlit-style uploaded PDF opened as a binary file.

    Returns:
        A tuple containing:

        1. A list of dictionaries with ``source``, ``page_number``, and ``text``.
        2. A dictionary containing file and extraction statistics plus errors.

        If the PDF cannot be opened or decrypted, the page list is empty and the
        information dictionary explains the problem in its ``errors`` field.
    """
    file_name = getattr(uploaded_file, "name", "uploaded-document.pdf")
    extracted_pages: list[PDFPage] = []
    processing_info: ProcessingInfo = {
        "file_name": file_name,
        "total_pdf_pages": 0,
        "pages_with_text": 0,
        "total_extracted_characters": 0,
        "errors": [],
    }

    try:
        # Rewind the Streamlit upload before reading in case it was inspected earlier.
        uploaded_file.seek(0)
        reader = PdfReader(uploaded_file)

        if reader.is_encrypted:
            try:
                decrypted = reader.decrypt("")
            except Exception as error:  # pypdf may raise different errors by PDF type.
                processing_info["errors"].append(f"The PDF is encrypted and could not be opened: {error}")
                return extracted_pages, processing_info

            if not decrypted:
                processing_info["errors"].append("The PDF is encrypted and requires a password.")
                return extracted_pages, processing_info

        processing_info["total_pdf_pages"] = len(reader.pages)

        for page_number, page in enumerate(reader.pages, start=1):
            try:
                raw_text = page.extract_text() or ""
                clean_text = _clean_page_text(raw_text)
            except Exception as error:  # A damaged page should not stop the whole file.
                processing_info["errors"].append(
                    f"Page {page_number} could not be read: {error}"
                )
                continue

            if not clean_text:
                continue

            extracted_pages.append(
                {
                    "source": file_name,
                    "page_number": page_number,
                    "text": clean_text,
                }
            )

    except Exception as error:
        processing_info["errors"].append(f"The PDF could not be processed: {error}")

    processing_info["pages_with_text"] = len(extracted_pages)
    processing_info["total_extracted_characters"] = sum(
        len(page["text"]) for page in extracted_pages
    )

    return extracted_pages, processing_info