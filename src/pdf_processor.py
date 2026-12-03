"""PDF text extraction with defensive handling of bad input.

Handles multi-page documents and fails with specific, user-friendly errors for
empty, non-PDF, corrupted, encrypted and image-only (scanned) files.
"""
from __future__ import annotations

import io
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, List, Optional, Union

from pypdf import PdfReader
from pypdf.errors import DependencyError

from src.exceptions import (
    CorruptedPDFError,
    EmptyPDFError,
    EncryptedPDFError,
    InvalidPDFError,
)

logger = logging.getLogger(__name__)

PDFSource = Union[bytes, bytearray, str, Path, BinaryIO]

_PDF_MAGIC = b"%PDF-"
_MAGIC_SEARCH_WINDOW = 1024  # the spec allows junk before the header


@dataclass(frozen=True)
class PageContent:
    """Raw text of one PDF page (``page_number`` is 1-based)."""

    page_number: int
    text: str


@dataclass(frozen=True)
class ExtractedDocument:
    """Result of extracting a PDF: only pages that contain text are kept."""

    name: str
    total_pages: int
    pages: List[PageContent] = field(default_factory=list)

    @property
    def char_count(self) -> int:
        return sum(len(p.text) for p in self.pages)

    @property
    def skipped_pages(self) -> int:
        """Number of pages with no extractable text."""
        return self.total_pages - len(self.pages)


class PDFProcessor:
    """Extracts text page by page from PDF files."""

    def __init__(self, max_bytes: Optional[int] = 50 * 1024 * 1024) -> None:
        self.max_bytes = max_bytes

    # ------------------------------------------------------------------ API
    def extract(self, source: PDFSource, name: Optional[str] = None) -> ExtractedDocument:
        """Extract text from ``source`` (bytes, path or binary file object).

        Raises:
            InvalidPDFError: not a PDF, unreadable path, or larger than ``max_bytes``.
            CorruptedPDFError: PDF structure cannot be parsed.
            EncryptedPDFError: PDF requires a password.
            EmptyPDFError: no extractable text (blank or scanned document).
        """
        data, resolved_name = self._read_source(source, name)
        self._validate_bytes(data, resolved_name)
        reader = self._open_reader(data, resolved_name)
        pages, total = self._extract_pages(reader, resolved_name)

        if not pages:
            raise EmptyPDFError(
                f"'{resolved_name}' has {total} page(s) but no extractable text. "
                "It may be a scanned/image-only PDF (OCR is not supported)."
            )
        return ExtractedDocument(name=resolved_name, total_pages=total, pages=pages)

    # ------------------------------------------------------------- internals
    def _read_source(self, source: PDFSource, name: Optional[str]) -> tuple[bytes, str]:
        if isinstance(source, (bytes, bytearray)):
            return bytes(source), name or "document.pdf"

        if isinstance(source, (str, Path)):
            path = Path(source)
            if not path.is_file():
                raise InvalidPDFError(f"File not found: {path}")
            try:
                return path.read_bytes(), name or path.name
            except OSError as exc:
                raise InvalidPDFError(f"Could not read '{path}': {exc}") from exc

        if hasattr(source, "read"):
            try:
                data = source.read()
            except Exception as exc:  # file-like objects can fail in many ways
                raise InvalidPDFError(f"Could not read the uploaded file: {exc}") from exc
            if not isinstance(data, (bytes, bytearray)):
                raise InvalidPDFError("The uploaded object did not provide binary data.")
            default = getattr(source, "name", None) or "document.pdf"
            return bytes(data), name or Path(str(default)).name

        raise InvalidPDFError(f"Unsupported input type: {type(source).__name__}")

    def _validate_bytes(self, data: bytes, name: str) -> None:
        if len(data) == 0:
            raise EmptyPDFError(f"'{name}' is an empty file (0 bytes).")
        if self.max_bytes is not None and len(data) > self.max_bytes:
            limit_mb = self.max_bytes / (1024 * 1024)
            raise InvalidPDFError(
                f"'{name}' is {len(data) / (1024 * 1024):.1f} MB; the limit is {limit_mb:.0f} MB."
            )
        if _PDF_MAGIC not in data[:_MAGIC_SEARCH_WINDOW]:
            raise InvalidPDFError(f"'{name}' is not a valid PDF file (missing %PDF header).")

    def _open_reader(self, data: bytes, name: str) -> PdfReader:
        try:
            reader = PdfReader(io.BytesIO(data), strict=False)
            if reader.is_encrypted:
                self._unlock(reader, name)
            return reader
        except (EncryptedPDFError, InvalidPDFError):
            raise
        except DependencyError as exc:
            raise EncryptedPDFError(
                f"'{name}' uses encryption that needs the 'cryptography' package: {exc}"
            ) from exc
        except Exception as exc:  # pypdf raises many exception types on bad files
            logger.debug("Failed to open %s", name, exc_info=True)
            raise CorruptedPDFError(f"'{name}' is corrupted or unreadable: {exc}") from exc

    @staticmethod
    def _unlock(reader: PdfReader, name: str) -> None:
        """Try the empty password (common for owner-restricted PDFs)."""
        try:
            result = reader.decrypt("")
        except DependencyError as exc:
            raise EncryptedPDFError(
                f"'{name}' is encrypted and the 'cryptography' package is required: {exc}"
            ) from exc
        except Exception as exc:
            raise EncryptedPDFError(f"'{name}' is encrypted and could not be opened: {exc}") from exc
        if not result:
            raise EncryptedPDFError(
                f"'{name}' is password protected. Remove the password and upload it again."
            )

    @staticmethod
    def _extract_pages(reader: PdfReader, name: str) -> tuple[List[PageContent], int]:
        try:
            page_list = list(reader.pages)
        except Exception as exc:  # pypdf can raise many types here
            raise CorruptedPDFError(f"'{name}': could not read the page tree: {exc}") from exc

        if not page_list:
            raise CorruptedPDFError(f"'{name}' contains no pages.")

        pages: List[PageContent] = []
        for number, page in enumerate(page_list, start=1):
            try:
                text = (page.extract_text() or "").strip()
            except Exception:  # one bad page should not sink the whole document
                logger.warning("Could not extract text from %s page %d", name, number)
                continue
            if text:
                pages.append(PageContent(page_number=number, text=text))
        return pages, len(page_list)
