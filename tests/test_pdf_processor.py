"""Tests for src/pdf_processor.py (uses real PDFs and the real pypdf parser)."""
import io
import tempfile
import unittest
from pathlib import Path

from src.exceptions import (
    CorruptedPDFError,
    EmptyPDFError,
    EncryptedPDFError,
    InvalidPDFError,
)
from src.pdf_processor import PDFProcessor
from tests.pdf_factory import SAMPLE_PDF, make_encrypted_pdf, make_pdf


class PDFProcessorTests(unittest.TestCase):
    def setUp(self):
        self.processor = PDFProcessor()

    def test_extracts_text_from_multiple_pages_with_page_numbers(self):
        data = make_pdf(["First page about apples.", "Second page about oranges.", "Third page about pears."])
        doc = self.processor.extract(data, name="fruit.pdf")
        self.assertEqual(doc.name, "fruit.pdf")
        self.assertEqual(doc.total_pages, 3)
        self.assertEqual([p.page_number for p in doc.pages], [1, 2, 3])
        self.assertIn("oranges", doc.pages[1].text)
        self.assertEqual(doc.skipped_pages, 0)

    def test_blank_pages_are_skipped_but_counted(self):
        doc = self.processor.extract(make_pdf(["Has text here.", "", "More text here."]))
        self.assertEqual(doc.total_pages, 3)
        self.assertEqual([p.page_number for p in doc.pages], [1, 3])
        self.assertEqual(doc.skipped_pages, 1)

    def test_pdf_with_only_blank_pages_raises_empty_error(self):
        with self.assertRaises(EmptyPDFError) as ctx:
            self.processor.extract(make_pdf(["", ""]), name="scan.pdf")
        self.assertIn("scanned", str(ctx.exception).lower())

    def test_zero_byte_file_raises_empty_error(self):
        with self.assertRaises(EmptyPDFError):
            self.processor.extract(b"", name="empty.pdf")

    def test_non_pdf_bytes_raise_invalid_error(self):
        with self.assertRaises(InvalidPDFError):
            self.processor.extract(b"This is just a text file, not a PDF.", name="notes.pdf")

    def test_corrupted_pdf_raises_corrupted_error(self):
        garbage = b"%PDF-1.4\n" + bytes(range(256)) * 8
        with self.assertRaises(CorruptedPDFError):
            self.processor.extract(garbage, name="broken.pdf")

    def test_truncated_pdf_raises_a_pdf_processing_error(self):
        data = make_pdf(["Some content that will be cut off."])
        truncated = data[: len(data) // 2]
        with self.assertRaises((CorruptedPDFError, EmptyPDFError)):
            self.processor.extract(truncated, name="cut.pdf")

    def test_password_protected_pdf_raises_encrypted_error(self):
        try:
            data = make_encrypted_pdf(["Secret content on page one."])
        except Exception as exc:  # pragma: no cover - environment dependent
            self.skipTest(f"Could not create an encrypted PDF here: {exc}")
        with self.assertRaises(EncryptedPDFError):
            self.processor.extract(data, name="locked.pdf")

    def test_oversized_file_is_rejected(self):
        small_limit = PDFProcessor(max_bytes=100)
        with self.assertRaises(InvalidPDFError):
            small_limit.extract(make_pdf(["Hello world, this is long enough."]), name="big.pdf")

    def test_reads_from_path_and_file_object(self):
        data = make_pdf(["Path based reading works."])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "doc.pdf"
            path.write_bytes(data)
            from_path = self.processor.extract(path)
            self.assertEqual(from_path.name, "doc.pdf")
        from_stream = self.processor.extract(io.BytesIO(data), name="stream.pdf")
        self.assertEqual(from_stream.pages[0].page_number, 1)

    def test_missing_path_raises_invalid_error(self):
        with self.assertRaises(InvalidPDFError):
            self.processor.extract(Path("/no/such/file.pdf"))

    def test_unsupported_input_type_raises_invalid_error(self):
        with self.assertRaises(InvalidPDFError):
            self.processor.extract(12345)  # type: ignore[arg-type]

    def test_shipped_sample_pdf_extracts_four_pages(self):
        self.assertTrue(SAMPLE_PDF.exists(), "sample_documents/rag_overview.pdf is missing")
        doc = self.processor.extract(SAMPLE_PDF)
        self.assertEqual(doc.total_pages, 4)
        self.assertIn("overlap", doc.pages[1].text.lower())


if __name__ == "__main__":
    unittest.main()
