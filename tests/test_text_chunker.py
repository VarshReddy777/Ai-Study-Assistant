"""Tests for src/text_chunker.py."""
import unittest

from src.pdf_processor import PageContent
from src.text_chunker import TextChunker, clean_text


class CleanTextTests(unittest.TestCase):
    def test_collapses_whitespace_and_line_wraps(self):
        raw = "Hello   world\nthis is   wrapped\n\n\n\nNew   paragraph"
        self.assertEqual(clean_text(raw), "Hello world this is wrapped\n\nNew paragraph")

    def test_rejoins_hyphenated_line_breaks(self):
        self.assertEqual(clean_text("informa-\ntion retrieval"), "information retrieval")

    def test_normalises_unicode_ligatures_and_strips_control_chars(self):
        self.assertEqual(clean_text("de\ufb01ne\x00 it\x07"), "define it")

    def test_empty_and_none_like_input(self):
        self.assertEqual(clean_text(""), "")
        self.assertEqual(clean_text("   \n \t "), "")


class TextChunkerTests(unittest.TestCase):
    def setUp(self):
        self.sentences = [f"This is sentence number {i} about topic {i % 5}." for i in range(60)]
        self.text = " ".join(self.sentences)

    def test_chunks_respect_size_limit(self):
        chunker = TextChunker(chunk_size=300, chunk_overlap=60)
        chunks = chunker.split_text(self.text)
        self.assertGreater(len(chunks), 3)
        self.assertTrue(all(len(c) <= 300 for c in chunks))

    def test_consecutive_chunks_overlap(self):
        chunker = TextChunker(chunk_size=300, chunk_overlap=100)
        chunks = chunker.split_text(self.text)
        for earlier, later in zip(chunks, chunks[1:]):
            last_sentence = earlier.split(". ")[-1]
            self.assertIn(last_sentence.rstrip("."), later, "next chunk should repeat the end of the previous one")

    def test_zero_overlap_produces_no_repeated_sentences(self):
        chunker = TextChunker(chunk_size=300, chunk_overlap=0)
        chunks = chunker.split_text(self.text)
        self.assertEqual(" ".join(chunks), self.text)

    def test_no_text_is_lost(self):
        chunker = TextChunker(chunk_size=250, chunk_overlap=50)
        joined = " ".join(chunker.split_text(self.text))
        for sentence in self.sentences:
            self.assertIn(sentence, joined)

    def test_very_long_sentence_is_split_on_word_boundaries(self):
        long_sentence = " ".join(f"word{i}" for i in range(400))
        chunker = TextChunker(chunk_size=200, chunk_overlap=40)
        chunks = chunker.split_text(long_sentence)
        self.assertGreater(len(chunks), 5)
        self.assertTrue(all(len(c) <= 200 for c in chunks))
        covered = set(" ".join(chunks).split())
        self.assertEqual(covered, set(long_sentence.split()))

    def test_chunk_pages_keeps_page_numbers_and_unique_ids(self):
        pages = [PageContent(1, self.text), PageContent(2, "Short page two with enough text to keep.")]
        chunks = TextChunker(chunk_size=300, chunk_overlap=60).chunk_pages("doc.pdf", pages)
        self.assertEqual({c.page for c in chunks}, {1, 2})
        self.assertEqual([c.page for c in chunks if "Short page two" in c.text], [2])
        self.assertEqual(len({c.chunk_id for c in chunks}), len(chunks))
        self.assertTrue(all(c.document == "doc.pdf" for c in chunks))
        self.assertEqual([c.chunk_index for c in chunks], list(range(len(chunks))))

    def test_tiny_fragments_are_dropped(self):
        chunker = TextChunker(chunk_size=300, chunk_overlap=60)
        self.assertEqual(chunker.chunk_pages("d.pdf", [PageContent(1, "12")]), [])

    def test_empty_text_gives_no_chunks(self):
        self.assertEqual(TextChunker().split_text(""), [])

    def test_invalid_parameters_raise_value_error(self):
        with self.assertRaises(ValueError):
            TextChunker(chunk_size=10)
        with self.assertRaises(ValueError):
            TextChunker(chunk_size=200, chunk_overlap=200)
        with self.assertRaises(ValueError):
            TextChunker(chunk_size=200, chunk_overlap=-1)


if __name__ == "__main__":
    unittest.main()
