"""Text cleaning and overlapping, sentence-aware chunking.

Chunks never cross page boundaries, so every chunk carries an exact page number
that can be cited in answers.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Iterable, List

from src.pdf_processor import PageContent

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HYPHEN_LINE_BREAK = re.compile(r"([a-z])-\n([a-z])")
_INLINE_SPACE = re.compile(r"[ \t\u00a0]+")
_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


@dataclass(frozen=True)
class Chunk:
    """A piece of document text plus the metadata needed for citations."""

    chunk_id: str
    text: str
    document: str
    page: int
    chunk_index: int


def clean_text(text: str) -> str:
    """Normalise raw PDF text.

    * Unicode NFKC (fixes ligatures such as 'ﬁ' and odd spaces)
    * removes control characters
    * re-joins words hyphenated across line breaks
    * collapses PDF line wraps into spaces while keeping paragraph breaks
    * collapses repeated whitespace
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_CHARS.sub("", text)
    text = _HYPHEN_LINE_BREAK.sub(r"\1\2", text)
    text = _INLINE_SPACE.sub(" ", text)

    paragraphs: List[str] = []
    for block in _PARAGRAPH_BREAK.split(text):
        lines = [line.strip() for line in block.split("\n") if line.strip()]
        if lines:
            paragraphs.append(" ".join(lines))
    return "\n\n".join(paragraphs).strip()


class TextChunker:
    """Splits text into overlapping chunks of at most ``chunk_size`` characters.

    Sentences are packed together up to the size limit. When a new chunk starts,
    the trailing sentences of the previous chunk (up to ``chunk_overlap``
    characters) are repeated so context is preserved across the boundary.
    """

    def __init__(
        self, chunk_size: int = 1000, chunk_overlap: int = 200, min_chunk_chars: int = 20
    ) -> None:
        if chunk_size < 50:
            raise ValueError("chunk_size must be at least 50 characters.")
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap cannot be negative.")
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size.")
        if min_chunk_chars < 0:
            raise ValueError("min_chunk_chars cannot be negative.")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_chars = min_chunk_chars

    # ------------------------------------------------------------------ API
    def chunk_pages(self, document_name: str, pages: Iterable[PageContent]) -> List[Chunk]:
        """Clean and chunk every page, keeping document name and page number."""
        chunks: List[Chunk] = []
        for page in pages:
            for piece in self.split_text(clean_text(page.text)):
                index = len(chunks)
                chunks.append(
                    Chunk(
                        chunk_id=f"{document_name}#p{page.page_number}-c{index}",
                        text=piece,
                        document=document_name,
                        page=page.page_number,
                        chunk_index=index,
                    )
                )
        return chunks

    def split_text(self, text: str) -> List[str]:
        """Split already-cleaned text into overlapping chunks."""
        units = self._to_units(text)
        if not units:
            return []

        chunks: List[str] = []
        current: List[str] = []
        for unit in units:
            if current and len(" ".join(current + [unit])) > self.chunk_size:
                chunks.append(" ".join(current))
                current = self._overlap_tail(current)
                # If even the overlap plus this unit is too big, start clean.
                if current and len(" ".join(current + [unit])) > self.chunk_size:
                    current = []
            current.append(unit)
        if current:
            chunks.append(" ".join(current))

        return [c for c in chunks if len(c) >= self.min_chunk_chars]

    # ------------------------------------------------------------- internals
    def _to_units(self, text: str) -> List[str]:
        """Break text into sentence-sized units, none longer than ``chunk_size``."""
        units: List[str] = []
        for paragraph in text.split("\n\n"):
            for sentence in _SENTENCE_BOUNDARY.split(paragraph.strip()):
                sentence = sentence.strip()
                if not sentence:
                    continue
                if len(sentence) > self.chunk_size:
                    units.extend(self._split_long_unit(sentence))
                else:
                    units.append(sentence)
        return units

    def _split_long_unit(self, unit: str) -> List[str]:
        """Window an over-long sentence on word boundaries, with overlap."""
        pieces: List[str] = []
        start, length = 0, len(unit)
        while start < length:
            end = min(start + self.chunk_size, length)
            if end < length:
                space = unit.rfind(" ", start + self.chunk_size // 2, end)
                if space != -1:
                    end = space
            piece = unit[start:end].strip()
            if piece:
                pieces.append(piece)
            if end >= length:
                break
            next_start = max(end - self.chunk_overlap, start + 1)
            space = unit.find(" ", next_start, end)
            start = space + 1 if space != -1 else next_start
        return pieces

    def _overlap_tail(self, units: List[str]) -> List[str]:
        """Trailing units of the finished chunk to repeat in the next chunk."""
        if self.chunk_overlap == 0:
            return []
        tail: List[str] = []
        total = 0
        for unit in reversed(units):
            added = len(unit) + (1 if tail else 0)
            if total + added > self.chunk_overlap:
                break
            tail.insert(0, unit)
            total += added
        if tail:
            return tail
        # The last sentence alone exceeds the overlap: reuse its final words.
        fragment = units[-1][-self.chunk_overlap:]
        space = fragment.find(" ")
        fragment = fragment[space + 1:] if space != -1 else fragment
        return [fragment.strip()] if fragment.strip() else []
