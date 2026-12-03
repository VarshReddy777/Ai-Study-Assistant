"""End-to-end Retrieval-Augmented Generation pipeline.

Ingest:   PDF bytes -> text per page -> overlapping chunks -> embeddings -> vector store
Question: question -> query embedding -> top-k search -> grounded prompt -> LLM answer
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from src.exceptions import (
    EmptyPDFError,
    EmptyQuestionError,
    NoDocumentsError,
    QuestionTooLongError,
    VectorStoreError,
)
from src.embeddings import EmbeddingModel
from src.llm_handler import LLMHandler
from src.pdf_processor import PageContent, PDFProcessor, PDFSource
from src.prompts import NOT_FOUND_MESSAGE, build_extractive_answer, build_messages
from src.text_chunker import TextChunker
from src.vector_store import SearchResult, VectorStore

logger = logging.getLogger(__name__)

MAX_QUESTION_CHARS = 2000
MAX_TOP_K = 20


@dataclass(frozen=True)
class DocumentInfo:
    """Summary of an indexed document, shown in the UI."""

    name: str
    total_pages: int
    chunk_count: int
    char_count: int
    skipped_pages: int


@dataclass
class Answer:
    """Result of a question: answer text plus the passages it was based on."""

    question: str
    text: str
    found: bool
    sources: List[SearchResult] = field(default_factory=list)
    ai_generated: bool = True  # False: passages-only reply (no LLM configured)

    @property
    def pages_by_document(self) -> Dict[str, List[int]]:
        """Sorted, de-duplicated page numbers per document among the sources."""
        pages: Dict[str, set] = {}
        for result in self.sources:
            pages.setdefault(result.chunk.document, set()).add(result.chunk.page)
        return {doc: sorted(numbers) for doc, numbers in pages.items()}


class RAGPipeline:
    """Coordinates PDF processing, embedding, retrieval and answer generation."""

    def __init__(
        self,
        embedding_model: EmbeddingModel,
        llm: LLMHandler,
        chunker: Optional[TextChunker] = None,
        processor: Optional[PDFProcessor] = None,
        use_faiss: Optional[bool] = None,
    ) -> None:
        self.embedding_model = embedding_model
        self.llm = llm
        self.chunker = chunker or TextChunker()
        self.processor = processor or PDFProcessor()
        self._use_faiss = use_faiss
        self._stores: Dict[str, VectorStore] = {}
        self._documents: Dict[str, DocumentInfo] = {}
        self._pages: Dict[str, List[PageContent]] = {}

    # ------------------------------------------------------------ documents
    @property
    def documents(self) -> Dict[str, DocumentInfo]:
        """Indexed documents by name (insertion order)."""
        return dict(self._documents)

    def ingest_pdf(self, source: PDFSource, name: Optional[str] = None) -> DocumentInfo:
        """Extract, chunk, embed and index a PDF. Re-ingesting a name replaces it.

        Raises the specific :class:`PDFProcessingError` subclass for bad files.
        """
        extracted = self.processor.extract(source, name=name)
        chunks = self.chunker.chunk_pages(extracted.name, extracted.pages)
        if not chunks:
            raise EmptyPDFError(
                f"'{extracted.name}' did not contain enough text to build searchable chunks."
            )

        embeddings = self.embedding_model.embed_documents([c.text for c in chunks])
        store = VectorStore(self.embedding_model.dimension, use_faiss=self._use_faiss)
        store.add(chunks, embeddings)

        info = DocumentInfo(
            name=extracted.name,
            total_pages=extracted.total_pages,
            chunk_count=len(chunks),
            char_count=extracted.char_count,
            skipped_pages=extracted.skipped_pages,
        )
        self._stores[extracted.name] = store  # replaces an older version, if any
        self._documents[extracted.name] = info
        self._pages[extracted.name] = list(extracted.pages)
        logger.info("Indexed %s: %d pages, %d chunks", info.name, info.total_pages, info.chunk_count)
        return info

    def document_pages(self, name: str) -> List[PageContent]:
        """Extracted text of every page of ``name`` (for whole-document study tasks)."""
        if name not in self._pages:
            raise NoDocumentsError(f"'{name}' is not available. Upload it again.")
        return list(self._pages[name])

    def remove_document(self, name: str) -> bool:
        """Remove a document from the index; returns ``False`` if it was unknown."""
        self._stores.pop(name, None)
        self._pages.pop(name, None)
        return self._documents.pop(name, None) is not None

    # ------------------------------------------------------------ retrieval
    def retrieve(
        self,
        question: str,
        top_k: int = 4,
        min_score: float = 0.0,
        document_names: Optional[Sequence[str]] = None,
    ) -> List[SearchResult]:
        """Semantic search across the selected documents (all by default)."""
        question = self._validate_question(question)
        if not 1 <= top_k <= MAX_TOP_K:
            raise VectorStoreError(f"top_k must be between 1 and {MAX_TOP_K}.")
        stores = self._select_stores(document_names)

        query_vector = self.embedding_model.embed_query(question)
        merged: List[SearchResult] = []
        for store in stores:
            merged.extend(store.search(query_vector, top_k=top_k, min_score=min_score))
        merged.sort(key=lambda r: r.score, reverse=True)
        return merged[:top_k]

    # --------------------------------------------------------------- answer
    def ask(
        self,
        question: str,
        top_k: int = 4,
        min_score: float = 0.15,
        document_names: Optional[Sequence[str]] = None,
        history: Optional[Sequence[Dict[str, str]]] = None,
    ) -> Answer:
        """Answer ``question`` strictly from the indexed documents.

        If nothing relevant is retrieved the LLM is not called and the standard
        "not found" message is returned, which prevents invented answers.
        Without an API key the best-matching passages are returned instead of an
        AI-written answer (``ai_generated`` is then ``False``).
        """
        question = self._validate_question(question)

        results = self.retrieve(question, top_k, min_score, document_names)
        if not results:
            return Answer(question=question, text=NOT_FOUND_MESSAGE, found=False)

        if not self.llm.is_configured:
            return Answer(
                question=question,
                text=build_extractive_answer(results),
                found=True,
                sources=results,
                ai_generated=False,
            )

        messages = build_messages(question, results, history)
        reply = self.llm.generate(messages)
        found = NOT_FOUND_MESSAGE.lower() not in reply.lower()
        return Answer(question=question, text=reply, found=found, sources=results)

    # ------------------------------------------------------------- internals
    @staticmethod
    def validate_question(question: Optional[str]) -> str:
        """Strip and validate a user question (raises on empty / overlong input)."""
        return RAGPipeline._validate_question(question)

    @staticmethod
    def _validate_question(question: Optional[str]) -> str:
        cleaned = (question or "").strip()
        if not cleaned:
            raise EmptyQuestionError("Please type a question first.")
        if len(cleaned) > MAX_QUESTION_CHARS:
            raise QuestionTooLongError(
                f"Questions are limited to {MAX_QUESTION_CHARS} characters "
                f"(yours has {len(cleaned)})."
            )
        return cleaned

    def _select_stores(self, document_names: Optional[Sequence[str]]) -> List[VectorStore]:
        if not self._stores:
            raise NoDocumentsError("Upload and process a PDF before asking questions.")
        if document_names is None:
            return list(self._stores.values())
        selected = [self._stores[n] for n in document_names if n in self._stores]
        if not selected:
            raise NoDocumentsError("None of the selected documents are available.")
        return selected
