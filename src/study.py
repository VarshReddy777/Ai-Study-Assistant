"""Study assistant: generative explanations, practice questions, paper solving, summaries.

Built on top of :class:`~src.rag_pipeline.RAGPipeline`: retrieval finds the relevant parts of
the student's notes, and the LLM then *teaches* with them (see :mod:`src.study_prompts`).
Every method needs an LLM; they raise :class:`MissingAPIKeyError` when none is configured.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from src.exceptions import InvalidQuestionError, NoDocumentsError
from src.pdf_processor import PageContent
from src.rag_pipeline import RAGPipeline
from src.study_prompts import (
    build_practice_messages,
    build_similar_messages,
    build_solve_messages,
    build_study_messages,
    build_summary_messages,
)
from src.vector_store import SearchResult

logger = logging.getLogger(__name__)

CHAT_MAX_TOKENS = 1800      # room for step-by-step explanations with examples
TASK_MAX_TOKENS = 3500      # practice sets, solved papers, study notes
CHAT_TEMPERATURE = 0.4      # some variety in explanations and examples
CREATIVE_TEMPERATURE = 0.7  # writing new questions
SOLVE_TEMPERATURE = 0.2     # solving should be careful, not creative
CONTEXT_CHARS = 16000       # max amount of document text sent for whole-document tasks
PAPER_BATCH_CHARS = 6000    # a paper longer than this is solved in several parts
MIN_COUNT, MAX_COUNT = 1, 30


@dataclass
class StudyResult:
    """Output of a study task."""

    text: str
    sources: List[SearchResult] = field(default_factory=list)
    from_notes: bool = True   # False: nothing relevant in the notes (general explanation)
    note: str = ""            # e.g. "based on 12 of 40 pages"


def sample_pages(pages: Sequence[PageContent], limit: int) -> Tuple[List[PageContent], bool]:
    """Pick pages whose combined text fits ``limit`` characters.

    Returns ``(pages, was_shortened)``. If everything fits, all pages are returned unchanged.
    Otherwise pages are chosen evenly across the document and each is truncated, so the
    whole document is represented rather than only its beginning.
    """
    pages = list(pages)
    total = sum(len(p.text) for p in pages)
    if total <= limit:
        return pages, False
    average = max(1, total // len(pages))
    keep = max(1, min(len(pages), limit // min(average, 2000)))
    step = len(pages) / keep
    chosen = [pages[min(len(pages) - 1, int(i * step))] for i in range(keep)]
    per_page = max(300, limit // keep)
    return [PageContent(p.page_number, p.text[:per_page]) for p in chosen], True


def format_pages(pages: Sequence[PageContent]) -> str:
    return "\n\n".join(f"[Page {p.page_number}]\n{p.text.strip()}" for p in pages)


def split_into_batches(pages: Sequence[PageContent], limit: int) -> List[List[PageContent]]:
    """Group consecutive pages so each group is at most ``limit`` characters (min. one page)."""
    batches: List[List[PageContent]] = []
    current: List[PageContent] = []
    size = 0
    for page in pages:
        if current and size + len(page.text) > limit:
            batches.append(current)
            current, size = [], 0
        current.append(page)
        size += len(page.text)
    if current:
        batches.append(current)
    return batches


class StudyAssistant:
    """Generative study features on top of a :class:`RAGPipeline`."""

    def __init__(self, pipeline: RAGPipeline) -> None:
        self.pipeline = pipeline

    @property
    def llm(self):  # the pipeline's LLM can be swapped when the user changes the key
        return self.pipeline.llm

    # ------------------------------------------------------------------ chat
    def explain(
        self,
        question: str,
        top_k: int = 4,
        min_score: Optional[float] = None,
        document_names: Optional[Sequence[str]] = None,
        history: Optional[Sequence[Dict[str, str]]] = None,
        level: str = "Intermediate",
        examples: int = 0,
        practice: int = 0,
    ) -> StudyResult:
        """Teach a concept from the notes (stepwise, with examples / similar questions on request)."""
        question = self.pipeline.validate_question(question)
        self.llm.ensure_configured()
        results = self.pipeline.retrieve(question, top_k, min_score, document_names)
        messages = build_study_messages(question, results, history, level, examples, practice)
        text = self.llm.generate(messages, max_tokens=CHAT_MAX_TOKENS, temperature=CHAT_TEMPERATURE)
        return StudyResult(text=text, sources=list(results), from_notes=bool(results))

    # -------------------------------------------------------- practice sets
    def practice(
        self,
        document: str,
        topic: str = "",
        count: int = 5,
        qtype: str = "Mixed",
        difficulty: str = "Mixed",
        with_answers: bool = True,
    ) -> StudyResult:
        """Write new practice questions from a document (optionally about one topic)."""
        count = self._check_count(count)
        self.llm.ensure_configured()
        topic = (topic or "").strip()
        sources: List[SearchResult] = []
        note = ""
        if topic:
            sources = self.pipeline.retrieve(topic, top_k=8, min_score=0.0, document_names=[document])
            material = "\n\n".join(f"[Page {r.chunk.page}]\n{r.chunk.text}" for r in sources)
        else:
            material, note = self._document_text(document, CONTEXT_CHARS)
        messages = build_practice_messages(material, topic, count, qtype, difficulty, with_answers)
        text = self.llm.generate(messages, max_tokens=TASK_MAX_TOKENS, temperature=CREATIVE_TEMPERATURE)
        return StudyResult(text=text, sources=sources, note=note)

    # -------------------------------------------------------- question papers
    def solve_paper(
        self,
        document: str,
        detail: str = "Exam-style (concise)",
        progress: Optional[Callable[[int, int], None]] = None,
    ) -> StudyResult:
        """Answer every question of an uploaded question paper."""
        self.llm.ensure_configured()
        batches = split_into_batches(self.pipeline.document_pages(document), PAPER_BATCH_CHARS)
        if not batches:
            raise NoDocumentsError(f"'{document}' has no readable text.")
        parts: List[str] = []
        for index, batch in enumerate(batches, start=1):
            if progress:
                progress(index - 1, len(batches))
            messages = build_solve_messages(format_pages(batch), detail, index, len(batches))
            parts.append(self.llm.generate(messages, max_tokens=TASK_MAX_TOKENS, temperature=SOLVE_TEMPERATURE))
        if progress:
            progress(len(batches), len(batches))
        note = f"Solved in {len(batches)} parts; check the places where parts meet." if len(batches) > 1 else ""
        return StudyResult(text="\n\n".join(parts), note=note)

    def similar_paper(
        self,
        document: str,
        count: int = 10,
        with_answers: bool = True,
        difficulty: str = "Mixed",
    ) -> StudyResult:
        """Create a new practice paper that follows the pattern of an uploaded paper."""
        count = self._check_count(count)
        self.llm.ensure_configured()
        material, note = self._document_text(document, CONTEXT_CHARS)
        messages = build_similar_messages(material, count, with_answers, difficulty)
        text = self.llm.generate(messages, max_tokens=TASK_MAX_TOKENS, temperature=CREATIVE_TEMPERATURE)
        return StudyResult(text=text, note=note)

    # -------------------------------------------------------------- summaries
    def summarize(self, document: str, style: str = "Short summary") -> StudyResult:
        """Summary, revision notes, flashcards or a glossary for a document."""
        self.llm.ensure_configured()
        material, note = self._document_text(document, CONTEXT_CHARS)
        messages = build_summary_messages(material, style)
        text = self.llm.generate(messages, max_tokens=TASK_MAX_TOKENS, temperature=CHAT_TEMPERATURE)
        return StudyResult(text=text, note=note)

    # ------------------------------------------------------------- internals
    @staticmethod
    def _check_count(count: int) -> int:
        if not isinstance(count, int) or not MIN_COUNT <= count <= MAX_COUNT:
            raise InvalidQuestionError(f"Choose between {MIN_COUNT} and {MAX_COUNT} questions.")
        return count

    def _document_text(self, document: str, limit: int) -> Tuple[str, str]:
        pages = self.pipeline.document_pages(document)
        if not pages:
            raise NoDocumentsError(f"'{document}' has no readable text.")
        chosen, shortened = sample_pages(pages, limit)
        note = (
            f"This document is long, so only {len(chosen)} of its {len(pages)} pages (spread across the "
            "document, each shortened) were used."
            if shortened
            else ""
        )
        return format_pages(chosen), note
