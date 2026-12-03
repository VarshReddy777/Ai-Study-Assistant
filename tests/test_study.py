"""Tests for the generative study assistant (LLM faked; real parser, chunker, retrieval)."""
import unittest

from src.exceptions import InvalidQuestionError, MissingAPIKeyError, NoDocumentsError
from src.pdf_processor import PageContent
from src.study import (
    CHAT_MAX_TOKENS,
    StudyAssistant,
    format_pages,
    sample_pages,
    split_into_batches,
)
from tests.fakes import FakeLLM
from tests.pdf_factory import SAMPLE_PDF, make_pdf
from tests.test_rag_pipeline import build_pipeline

PAPER = [
    "Question Paper. Q1. Define photosynthesis. (2 marks) Q2. Explain the light reactions. (5 marks)",
    "Q3. A car travels 120 km in 2 hours. Find its average speed. (3 marks)",
]


def setup(llm=None):
    llm = llm or FakeLLM(reply=lambda m: "GENERATED")
    pipeline = build_pipeline(llm)
    pipeline.ingest_pdf(SAMPLE_PDF)
    pipeline.ingest_pdf(make_pdf(PAPER), name="paper.pdf")
    return llm, StudyAssistant(pipeline)


def last_user_prompt(llm):
    return llm.calls[-1][-1]["content"]


class ExplainTests(unittest.TestCase):
    def test_explain_uses_notes_level_and_preferences(self):
        llm, study = setup()
        result = study.explain(
            "Why does chunk overlap matter?", min_score=0.1, document_names=["rag_overview.pdf"],
            level="Beginner", examples=3, practice=2,
        )
        prompt = last_user_prompt(llm)
        self.assertEqual(result.text, "GENERATED")
        self.assertTrue(result.from_notes)
        self.assertTrue(result.sources)
        self.assertIn("<<<NOTES", prompt)
        self.assertIn("Beginner", prompt)
        self.assertIn("3 worked example", prompt)
        self.assertIn("2 similar practice question", prompt)
        self.assertIn("Beyond your notes", llm.calls[-1][0]["content"])  # system rules
        self.assertEqual(llm.last_options["max_tokens"], CHAT_MAX_TOKENS)

    def test_explain_still_answers_when_notes_have_nothing_relevant(self):
        llm, study = setup()
        result = study.explain("Explain quantum entanglement", min_score=0.95)
        self.assertFalse(result.from_notes)
        self.assertEqual(result.sources, [])
        self.assertIn("No passage in the student's notes matched", last_user_prompt(llm))
        self.assertEqual(result.text, "GENERATED")

    def test_explain_includes_chat_history(self):
        llm, study = setup()
        history = [{"role": "user", "content": "What is RAG?"}, {"role": "assistant", "content": "It is..."}]
        study.explain("Give more examples", history=history, min_score=0.0)
        roles = [m["role"] for m in llm.calls[-1]]
        self.assertEqual(roles, ["system", "user", "assistant", "user"])

    def test_explain_needs_key_and_valid_question(self):
        _, study = setup(FakeLLM(configured=False))
        with self.assertRaises(MissingAPIKeyError):
            study.explain("anything")
        _, study = setup()
        with self.assertRaises(InvalidQuestionError):
            study.explain("   ")

    def test_explain_without_documents_raises(self):
        study = StudyAssistant(build_pipeline(FakeLLM()))
        with self.assertRaises(NoDocumentsError):
            study.explain("hello?")


class PracticeTests(unittest.TestCase):
    def test_practice_prompt_contains_options_and_document_text(self):
        llm, study = setup()
        study.practice("rag_overview.pdf", count=7, qtype="Multiple choice (MCQ)", difficulty="Hard")
        prompt = last_user_prompt(llm)
        self.assertIn("7 NEW practice question", prompt)
        self.assertIn("Multiple choice (MCQ)", prompt)
        self.assertIn("Hard", prompt)
        self.assertIn("Answer key", prompt)
        self.assertIn("[Page 1]", prompt)

    def test_practice_without_answers_and_with_topic(self):
        llm, study = setup()
        result = study.practice("rag_overview.pdf", topic="chunk overlap", with_answers=False)
        self.assertIn("Do not include answers", last_user_prompt(llm))
        self.assertIn("chunk overlap", last_user_prompt(llm))
        self.assertTrue(result.sources)

    def test_practice_count_is_validated(self):
        _, study = setup()
        for bad in (0, 31, -1):
            with self.assertRaises(InvalidQuestionError):
                study.practice("rag_overview.pdf", count=bad)

    def test_unknown_document_raises(self):
        _, study = setup()
        with self.assertRaises(NoDocumentsError):
            study.practice("missing.pdf")

    def test_needs_key(self):
        _, study = setup(FakeLLM(configured=False))
        with self.assertRaises(MissingAPIKeyError):
            study.practice("rag_overview.pdf")


class PaperTests(unittest.TestCase):
    def test_solve_short_paper_is_one_call_with_whole_paper(self):
        llm, study = setup()
        result = study.solve_paper("paper.pdf")
        self.assertEqual(len(llm.calls), 1)
        prompt = last_user_prompt(llm)
        self.assertIn("Define photosynthesis", prompt)
        self.assertIn("average speed", prompt)
        self.assertIn("exam-style", prompt.lower())
        self.assertEqual(result.note, "")

    def test_solve_detailed_mode(self):
        llm, study = setup()
        study.solve_paper("paper.pdf", detail="Detailed step-by-step")
        self.assertIn("detailed step-by-step", last_user_prompt(llm).lower())

    def test_long_paper_is_split_and_progress_reported(self):
        long_pages = [f"Q{i}. " + "Explain topic number %d in detail. " % i * 12 for i in range(1, 9)]
        llm = FakeLLM(reply=lambda m: "PART")
        pipeline = build_pipeline(llm)
        pipeline.ingest_pdf(make_pdf(long_pages), name="long.pdf")
        study = StudyAssistant(pipeline)
        seen = []
        import src.study as study_module
        original = study_module.PAPER_BATCH_CHARS
        study_module.PAPER_BATCH_CHARS = 800
        try:
            result = study.solve_paper("long.pdf", progress=lambda done, total: seen.append((done, total)))
        finally:
            study_module.PAPER_BATCH_CHARS = original
        self.assertGreater(len(llm.calls), 1)
        self.assertEqual(result.text.count("PART"), len(llm.calls))
        self.assertIn("part 2 of", last_user_prompt(llm) if len(llm.calls) == 2 else llm.calls[1][-1]["content"])
        self.assertEqual(seen[-1][0], seen[-1][1])
        self.assertIn("parts", result.note)

    def test_similar_paper_prompt(self):
        llm, study = setup()
        study.similar_paper("paper.pdf", count=6, with_answers=True, difficulty="Medium")
        prompt = last_user_prompt(llm)
        self.assertIn("about 6 question", prompt)
        self.assertIn("original", prompt)
        self.assertIn("Answer key", prompt)
        self.assertIn("Define photosynthesis", prompt)

    def test_summary_styles(self):
        llm, study = setup()
        study.summarize("rag_overview.pdf", style="Flashcards (Q&A)")
        self.assertIn("flashcards", last_user_prompt(llm).lower())
        study.summarize("rag_overview.pdf", style="Detailed study notes")
        self.assertIn("revision notes", last_user_prompt(llm))


class HelperTests(unittest.TestCase):
    def test_sample_pages_keeps_everything_when_short(self):
        pages = [PageContent(1, "abc"), PageContent(2, "def")]
        chosen, shortened = sample_pages(pages, 100)
        self.assertEqual(chosen, pages)
        self.assertFalse(shortened)

    def test_sample_pages_spreads_across_long_documents(self):
        pages = [PageContent(i, "x" * 1000) for i in range(1, 101)]
        chosen, shortened = sample_pages(pages, 5000)
        self.assertTrue(shortened)
        self.assertLessEqual(sum(len(p.text) for p in chosen), 5000)
        numbers = [p.page_number for p in chosen]
        self.assertEqual(numbers[0], 1)
        self.assertGreater(numbers[-1], 50)  # covers the end of the document, not just the start

    def test_split_into_batches(self):
        pages = [PageContent(i, "x" * 400) for i in range(1, 6)]
        batches = split_into_batches(pages, 1000)
        self.assertEqual([len(b) for b in batches], [2, 2, 1])
        self.assertEqual(split_into_batches([], 1000), [])
        self.assertEqual(len(split_into_batches([PageContent(1, "x" * 5000)], 1000)), 1)

    def test_format_pages(self):
        self.assertEqual(format_pages([PageContent(3, " hi ")]), "[Page 3]\nhi")


if __name__ == "__main__":
    unittest.main()
