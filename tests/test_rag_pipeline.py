"""End-to-end tests of the RAG pipeline with the real PDF parser, chunker, embeddings
(hashing backend) and vector store. Only the LLM is faked: no network or API key is needed."""
import unittest

from src.embeddings import EmbeddingModel
from src.exceptions import (
    CorruptedPDFError,
    EmptyPDFError,
    EmptyQuestionError,
    InvalidPDFError,
    NoDocumentsError,
    QuestionTooLongError,
    VectorStoreError,
)
from src.prompts import NOT_FOUND_MESSAGE
from src.rag_pipeline import RAGPipeline
from src.text_chunker import TextChunker
from tests.fakes import FakeLLM, not_found_reply
from tests.pdf_factory import SAMPLE_PDF, make_pdf


def build_pipeline(llm=None, chunk_size=500, overlap=100):
    model = EmbeddingModel(backend="hashing")
    return RAGPipeline(model, llm or FakeLLM(), chunker=TextChunker(chunk_size, overlap), use_faiss=False)


class IngestionTests(unittest.TestCase):
    def test_ingest_sample_pdf_reports_document_info(self):
        pipeline = build_pipeline()
        info = pipeline.ingest_pdf(SAMPLE_PDF)
        self.assertEqual(info.name, "rag_overview.pdf")
        self.assertEqual(info.total_pages, 4)
        self.assertGreaterEqual(info.chunk_count, 4)
        self.assertIn("rag_overview.pdf", pipeline.documents)

    def test_ingest_from_bytes_uses_given_name(self):
        pipeline = build_pipeline()
        info = pipeline.ingest_pdf(make_pdf(["Hello there, this is page one of the test."]), name="x.pdf")
        self.assertEqual(info.name, "x.pdf")

    def test_bad_files_raise_specific_errors_and_leave_index_untouched(self):
        pipeline = build_pipeline()
        with self.assertRaises(EmptyPDFError):
            pipeline.ingest_pdf(b"", name="empty.pdf")
        with self.assertRaises(InvalidPDFError):
            pipeline.ingest_pdf(b"plain text", name="a.pdf")
        with self.assertRaises(CorruptedPDFError):
            pipeline.ingest_pdf(b"%PDF-1.4\n" + bytes(range(256)) * 4, name="b.pdf")
        with self.assertRaises(EmptyPDFError):
            pipeline.ingest_pdf(make_pdf(["", ""]), name="scan.pdf")
        self.assertEqual(pipeline.documents, {})

    def test_reingesting_same_name_replaces_document(self):
        pipeline = build_pipeline()
        pipeline.ingest_pdf(make_pdf(["Apples are red fruit grown in orchards."]), name="d.pdf")
        pipeline.ingest_pdf(make_pdf(["Submarines travel deep under the ocean."]), name="d.pdf")
        self.assertEqual(len(pipeline.documents), 1)
        results = pipeline.retrieve("submarines ocean", top_k=1)
        self.assertIn("Submarines", results[0].chunk.text)

    def test_remove_document(self):
        pipeline = build_pipeline()
        pipeline.ingest_pdf(SAMPLE_PDF)
        self.assertTrue(pipeline.remove_document("rag_overview.pdf"))
        self.assertFalse(pipeline.remove_document("rag_overview.pdf"))
        with self.assertRaises(NoDocumentsError):
            pipeline.retrieve("anything")


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.pipeline = build_pipeline()
        self.pipeline.ingest_pdf(SAMPLE_PDF)

    def test_semantic_search_finds_the_right_pages(self):
        cases = {
            "What does chunk overlap do?": 2,
            "Which similarity measure compares embeddings?": 3,
            "How can hallucinations be reduced with a low temperature?": 4,
            "What is Retrieval-Augmented Generation?": 1,
        }
        for question, page in cases.items():
            with self.subTest(question=question):
                results = self.pipeline.retrieve(question, top_k=3)
                self.assertEqual(results[0].chunk.page, page)
                self.assertEqual(results[0].chunk.document, "rag_overview.pdf")

    def test_top_k_is_respected_and_sorted(self):
        results = self.pipeline.retrieve("embedding vectors cosine similarity", top_k=2)
        self.assertEqual(len(results), 2)
        self.assertGreaterEqual(results[0].score, results[1].score)

    def test_invalid_top_k(self):
        for bad in (0, 21):
            with self.assertRaises(VectorStoreError):
                self.pipeline.retrieve("question", top_k=bad)


class AskTests(unittest.TestCase):
    def setUp(self):
        self.llm = FakeLLM()
        self.pipeline = build_pipeline(self.llm)
        self.pipeline.ingest_pdf(SAMPLE_PDF)

    def test_answer_includes_sources_pages_and_grounded_prompt(self):
        answer = self.pipeline.ask("Why does chunk overlap matter?")
        self.assertTrue(answer.found)
        self.assertIn("Page 2", answer.text)
        self.assertEqual(answer.sources[0].chunk.page, 2)
        self.assertIn(2, answer.pages_by_document["rag_overview.pdf"])

        messages = self.llm.calls[0]
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("ONLY", messages[0]["content"])
        user_prompt = messages[-1]["content"]
        self.assertIn("Why does chunk overlap matter?", user_prompt)
        self.assertIn("Page 2", user_prompt)
        self.assertIn("rag_overview.pdf", user_prompt)

    def test_irrelevant_question_returns_not_found_without_calling_llm(self):
        answer = self.pipeline.ask("What is the capital of Australia?")
        self.assertFalse(answer.found)
        self.assertEqual(answer.text, NOT_FOUND_MESSAGE)
        self.assertEqual(answer.sources, [])
        self.assertEqual(self.llm.calls, [], "LLM must not be called when nothing relevant is retrieved")

    def test_llm_not_found_reply_is_flagged(self):
        pipeline = build_pipeline(FakeLLM(reply=not_found_reply))
        pipeline.ingest_pdf(SAMPLE_PDF)
        answer = pipeline.ask("What does chunk overlap do?")
        self.assertFalse(answer.found)
        self.assertEqual(answer.text, NOT_FOUND_MESSAGE)

    def test_empty_and_whitespace_questions_raise(self):
        for bad in ("", "   ", "\n\t", None):
            with self.subTest(question=bad), self.assertRaises(EmptyQuestionError):
                self.pipeline.ask(bad)  # type: ignore[arg-type]
        self.assertEqual(self.llm.calls, [])

    def test_overlong_question_raises(self):
        with self.assertRaises(QuestionTooLongError):
            self.pipeline.ask("word " * 1000)

    def test_without_api_key_returns_labelled_passages_and_never_calls_llm(self):
        llm = FakeLLM(configured=False)
        pipeline = build_pipeline(llm)
        pipeline.ingest_pdf(SAMPLE_PDF)
        answer = pipeline.ask("Why does chunk overlap matter?")
        self.assertTrue(answer.found)
        self.assertFalse(answer.ai_generated)
        self.assertIn("No AI-generated answer", answer.text)
        self.assertIn("rag_overview.pdf, page 2", answer.text)
        self.assertEqual(answer.sources[0].chunk.page, 2)
        self.assertEqual(llm.calls, [])

    def test_without_api_key_irrelevant_question_is_still_not_found(self):
        pipeline = build_pipeline(FakeLLM(configured=False))
        pipeline.ingest_pdf(SAMPLE_PDF)
        answer = pipeline.ask("What is the capital of Australia?")
        self.assertFalse(answer.found)
        self.assertEqual(answer.text, NOT_FOUND_MESSAGE)

    def test_llm_answers_are_marked_ai_generated(self):
        self.assertTrue(self.pipeline.ask("Why does chunk overlap matter?").ai_generated)

    def test_asking_without_documents_raises(self):
        with self.assertRaises(NoDocumentsError):
            build_pipeline().ask("Anything at all?")

    def test_history_is_forwarded_to_the_llm(self):
        history = [
            {"role": "user", "content": "Earlier question"},
            {"role": "assistant", "content": "Earlier answer"},
        ]
        self.pipeline.ask("What does chunk overlap do?", history=history)
        roles = [m["role"] for m in self.llm.calls[0]]
        self.assertEqual(roles, ["system", "user", "assistant", "user"])

    def test_min_score_threshold_is_configurable(self):
        strict = self.pipeline.ask("What does chunk overlap do?", min_score=0.99)
        self.assertFalse(strict.found)
        lenient = self.pipeline.ask("What does chunk overlap do?", min_score=0.05)
        self.assertTrue(lenient.found)


class MultiDocumentTests(unittest.TestCase):
    def setUp(self):
        self.llm = FakeLLM()
        self.pipeline = build_pipeline(self.llm)
        geology = make_pdf(["Volcanoes erupt molten lava and ash from magma chambers."])
        self.pipeline.ingest_pdf(geology, name="geology.pdf")
        self.pipeline.ingest_pdf(make_pdf(["Violins are string instruments played with a bow."]), name="music.pdf")

    def test_search_across_all_documents_picks_the_right_one(self):
        self.assertEqual(self.pipeline.retrieve("lava from volcanoes", top_k=1)[0].chunk.document, "geology.pdf")
        self.assertEqual(self.pipeline.retrieve("bow for the violin", top_k=1)[0].chunk.document, "music.pdf")

    def test_document_switching_restricts_the_search(self):
        results = self.pipeline.retrieve("lava from volcanoes", top_k=5, document_names=["music.pdf"])
        self.assertTrue(all(r.chunk.document == "music.pdf" for r in results))

    def test_unknown_document_selection_raises(self):
        with self.assertRaises(NoDocumentsError):
            self.pipeline.retrieve("lava", document_names=["missing.pdf"])

    def test_ask_reports_pages_per_document(self):
        answer = self.pipeline.ask("Tell me about lava and violins", top_k=4, min_score=0.05)
        self.assertEqual(set(answer.pages_by_document), {"geology.pdf", "music.pdf"})


if __name__ == "__main__":
    unittest.main()
