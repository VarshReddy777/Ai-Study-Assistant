"""Streamlit front-end for the AI Study Assistant (PDF RAG + generative study tools).

Run with:  streamlit run app.py

All heavy lifting lives in the ``src`` package; this file only wires the
pipeline to the user interface.
"""
from __future__ import annotations

import html
import logging
from typing import Dict, List, Optional

import streamlit as st

from src.chat_history import (
    ChatMessage,
    export_json,
    export_markdown,
    history_for_llm,
    sources_to_dicts,
)
from src.config import Settings, clean_api_key, load_settings
from src.embeddings import EmbeddingModel
from src.exceptions import (
    ConfigError,
    EmbeddingError,
    InvalidQuestionError,
    MissingAPIKeyError,
    NoDocumentsError,
    PDFProcessingError,
    RAGChatbotError,
)
from src.llm_handler import LLMHandler
from src.pdf_processor import PDFProcessor
from src.rag_pipeline import RAGPipeline
from src.study import StudyAssistant, StudyResult
from src.study_prompts import DIFFICULTIES, LEVELS, QUESTION_TYPES, SUMMARY_STYLES
from src.text_chunker import TextChunker
from src.vector_store import FAISS_AVAILABLE

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("pdf_rag_app")

APP_CSS = """
<style>
.app-header {
    background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 100%);
    color: #ffffff; padding: 1.4rem 1.8rem; border-radius: 14px; margin-bottom: 1rem;
}
.app-header h1 { color: #ffffff; margin: 0 0 .3rem 0; padding: 0; font-size: 1.9rem; }
.app-header p { margin: 0; opacity: .92; font-size: 1rem; }
.source-passage {
    border-left: 3px solid #4F46E5; background: rgba(79, 70, 229, .07);
    padding: .55rem .8rem; border-radius: 6px; font-size: .88rem; margin-bottom: .8rem;
    white-space: pre-wrap;
}
</style>
"""

EXAMPLE_QUESTIONS = [
    "Explain <concept> step by step and give me 3 more examples.",
    "Explain <concept> like I'm a beginner, then give similar questions to practise.",
    "What is the difference between <A> and <B>?",
    "Summarise this chapter in five bullet points.",
]

MODE_CHAT = "💬 Ask & Explain"
MODE_PRACTICE = "📝 Practice questions"
MODE_PAPER = "📋 Question paper"
MODE_SUMMARY = "📚 Summary & flashcards"
MODES = [MODE_CHAT, MODE_PRACTICE, MODE_PAPER, MODE_SUMMARY]
STYLE_STUDY = "Study mode: explain, give examples (can go beyond my notes)"
STYLE_STRICT = "Strict mode: answer only from my documents"
PAPER_SOLVE = "Solve this question paper"
PAPER_SIMILAR = "Create a similar practice paper"
SOLVE_DETAILS = ["Exam-style (concise)", "Detailed step-by-step"]


# --------------------------------------------------------------------------- #
# Cached resources and session state
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading embedding model (the first run downloads it)...")
def load_embedding_model(backend: str, model_name: str) -> EmbeddingModel:
    """Load the embedding model once per server process."""
    return EmbeddingModel(backend=backend, model_name=model_name)


def init_session() -> None:
    """Create the per-user session state used by the app."""
    state = st.session_state
    state.setdefault("messages", [])      # List[ChatMessage]
    state.setdefault("upload_log", {})    # "name:size" -> {"name", "state", "message"}
    state.setdefault("pipeline", None)    # RAGPipeline
    state.setdefault("outputs", {})       # mode -> StudyResult (practice, paper, summary)
    state.setdefault("llm_signature", None)


def get_pipeline(settings: Settings) -> RAGPipeline:
    """Return this session's pipeline, creating it on first use."""
    if st.session_state.pipeline is None:
        model = load_embedding_model(settings.embedding_backend, settings.embedding_model)
        st.session_state.pipeline = RAGPipeline(
            embedding_model=model,
            llm=LLMHandler(),
            chunker=TextChunker(settings.chunk_size, settings.chunk_overlap),
            processor=PDFProcessor(max_bytes=settings.max_upload_bytes),
        )
    return st.session_state.pipeline


def sync_llm(pipeline: RAGPipeline, settings: Settings, key_override: str) -> bool:
    """Point the pipeline at the right LLM settings; returns True if a key exists."""
    api_key = clean_api_key(key_override) or settings.openai_api_key
    signature = (api_key, settings.openai_model, settings.openai_base_url)
    if st.session_state.llm_signature != signature:
        pipeline.llm = LLMHandler(
            api_key=api_key,
            model=settings.openai_model,
            base_url=settings.openai_base_url,
            temperature=settings.temperature,
            max_tokens=settings.max_output_tokens,
        )
        st.session_state.llm_signature = signature
    return api_key is not None


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
def _snap(value: int, low: int, high: int, step: int) -> int:
    """Clamp ``value`` into [low, high] and round it to the slider step."""
    value = max(low, min(high, value))
    return low + round((value - low) / step) * step


def process_uploads(files: List, pipeline: RAGPipeline, chunk_size: int, chunk_overlap: int) -> None:
    """Index every newly uploaded file once and remember the outcome."""
    log: Dict[str, dict] = st.session_state.upload_log
    for uploaded in files:
        key = f"{uploaded.name}:{uploaded.size}"
        if key in log:
            continue
        pipeline.chunker = TextChunker(chunk_size, chunk_overlap)
        with st.spinner(f"Processing {uploaded.name}..."):
            try:
                info = pipeline.ingest_pdf(uploaded.getvalue(), name=uploaded.name)
                log[key] = {
                    "name": uploaded.name,
                    "state": "ok",
                    "message": f"{info.total_pages} pages, {info.chunk_count} chunks indexed",
                }
            except (PDFProcessingError, EmbeddingError) as exc:
                log[key] = {"name": uploaded.name, "state": "error", "message": str(exc)}
            except Exception:  # never let one bad file crash the app
                logger.exception("Unexpected error while processing %s", uploaded.name)
                log[key] = {
                    "name": uploaded.name,
                    "state": "error",
                    "message": "Unexpected error while processing this file. See the server log.",
                }


def show_upload_status(files: List) -> None:
    """Show a success/error message for every file currently in the uploader."""
    log = st.session_state.upload_log
    for uploaded in files:
        entry = log.get(f"{uploaded.name}:{uploaded.size}")
        if entry is None:
            continue
        text = f"**{entry['name']}**: {entry['message']}"
        if entry["state"] == "ok":
            st.success(text, icon="✅")
        elif entry["state"] == "removed":
            st.info(text, icon="🗑️")
        else:
            st.error(text, icon="❌")


def render_sidebar(settings: Settings, pipeline: RAGPipeline) -> Optional[dict]:
    """Draw the sidebar; returns the retrieval options chosen by the user."""
    with st.sidebar:
        st.header("1. Upload your material")
        files = st.file_uploader(
            "Upload notes, textbooks or question papers (PDF)",
            type=["pdf"],
            accept_multiple_files=True,
            help=f"Text-based PDFs up to {settings.max_upload_mb} MB each. Scanned images are not supported.",
        )

        with st.expander("Chunking options (apply to newly uploaded files)"):
            chunk_size = st.slider(
                "Chunk size (characters)", 300, 3000,
                _snap(settings.chunk_size, 300, 3000, 100), step=100,
            )
            max_overlap = max(0, chunk_size // 2)
            chunk_overlap = st.slider(
                "Chunk overlap (characters)", 0, 1500,
                _snap(min(settings.chunk_overlap, max_overlap), 0, 1500, 50), step=50,
            )
            if chunk_overlap >= chunk_size:
                st.warning("Overlap must be smaller than the chunk size; it was reduced automatically.")
                chunk_overlap = max_overlap

        process_uploads(files or [], pipeline, chunk_size, chunk_overlap)
        show_upload_status(files or [])

        st.caption(
            "🔒 Your PDFs are processed in memory for this session only. With AI features on, the relevant "
            "passages are sent to the LLM provider. Don't upload confidential documents."
        )

        st.header("2. Documents")
        documents = pipeline.documents
        if not documents:
            st.caption("No documents indexed yet.")
        for name, info in documents.items():
            left, right = st.columns([5, 1])
            skipped = f" ({info.skipped_pages} without text)" if info.skipped_pages else ""
            left.markdown(f"**{name}**  \n{info.total_pages} pages{skipped}, {info.chunk_count} chunks")
            if right.button("🗑️", key=f"remove_{name}", help=f"Remove {name} from the index"):
                pipeline.remove_document(name)
                for entry in st.session_state.upload_log.values():
                    if entry["name"] == name and entry["state"] == "ok":
                        entry["state"] = "removed"
                        entry["message"] = "Removed from the index. Upload it again to re-add it."
                st.rerun()

        selected: List[str] = []
        if documents:
            selected = st.multiselect(
                "Search in (document switching)", options=list(documents), default=list(documents)
            )

        st.header("3. Retrieval settings")
        top_k = st.slider(
            "Top-K passages", 1, 10, max(1, min(settings.top_k, 10)),
            help="How many chunks are retrieved and sent to the LLM.",
        )
        min_score = st.slider(
            "Minimum relevance", 0.0, 0.9, float(min(settings.min_relevance, 0.9)), step=0.05,
            help="Chunks scoring below this cosine similarity are ignored. Raise it for stricter answers.",
        )

        st.header("4. LLM")
        st.caption(f"Model: `{settings.openai_model}`")
        key_override = st.text_input(
            "API key (OpenAI or compatible; optional, kept for this session only)",
            type="password",
            placeholder="Leave empty to use OPENAI_API_KEY from .env",
        )
        if sync_llm(pipeline, settings, key_override):
            st.success("API key detected.", icon="🔑")
        else:
            st.info(
                "No API key: passages-only mode. Questions return the best-matching passages "
                "with page numbers, not a written answer. Add OPENAI_API_KEY to your .env file "
                "or paste a key above for AI answers.",
                icon="ℹ️",
            )
            st.caption(
                "Free options: get a key from a provider with a free tier (e.g. Groq, Google Gemini, "
                "OpenRouter) and set OPENAI_API_KEY, OPENAI_BASE_URL and OPENAI_MODEL in .env, "
                "or run a local model with Ollama. See the README."
            )

        st.header("5. Conversation")
        messages: List[ChatMessage] = st.session_state.messages
        names = list(documents)
        if st.button("Clear chat", use_container_width=True, disabled=not messages):
            st.session_state.messages = []
            st.rerun()
        st.download_button(
            "Download chat (Markdown)", data=export_markdown(messages, names),
            file_name="chat_history.md", mime="text/markdown",
            use_container_width=True, disabled=not messages,
        )
        st.download_button(
            "Download chat (JSON)", data=export_json(messages, names),
            file_name="chat_history.json", mime="application/json",
            use_container_width=True, disabled=not messages,
        )

    return {"top_k": top_k, "min_score": min_score, "selected": selected}


# --------------------------------------------------------------------------- #
# Chat area
# --------------------------------------------------------------------------- #
def render_sources(message: ChatMessage) -> None:
    """Show page references and the retrieved passages under an answer."""
    if message.role != "assistant":
        return
    if not message.sources:
        if not message.found:
            st.caption(
                "No passage was relevant enough. Try rephrasing, or lower "
                "'Minimum relevance' in the sidebar."
            )
        return

    pages: Dict[str, set] = {}
    for source in message.sources:
        pages.setdefault(source["document"], set()).add(source["page"])
    reference = " | ".join(
        f"{doc}: page {', '.join(str(p) for p in sorted(numbers))}" for doc, numbers in pages.items()
    )
    st.caption(("📄 Source pages: " if message.found else "🔍 Passages checked: ") + reference)
    if not message.ai_generated:
        return  # the passages are already shown in the message itself

    with st.expander(f"Retrieved passages ({len(message.sources)})"):
        for number, source in enumerate(message.sources, start=1):
            st.markdown(
                f"**{number}. {source['document']}, page {source['page']}** "
                f"(relevance {source['score']:.2f})"
            )
            st.markdown(
                f"<div class='source-passage'>{html.escape(source['text'])}</div>",
                unsafe_allow_html=True,
            )


def render_message(message: ChatMessage) -> None:
    """Draw one chat message."""
    with st.chat_message(message.role):
        st.markdown(message.content)
        render_sources(message)


def call_safely(spinner_text: str, task):
    """Run ``task()`` with a spinner; show a friendly message and return None on failure."""
    with st.spinner(spinner_text):
        try:
            return task()
        except MissingAPIKeyError as exc:
            st.error(str(exc), icon="🔑")
        except (InvalidQuestionError, NoDocumentsError) as exc:
            st.warning(str(exc))
        except RAGChatbotError as exc:  # LLMError, EmbeddingError, ...
            st.error(str(exc))
        except Exception:
            logger.exception("Unexpected error")
            st.error("Something went wrong. Please try again; details are in the server log.")
    return None


def handle_question(
    question: str, pipeline: RAGPipeline, settings: Settings, options: dict, chat_opts: dict
) -> None:
    """Answer ``question`` (study mode or strict mode) and store the exchange on success."""
    if not options["selected"]:
        st.warning("Select at least one document in the sidebar.")
        return

    with st.chat_message("user"):
        st.markdown(question)
    history = history_for_llm(st.session_state.messages, settings.history_turns)
    use_study = chat_opts["style"] == STYLE_STUDY and pipeline.llm.is_configured

    def task():
        if use_study:
            result = StudyAssistant(pipeline).explain(
                question,
                top_k=options["top_k"],
                min_score=options["min_score"],
                document_names=options["selected"],
                history=history,
                level=chat_opts["level"],
                examples=chat_opts["examples"],
                practice=chat_opts["practice"],
            )
            # found=True: a general-knowledge explanation is still a valid answer; its
            # first line says when nothing in the notes matched.
            return ChatMessage("assistant", result.text, sources=sources_to_dicts(result.sources))
        answer = pipeline.ask(
            question, top_k=options["top_k"], min_score=options["min_score"],
            document_names=options["selected"], history=history,
        )
        return ChatMessage(
            "assistant", answer.text, sources=sources_to_dicts(answer.sources),
            found=answer.found, ai_generated=answer.ai_generated,
        )

    with st.chat_message("assistant"):
        reply = call_safely(
            "Reading your notes and preparing an explanation..." if use_study else "Searching your documents...",
            task,
        )
    if reply is None:
        return
    st.session_state.messages.append(ChatMessage("user", question))
    st.session_state.messages.append(reply)
    st.rerun()  # redraw from state so the sidebar export includes this exchange


# --------------------------------------------------------------------------- #
# Study tools (practice questions, question papers, summaries)
# --------------------------------------------------------------------------- #
def show_output(key: str, file_stem: str) -> None:
    """Show the last generated result for ``key`` with a download button."""
    result: Optional[StudyResult] = st.session_state.outputs.get(key)
    if result is None:
        return
    st.divider()
    if result.note:
        st.caption(f"ℹ️ {result.note}")
    st.markdown(result.text)
    st.download_button(
        "Download as Markdown", data=result.text, file_name=f"{file_stem}.md",
        mime="text/markdown", key=f"download_{key}",
    )


def pick_document(pipeline: RAGPipeline, label: str) -> Optional[str]:
    names = list(pipeline.documents)
    if not names:
        st.info("Upload a PDF in the sidebar to get started.", icon="👈")
        return None
    return st.selectbox(label, names)


def require_key(pipeline: RAGPipeline) -> bool:
    if pipeline.llm.is_configured:
        return True
    st.warning(
        "This feature writes new content, so it needs an AI key. Add OPENAI_API_KEY to your .env file or "
        "paste a key in the sidebar (free options are listed there).",
        icon="🔑",
    )
    return False


def render_practice(pipeline: RAGPipeline) -> None:
    st.subheader("Practice questions from your notes")
    st.caption("Generates new questions (with an answer key) from a document or a topic inside it.")
    document = pick_document(pipeline, "Document")
    if document is None or not require_key(pipeline):
        return
    topic = st.text_input("Topic (optional)", placeholder="Leave empty to cover the whole document")
    left, right = st.columns(2)
    qtype = left.selectbox("Question type", QUESTION_TYPES)
    difficulty = right.selectbox("Difficulty", DIFFICULTIES)
    count = st.slider("Number of questions", 1, 20, 5)
    with_answers = st.checkbox("Include answer key with solutions", value=True)
    if st.button("Generate questions", type="primary"):
        result = call_safely(
            "Writing questions...",
            lambda: StudyAssistant(pipeline).practice(document, topic, count, qtype, difficulty, with_answers),
        )
        if result is not None:
            st.session_state.outputs[MODE_PRACTICE] = result
    show_output(MODE_PRACTICE, f"practice_questions_{document}")


def render_paper(pipeline: RAGPipeline) -> None:
    st.subheader("Question papers")
    st.caption("Upload a question paper as a PDF: get every question answered, or a new paper in the same style.")
    document = pick_document(pipeline, "Question paper")
    if document is None or not require_key(pipeline):
        return
    action = st.radio("What should I do?", [PAPER_SOLVE, PAPER_SIMILAR], horizontal=True)
    study = StudyAssistant(pipeline)
    if action == PAPER_SOLVE:
        detail = st.selectbox("Answer style", SOLVE_DETAILS)
        if st.button("Solve the paper", type="primary"):
            bar = st.progress(0.0, text="Starting...")

            def progress(done: int, total: int) -> None:
                bar.progress(done / total, text=f"Solving part {min(done + 1, total)} of {total}...")

            result = call_safely("Solving the questions...", lambda: study.solve_paper(document, detail, progress))
            bar.empty()
            if result is not None:
                st.session_state.outputs[MODE_PAPER] = result
        st.caption("Answers are AI-generated: verify important results, especially calculations.")
    else:
        left, right = st.columns(2)
        count = left.slider("Number of questions", 1, 30, 10)
        difficulty = right.selectbox("Difficulty", DIFFICULTIES)
        with_answers = st.checkbox("Include answer key with solutions", value=True)
        if st.button("Create practice paper", type="primary"):
            result = call_safely(
                "Writing a new paper...", lambda: study.similar_paper(document, count, with_answers, difficulty)
            )
            if result is not None:
                st.session_state.outputs[MODE_PAPER] = result
    show_output(MODE_PAPER, f"question_paper_{document}")


def render_summary(pipeline: RAGPipeline) -> None:
    st.subheader("Summary, revision notes and flashcards")
    document = pick_document(pipeline, "Document")
    if document is None or not require_key(pipeline):
        return
    style = st.selectbox("What do you want?", list(SUMMARY_STYLES))
    if st.button("Create", type="primary"):
        result = call_safely("Reading the document...", lambda: StudyAssistant(pipeline).summarize(document, style))
        if result is not None:
            st.session_state.outputs[MODE_SUMMARY] = result
    show_output(MODE_SUMMARY, f"summary_{document}")


def render_chat(pipeline: RAGPipeline, settings: Settings, options: dict) -> None:
    with st.expander("Answer options", expanded=False):
        style = st.radio("Style", [STYLE_STUDY, STYLE_STRICT])
        left, right, third = st.columns(3)
        level = left.selectbox("Explanation level", list(LEVELS), index=1)
        examples = right.slider("Extra examples", 0, 5, 1)
        practice = third.slider("Practice questions", 0, 10, 0)
    chat_opts = {"style": style, "level": level, "examples": examples, "practice": practice}
    if style == STYLE_STUDY and not pipeline.llm.is_configured:
        st.info("Study mode needs an AI key. Without one you get the best-matching passages only.", icon="ℹ️")

    if not pipeline.documents:
        st.info("Upload a PDF in the sidebar to get started.", icon="👈")
        with st.expander("Example questions you can ask"):
            for example in EXAMPLE_QUESTIONS:
                st.markdown(f"- {example}")

    for message in st.session_state.messages:
        render_message(message)

    question = st.chat_input("Ask about your notes: explain, give examples, similar questions...",
                             disabled=not pipeline.documents)
    if question is not None:
        handle_question(question, pipeline, settings, options, chat_opts)


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def main() -> None:
    """Build the page."""
    st.set_page_config(page_title="AI Study Assistant", page_icon="🎓", layout="wide")
    st.markdown(APP_CSS, unsafe_allow_html=True)
    st.markdown(
        "<div class='app-header'><h1>🎓 AI Study Assistant</h1>"
        "<p>Upload your notes, textbooks or question papers. Get step-by-step explanations with examples, "
        "practice questions, solved papers and summaries, grounded in your own material.</p></div>",
        unsafe_allow_html=True,
    )

    try:
        settings = load_settings()
    except ConfigError as exc:
        st.error(f"Configuration error: {exc}")
        st.stop()
        return

    init_session()
    try:
        pipeline = get_pipeline(settings)
    except EmbeddingError as exc:
        st.error(str(exc))
        st.info("Tip: set EMBEDDING_BACKEND=hashing in your .env file to run without downloading a model.")
        st.stop()
        return

    st.caption(
        f"Embeddings: {settings.embedding_backend} | "
        f"Vector search: {'FAISS' if FAISS_AVAILABLE else 'NumPy'} | Model: {settings.openai_model}"
    )
    if settings.embedding_backend == "hashing":
        st.warning("Lexical fallback embeddings are active. Search quality is lower than with sentence-transformers.")

    options = render_sidebar(settings, pipeline)

    mode = st.radio("What do you want to do?", MODES, horizontal=True, label_visibility="collapsed")
    if mode == MODE_CHAT:
        render_chat(pipeline, settings, options)
    elif mode == MODE_PRACTICE:
        render_practice(pipeline)
    elif mode == MODE_PAPER:
        render_paper(pipeline)
    else:
        render_summary(pipeline)


if __name__ == "__main__":
    main()
