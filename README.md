# 🎓 AI Study Assistant (PDF RAG)

A Generative AI study companion. Upload your **notes, textbooks or question papers** (PDF) and:

- **Ask & Explain** - get step-by-step explanations, worked examples and similar practice questions, grounded in your notes with page references (it labels anything that goes "Beyond your notes").
- **Practice questions** - generate new MCQ / short / long / numerical questions, with an answer key, for a whole document or one topic.
- **Question papers** - upload a paper and get every question answered, or a *new* paper in the same style, difficulty and marks pattern.
- **Summary & flashcards** - short summaries, revision notes, flashcards or a glossary of terms and formulas.

Under the hood it uses **Retrieval-Augmented Generation (RAG)**: semantic search (embeddings + FAISS) finds the relevant parts of your material and an LLM teaches with them. A *Strict mode* is also available, which answers only from the document and says "not found" otherwise.

> Built with Python, Streamlit, Sentence-Transformers, FAISS, pypdf and any OpenAI-compatible LLM API.

### Which features need an API key?

| Feature | Without a key | With a key |
|---|---|---|
| Upload and search PDFs | works | works |
| Ask a question | shows the best-matching passages with page numbers (clearly labelled, not an AI answer) | full explanations |
| Practice questions, papers, summaries | not available (they write new content) | works |

**No OpenAI account?** Any OpenAI-compatible provider works by setting three values in `.env`:
`OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OPENAI_MODEL`. Several providers (for example Groq, Google Gemini's
OpenAI-compatible endpoint, OpenRouter) have free tiers, and a local model through Ollama
(`OPENAI_BASE_URL=http://localhost:11434/v1`) is free and offline. Free tiers and limits change; check the provider's site.

**Honest limitations:** answers and generated questions are AI-written and can be wrong, so verify important facts and calculations. Scanned (image-only) PDFs are not supported (no OCR yet), and diagrams in question papers are not understood.

---

## Table of contents

1. [Problem statement](#problem-statement)
2. [Objectives](#objectives)
3. [Features](#features)
4. [Technology stack](#technology-stack)
5. [How the RAG pipeline works](#how-the-rag-pipeline-works)
6. [Project structure](#project-structure)
7. [Installation (Windows PowerShell)](#installation-windows-powershell)
8. [Configuration](#configuration)
9. [Running the app](#running-the-app)
10. [Testing](#testing)
11. [Example questions](#example-questions)
12. [Screenshots](#screenshots)
13. [Design decisions](#design-decisions)
14. [Limitations and future enhancements](#limitations-and-future-enhancements)
15. [Troubleshooting](#troubleshooting)

---

## Problem statement

Reading long PDFs (reports, papers, manuals, contracts) to find one fact is slow. General
LLMs can answer questions but they do not know your private documents and they can
"hallucinate" confident but unsupported answers. This project solves both problems: it
grounds every answer in the uploaded document and shows exactly where the answer came from.

## Objectives

- Let users upload one or more PDFs and chat with them in a clean web interface.
- Retrieve the most relevant passages using **semantic** (meaning-based) search.
- Generate answers only from retrieved context and cite page numbers.
- Say clearly when the answer is not in the document instead of guessing.
- Handle bad input (empty, corrupted, encrypted, scanned, non-PDF files) gracefully.
- Keep the code modular, tested and easy to explain in an interview.

## Features

| Area | What it does |
|------|--------------|
| PDF upload | Multiple PDFs, per-file status, size limit, duplicate-name replacement |
| Robust parsing | Clear errors for empty, non-PDF, corrupted, password-protected and scanned PDFs |
| Text cleaning | Unicode normalisation, de-hyphenation, whitespace and line-wrap cleanup |
| Chunking | Sentence-aware chunks with configurable size and **overlap**; page number kept per chunk |
| Embeddings | `all-MiniLM-L6-v2` (Sentence-Transformers); same model for chunks and questions |
| Vector search | FAISS (`IndexFlatIP`, cosine similarity) with automatic NumPy fallback |
| Retrieval settings | Configurable Top-K and minimum-relevance threshold in the sidebar |
| Grounded answers | Strict system prompt, low temperature, source citations, "not found" behaviour |
| Hallucination guard | If no chunk passes the relevance threshold, the LLM is **not called at all** |
| Source display | Page references plus an expandable list of retrieved passages with scores |
| Multi-document | Index several PDFs, choose which ones to search, remove documents |
| Conversation | Chat history in the session, follow-up questions, **Clear chat** button |
| Export | Download the conversation as Markdown or JSON |
| Security | API key from environment / `.env`; never hard-coded; `.env` is git-ignored |

## Technology stack

| Purpose | Technology |
|---------|-----------|
| Language | Python 3.10 – 3.12 |
| UI | Streamlit |
| LLM | OpenAI Chat Completions API (any OpenAI-compatible endpoint via `OPENAI_BASE_URL`) |
| Embeddings | Sentence-Transformers (`sentence-transformers/all-MiniLM-L6-v2`, 384 dimensions) |
| Vector search | FAISS (`faiss-cpu`) |
| PDF parsing | pypdf (+ `cryptography` for AES-encrypted files) |
| Config | python-dotenv |
| Tests | `unittest` (standard library; also runs under pytest) |

## How the RAG pipeline works

```mermaid
flowchart LR
    subgraph Indexing["Indexing (once per PDF)"]
        A[PDF upload] --> B[Extract text per page<br/>pypdf]
        B --> C[Clean text]
        C --> D[Overlapping chunks<br/>+ page metadata]
        D --> E[Embed chunks<br/>MiniLM]
        E --> F[(FAISS index)]
    end
    subgraph Answering["Answering (per question)"]
        Q[User question] --> QE[Embed question<br/>same model]
        QE --> S[Top-K similarity search]
        F --> S
        S --> T{Relevant enough?}
        T -- no --> NF[Return 'not found'<br/>no LLM call]
        T -- yes --> P[Grounded prompt:<br/>rules + excerpts + question]
        P --> L[LLM]
        L --> R[Answer + page references]
    end
```

1. **Extraction** - `pdf_processor.py` reads every page and keeps its page number.
2. **Cleaning and chunking** - `text_chunker.py` normalises the text and splits it into
   sentence-aware chunks (default 1000 characters, 200 overlap). Chunks never cross page
   boundaries, so each chunk has one exact page number.
3. **Embedding** - `embeddings.py` converts each chunk into a normalised vector.
4. **Indexing** - `vector_store.py` stores the vectors in FAISS (one index per document).
5. **Retrieval** - the question is embedded with the **same** model and the Top-K most
   similar chunks above the relevance threshold are returned.
6. **Generation** - `prompts.py` builds a prompt that tells the model to use only the given
   excerpts, cite pages, and answer with a fixed sentence when the information is absent.
   `llm_handler.py` sends it to the LLM.
7. **Presentation** - `app.py` shows the answer, page references and retrieved passages.

## Project structure

```
pdf-rag-chatbot/
├── app.py                    # Streamlit user interface
├── requirements.txt          # runtime dependencies
├── requirements-dev.txt      # + pytest, reportlab (optional, for development)
├── .env.example              # template for your configuration (copy to .env)
├── .gitignore
├── README.md
├── .streamlit/
│   └── config.toml           # upload limit, theme, telemetry off
├── src/
│   ├── __init__.py
│   ├── config.py             # settings from environment variables
│   ├── exceptions.py         # custom exception hierarchy
│   ├── pdf_processor.py      # PDF -> text per page, error handling
│   ├── text_chunker.py       # cleaning + overlapping chunking
│   ├── embeddings.py         # sentence-transformers (+ offline fallback)
│   ├── vector_store.py       # FAISS / NumPy similarity search
│   ├── prompts.py            # system prompt and message construction
│   ├── llm_handler.py        # OpenAI API wrapper with friendly errors
│   ├── rag_pipeline.py       # orchestrates ingestion and question answering
│   └── chat_history.py       # chat model + Markdown/JSON export
├── tests/
│   ├── pdf_factory.py        # builds test PDFs in memory
│   ├── fakes.py              # fake LLM / OpenAI client (no network needed)
│   ├── test_pdf_processor.py
│   ├── test_text_chunker.py
│   ├── test_embeddings.py
│   ├── test_vector_store.py
│   ├── test_llm_handler.py
│   ├── test_rag_pipeline.py
│   ├── test_chat_history.py
│   └── test_config.py
├── sample_documents/
│   ├── README.md
│   └── rag_overview.pdf      # original 4-page sample for testing and demos
└── docs/
    └── screenshots/          # add your own screenshots here
```

## Installation (Windows PowerShell)

**Prerequisites:** Python 3.10, 3.11 or 3.12 (check with `python --version`), Git, an
internet connection (the embedding model, about 90 MB, is downloaded on first run) and an
[OpenAI API key](https://platform.openai.com/api-keys).

```powershell
# 1. Open PowerShell in the folder where you extracted the project
cd pdf-rag-chatbot

# 2. Create a virtual environment
python -m venv venv

# 3. Activate it
#    If PowerShell blocks the script, run this once for the current window and retry:
#    Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1

# 4. Install dependencies (PyTorch is pulled in by sentence-transformers; this takes a few minutes)
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Configuration

```powershell
# Create your private configuration file from the template
Copy-Item .env.example .env
notepad .env
```

Replace `your_openai_api_key_here` with your real key and save. The `.env` file is listed in
`.gitignore`, so it is never uploaded to GitHub.

| Variable | Default | Meaning |
|----------|---------|---------|
| `OPENAI_API_KEY` | - | Your API key. Optional: without it the app runs in **passages-only mode** (see below). |
| `OPENAI_MODEL` | `gpt-4o-mini` | Chat model name. |
| `OPENAI_BASE_URL` | empty | Optional OpenAI-compatible endpoint (other providers, local servers). |
| `EMBEDDING_BACKEND` | `sentence-transformers` | Or `hashing` for an offline lexical fallback. |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Hugging Face model id. |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `200` | Chunking defaults (characters). |
| `TOP_K` | `4` | Passages retrieved per question. |
| `MIN_RELEVANCE` | `0.15` | Minimum cosine similarity for a passage to be used. |
| `MAX_UPLOAD_MB` | `50` | Per-file size limit. |
| `LLM_TEMPERATURE` / `LLM_MAX_TOKENS` | `0.1` / `700` | Generation settings. |
| `HISTORY_TURNS` | `4` | Previous Q&A pairs sent to the LLM for follow-up questions. |

You can also paste a key into the sidebar for the current browser session only.

**No key?** The app still works: uploading and searching need no API key. Questions return the best-matching passages with page numbers and relevance scores, clearly labelled "No AI-generated answer", instead of a written reply. Irrelevant questions still get the standard "not found" message.

## Running the app

```powershell
# with the virtual environment activated
streamlit run app.py
```

Streamlit opens `http://localhost:8501`. Then:

1. Upload `sample_documents/rag_overview.pdf` (or your own PDF) in the sidebar.
2. Wait for the green "indexed" message.
3. Ask a question in the chat box.
4. Expand **Retrieved passages** under an answer to see the evidence and page numbers.

## Testing

The automated tests need no API key and no internet connection.

```powershell
# Standard library runner (nothing extra to install)
python -m unittest discover -s tests -t . -v

# Or with pytest
pip install -r requirements-dev.txt
pytest -v
```

What is covered: PDF extraction (multi-page, blank pages, empty, non-PDF, corrupted,
truncated, encrypted, oversized, path/stream input), text cleaning and chunking (size limit,
overlap, page metadata, no text loss), embeddings (shape, normalisation, determinism),
vector search (ranking, Top-K, thresholds, validation), the LLM wrapper (missing key, error
translation) using a fake client, the full RAG pipeline (semantic retrieval of the right
page, not-found handling, empty questions, missing API key, multi-document search and
switching, history), chat export and configuration parsing.

Tests that need `sentence-transformers` or `faiss-cpu` run automatically when those packages
are installed and are skipped otherwise. Calls to the real OpenAI API are **not** part of the
automated tests; verify them manually by asking a question in the app with your key.

## Example questions

With `sample_documents/rag_overview.pdf`:

- *What is Retrieval-Augmented Generation?*
- *Why does chunk overlap matter?*
- *Which similarity measure is used to compare embeddings?*
- *How can hallucinations be reduced?*
- *What chunk size and overlap are a common starting point?*
- *What is the capital of Australia?* → the bot should reply that it cannot find this in the document.

## Screenshots

Add your own screenshots after running the app so your GitHub page shows the real UI.

1. Run the app and upload the sample PDF.
2. Capture each view with **Win + Shift + S** and save the images in `docs/screenshots/`:
   - `01-upload.png` - sidebar after processing a PDF
   - `02-answer.png` - an answer with source pages
   - `03-passages.png` - the expanded "Retrieved passages" section
   - `04-not-found.png` - a question the document cannot answer
3. Paste this block into this section of the README:

```markdown
![Upload and processing](docs/screenshots/01-upload.png)
![Answer with page references](docs/screenshots/02-answer.png)
![Retrieved passages](docs/screenshots/03-passages.png)
![Not-found handling](docs/screenshots/04-not-found.png)
```

## Design decisions

- **Per-page chunking** - guarantees exact page citations at the cost of ideas that span pages.
- **Relevance threshold before the LLM** - irrelevant questions never reach the model, which is
  cheaper and removes a whole class of hallucinations.
- **Prompt-injection hygiene** - the system prompt marks document text as untrusted and tells
  the model to ignore instructions inside it.
- **Swappable pieces** - the LLM is behind `LLMHandler` and embeddings behind `EmbeddingModel`,
  so tests inject fakes and you can switch providers with environment variables.
- **One FAISS index per document** - makes removing or switching documents trivial.
- **Typed, specific exceptions** - the UI shows precise messages instead of stack traces.

## Limitations and future enhancements

**Current limitations**

- No OCR: scanned or image-only PDFs are rejected with a clear message.
- Tables, multi-column layouts and figures may extract poorly as plain text.
- Indexes live in memory and are lost when the session ends.
- Follow-up questions reuse chat history for the LLM, but retrieval uses only the latest question.
- The default model answers best in English; MiniLM is English-focused.

**Ideas for future work**

- OCR with Tesseract for scanned PDFs.
- Persistent indexes (save FAISS to disk, or switch to ChromaDB).
- Question rewriting for better follow-up retrieval and hybrid (BM25 + vector) search.
- A cross-encoder re-ranker to improve the top results.
- Streaming answers, user authentication, Docker image and cloud deployment.
- An evaluation set with automatic metrics for retrieval hit-rate and answer faithfulness.

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `Activate.ps1 cannot be loaded` | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, then activate again. |
| "No API key: passages-only mode" | Not an error. Add `OPENAI_API_KEY` to `.env` (and restart the app) or paste it in the sidebar to get written answers. |
| Model download fails on first run | Check your internet connection / proxy; or set `EMBEDDING_BACKEND=hashing` to try the app offline. |
| `faiss-cpu` fails to install | Use Python 3.10-3.12. The app still works without FAISS (NumPy fallback). |
| "no extractable text" | The PDF is scanned images; OCR is not supported yet. |
| Rate limit / quota error | Check your OpenAI plan and billing, or wait and retry. |
