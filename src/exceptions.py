"""Custom exception hierarchy for the PDF RAG chatbot.

Every error the application raises on purpose derives from
:class:`RAGChatbotError`, so the UI can catch one base class and still show
precise, user-friendly messages for each failure mode.
"""


class RAGChatbotError(Exception):
    """Base class for all application-specific errors."""


class ConfigError(RAGChatbotError):
    """Invalid or inconsistent configuration (for example a bad .env value)."""


# --- PDF processing --------------------------------------------------------
class PDFProcessingError(RAGChatbotError):
    """Base class for problems encountered while reading a PDF."""


class InvalidPDFError(PDFProcessingError):
    """The input is not a supported PDF (wrong type, missing file, too large)."""


class CorruptedPDFError(PDFProcessingError):
    """The file looks like a PDF but its structure cannot be parsed."""


class EncryptedPDFError(PDFProcessingError):
    """The PDF is password protected and cannot be opened without a password."""


class EmptyPDFError(PDFProcessingError):
    """The PDF has no extractable text (blank, or scanned images only)."""


# --- Retrieval pipeline ----------------------------------------------------
class EmbeddingError(RAGChatbotError):
    """The embedding model could not be loaded or failed to encode text."""


class VectorStoreError(RAGChatbotError):
    """Invalid vector store operation (dimension mismatch, missing backend, ...)."""


class InvalidQuestionError(RAGChatbotError):
    """The user's question cannot be processed."""


class EmptyQuestionError(InvalidQuestionError):
    """The question is empty or contains only whitespace."""


class QuestionTooLongError(InvalidQuestionError):
    """The question exceeds the maximum supported length."""


class NoDocumentsError(RAGChatbotError):
    """A question was asked but no (matching) document has been indexed."""


# --- LLM -------------------------------------------------------------------
class LLMError(RAGChatbotError):
    """The LLM provider returned an error or an unusable response."""


class MissingAPIKeyError(LLMError):
    """No usable API key is configured."""
