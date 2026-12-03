"""Thin wrapper around the OpenAI chat-completions API (or any compatible API).

Set ``OPENAI_BASE_URL`` to use another OpenAI-compatible provider. Provider
errors are translated into :class:`~src.exceptions.LLMError` with messages that
are safe and helpful to show to the user.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from src.config import clean_api_key
from src.exceptions import LLMError, MissingAPIKeyError

logger = logging.getLogger(__name__)

MISSING_KEY_MESSAGE = (
    "No OpenAI API key is configured. Add OPENAI_API_KEY to your .env file "
    "(see .env.example) or enter a key in the sidebar."
)


class LLMHandler:
    """Generates answers from a list of chat messages."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gpt-4o-mini",
        base_url: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 700,
        timeout: float = 60.0,
        client: Any = None,
    ) -> None:
        self.api_key = clean_api_key(api_key)
        self.model = model
        self.base_url = base_url
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self._client = client  # injectable for tests

    @property
    def is_configured(self) -> bool:
        return self._client is not None or self.api_key is not None

    def ensure_configured(self) -> None:
        """Raise :class:`MissingAPIKeyError` if no key (or injected client) exists."""
        if not self.is_configured:
            raise MissingAPIKeyError(MISSING_KEY_MESSAGE)

    def generate(
        self,
        messages: List[Dict[str, str]],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> str:
        """Send ``messages`` to the model and return the reply text.

        ``max_tokens`` / ``temperature`` override the handler defaults for this call
        (long study answers need more room, question writing benefits from variety).
        """
        self.ensure_configured()
        client = self._get_client()
        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature if temperature is None else temperature,
                max_tokens=self.max_tokens if max_tokens is None else max_tokens,
            )
        except Exception as exc:
            logger.warning("LLM request failed: %s", type(exc).__name__)
            raise self._translate_error(exc) from exc

        try:
            content = response.choices[0].message.content
        except (AttributeError, IndexError, TypeError) as exc:
            raise LLMError("The LLM returned an unexpected response format.") from exc
        if not content or not content.strip():
            raise LLMError("The LLM returned an empty response. Please try again.")
        return content.strip()

    # ------------------------------------------------------------- internals
    def _get_client(self) -> Any:
        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise LLMError(
                    "The 'openai' package is not installed. Run: pip install -r requirements.txt"
                ) from exc
            self._client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=self.timeout,
                max_retries=2,
            )
        return self._client

    @staticmethod
    def _translate_error(exc: Exception) -> LLMError:
        """Map provider exceptions (matched by class name) to friendly messages."""
        name = type(exc).__name__
        status = getattr(exc, "status_code", None)
        if name in {"AuthenticationError", "PermissionDeniedError"} or status in (401, 403):
            return LLMError("The API key was rejected. Check that OPENAI_API_KEY is valid.")
        if name == "RateLimitError" or status == 429:
            return LLMError(
                "Rate limit or quota exceeded. Wait a moment, or check your plan and billing."
            )
        if name in {"APITimeoutError", "Timeout", "TimeoutError"}:
            return LLMError("The request to the LLM timed out. Please try again.")
        if name in {"APIConnectionError", "ConnectionError"}:
            return LLMError("Could not reach the LLM service. Check your internet connection.")
        if name in {"NotFoundError"} or status == 404:
            return LLMError("Model not found. Check the OPENAI_MODEL setting.")
        if name == "BadRequestError" or status == 400:
            return LLMError("The LLM rejected the request (it may be too long for the model).")
        return LLMError(f"LLM request failed ({name}).")
