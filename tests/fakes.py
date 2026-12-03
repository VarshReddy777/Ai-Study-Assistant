"""Test doubles for the LLM layer (no network, no API key required)."""
from types import SimpleNamespace
from typing import Callable, Dict, List, Optional

from src.prompts import NOT_FOUND_MESSAGE


class FakeLLM:
    """Duck-typed stand-in for LLMHandler that records every call."""

    def __init__(self, reply: Optional[Callable[[List[Dict[str, str]]], str]] = None, configured: bool = True):
        self.calls: List[List[Dict[str, str]]] = []
        self.configured = configured
        self._reply = reply or (lambda messages: "Chunk overlap preserves context (Page 2).")

    @property
    def is_configured(self) -> bool:
        return self.configured

    def ensure_configured(self) -> None:
        from src.exceptions import MissingAPIKeyError

        if not self.configured:
            raise MissingAPIKeyError("No API key configured.")

    def generate(self, messages: List[Dict[str, str]], max_tokens=None, temperature=None) -> str:
        self.calls.append(messages)
        self.last_options = {"max_tokens": max_tokens, "temperature": temperature}
        return self._reply(messages)


def not_found_reply(_messages) -> str:
    return NOT_FOUND_MESSAGE


class FakeOpenAIClient:
    """Mimics ``openai.OpenAI().chat.completions.create``."""

    def __init__(self, content="hello", error: Optional[Exception] = None, malformed: bool = False):
        self.requests: List[dict] = []
        self._content, self._error, self._malformed = content, error, malformed
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        if self._error:
            raise self._error
        if self._malformed:
            return SimpleNamespace(choices=[])
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self._content))])
