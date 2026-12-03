"""Application settings loaded from environment variables / a ``.env`` file.

No secret is ever hard-coded: the API key is read from ``OPENAI_API_KEY``.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional

from dotenv import load_dotenv

from src.exceptions import ConfigError

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SUPPORTED_EMBEDDING_BACKENDS = ("sentence-transformers", "hashing")

# Values that people copy from .env.example without replacing them.
_PLACEHOLDER_PREFIXES = ("your_", "your-", "sk-xxxx", "sk-your", "changeme", "<")


def clean_api_key(raw: Optional[str]) -> Optional[str]:
    """Return a usable API key, or ``None`` for empty or placeholder values."""
    if raw is None:
        return None
    key = raw.strip().strip('"').strip("'")
    if not key or key.lower().startswith(_PLACEHOLDER_PREFIXES):
        return None
    return key


def _get_int(env: Mapping[str, str], name: str, default: int, minimum: int) -> int:
    raw = env.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer, got {raw!r}.") from exc
    if value < minimum:
        raise ConfigError(f"{name} must be >= {minimum}, got {value}.")
    return value


def _get_float(
    env: Mapping[str, str], name: str, default: float, minimum: float, maximum: float
) -> float:
    raw = env.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number, got {raw!r}.") from exc
    if not minimum <= value <= maximum:
        raise ConfigError(f"{name} must be between {minimum} and {maximum}, got {value}.")
    return value


@dataclass(frozen=True)
class Settings:
    """Immutable application configuration."""

    openai_api_key: Optional[str] = None
    openai_model: str = "gpt-4o-mini"
    openai_base_url: Optional[str] = None
    embedding_backend: str = "sentence-transformers"
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    chunk_size: int = 1000
    chunk_overlap: int = 200
    top_k: int = 4
    min_relevance: float = 0.15
    max_upload_mb: int = 50
    temperature: float = 0.1
    max_output_tokens: int = 700
    history_turns: int = 4

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "Settings":
        """Build settings from a mapping (defaults to ``os.environ``)."""
        env = os.environ if env is None else env

        backend = (env.get("EMBEDDING_BACKEND") or "sentence-transformers").strip().lower()
        if backend not in SUPPORTED_EMBEDDING_BACKENDS:
            raise ConfigError(
                f"EMBEDDING_BACKEND must be one of {SUPPORTED_EMBEDDING_BACKENDS}, got {backend!r}."
            )

        chunk_size = _get_int(env, "CHUNK_SIZE", 1000, minimum=100)
        chunk_overlap = _get_int(env, "CHUNK_OVERLAP", 200, minimum=0)
        if chunk_overlap >= chunk_size:
            raise ConfigError(
                f"CHUNK_OVERLAP ({chunk_overlap}) must be smaller than CHUNK_SIZE ({chunk_size})."
            )

        base_url = (env.get("OPENAI_BASE_URL") or "").strip() or None

        return cls(
            openai_api_key=clean_api_key(env.get("OPENAI_API_KEY")),
            openai_model=(env.get("OPENAI_MODEL") or "gpt-4o-mini").strip(),
            openai_base_url=base_url,
            embedding_backend=backend,
            embedding_model=(env.get("EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL).strip(),
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            top_k=_get_int(env, "TOP_K", 4, minimum=1),
            min_relevance=_get_float(env, "MIN_RELEVANCE", 0.15, 0.0, 1.0),
            max_upload_mb=_get_int(env, "MAX_UPLOAD_MB", 50, minimum=1),
            temperature=_get_float(env, "LLM_TEMPERATURE", 0.1, 0.0, 2.0),
            max_output_tokens=_get_int(env, "LLM_MAX_TOKENS", 700, minimum=50),
            history_turns=_get_int(env, "HISTORY_TURNS", 4, minimum=0),
        )


def load_settings() -> Settings:
    """Load ``.env`` from the project root (if present) and build :class:`Settings`."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    return Settings.from_env()
