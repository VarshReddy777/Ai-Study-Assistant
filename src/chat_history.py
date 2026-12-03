"""Chat message model and export helpers (Markdown / JSON)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Sequence

from src.vector_store import SearchResult


@dataclass
class ChatMessage:
    """One message in the conversation.

    ``sources`` holds plain dicts (document, page, score, text) so messages can
    be stored in the Streamlit session and serialised without extra work.
    """

    role: str
    content: str
    sources: List[Dict[str, Any]] = field(default_factory=list)
    found: bool = True
    ai_generated: bool = True
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "role": self.role,
            "content": self.content,
            "found": self.found,
            "ai_generated": self.ai_generated,
            "timestamp": self.timestamp,
            "sources": self.sources,
        }


def sources_to_dicts(results: Sequence[SearchResult]) -> List[Dict[str, Any]]:
    """Convert search results into serialisable source records."""
    return [
        {
            "document": r.chunk.document,
            "page": r.chunk.page,
            "score": round(r.score, 4),
            "text": r.chunk.text,
        }
        for r in results
    ]


def history_for_llm(messages: Sequence[ChatMessage], max_turns: int) -> List[Dict[str, str]]:
    """Last ``max_turns`` question/answer pairs as plain chat messages.

    Answers that were "not found" or passages-only (no LLM) are skipped: they carry no useful context.
    """
    if max_turns <= 0:
        return []
    turns: List[Dict[str, str]] = []
    pending_question = None
    for message in messages:
        if message.role == "user":
            pending_question = message
        elif message.role == "assistant" and pending_question is not None:
            if message.found and message.ai_generated:
                turns.append({"role": "user", "content": pending_question.content})
                turns.append({"role": "assistant", "content": message.content})
            pending_question = None
    return turns[-2 * max_turns:]


def export_markdown(messages: Sequence[ChatMessage], documents: Sequence[str] = ()) -> str:
    """Render the conversation as a Markdown transcript."""
    lines = ["# PDF Chatbot - Conversation", ""]
    lines.append(f"Exported: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    if documents:
        lines.append(f"Documents: {', '.join(documents)}")
    lines.append("")
    for message in messages:
        speaker = "You" if message.role == "user" else "Assistant"
        lines += [f"## {speaker}  _{message.timestamp}_", "", message.content, ""]
        if message.sources:
            lines.append("**Sources**")
            for src in message.sources:
                lines.append(f"- {src['document']}, page {src['page']} (relevance {src['score']:.2f})")
            lines.append("")
    return "\n".join(lines)


def export_json(messages: Sequence[ChatMessage], documents: Sequence[str] = ()) -> str:
    """Render the conversation as pretty-printed JSON."""
    payload = {
        "exported": datetime.now().isoformat(timespec="seconds"),
        "documents": list(documents),
        "messages": [m.to_dict() for m in messages],
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)
