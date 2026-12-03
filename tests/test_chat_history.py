"""Tests for src/chat_history.py."""
import json
import unittest

from src.chat_history import ChatMessage, export_json, export_markdown, history_for_llm, sources_to_dicts
from src.text_chunker import Chunk
from src.vector_store import SearchResult


def convo():
    src = [{"document": "a.pdf", "page": 2, "score": 0.5, "text": "t"}]
    return [
        ChatMessage("user", "Q1"),
        ChatMessage("assistant", "A1 (Page 2)", sources=src),
        ChatMessage("user", "Q2"),
        ChatMessage("assistant", "not found", found=False),
        ChatMessage("user", "Q3"),
        ChatMessage("assistant", "A3"),
    ]


class ChatHistoryTests(unittest.TestCase):
    def test_markdown_export_contains_turns_and_sources(self):
        md = export_markdown(convo(), ["a.pdf"])
        self.assertIn("## You", md)
        self.assertIn("A1 (Page 2)", md)
        self.assertIn("a.pdf, page 2", md)
        self.assertIn("Documents: a.pdf", md)

    def test_json_export_round_trips(self):
        data = json.loads(export_json(convo(), ["a.pdf"]))
        self.assertEqual(len(data["messages"]), 6)
        self.assertEqual(data["messages"][1]["sources"][0]["page"], 2)

    def test_history_for_llm_skips_passages_only_replies(self):
        messages = [
            ChatMessage("user", "Q1"),
            ChatMessage("assistant", "passages", ai_generated=False),
            ChatMessage("user", "Q2"),
            ChatMessage("assistant", "A2"),
        ]
        self.assertEqual([m["content"] for m in history_for_llm(messages, 5)], ["Q2", "A2"])

    def test_history_for_llm_skips_not_found_and_limits_turns(self):
        history = history_for_llm(convo(), max_turns=5)
        self.assertEqual([m["content"] for m in history], ["Q1", "A1 (Page 2)", "Q3", "A3"])
        self.assertEqual([m["content"] for m in history_for_llm(convo(), 1)], ["Q3", "A3"])
        self.assertEqual(history_for_llm(convo(), 0), [])

    def test_sources_to_dicts(self):
        chunk = Chunk("id", "some text", "doc.pdf", 4, 0)
        out = sources_to_dicts([SearchResult(chunk, 0.123456)])
        self.assertEqual(out, [{"document": "doc.pdf", "page": 4, "score": 0.1235, "text": "some text"}])


if __name__ == "__main__":
    unittest.main()
