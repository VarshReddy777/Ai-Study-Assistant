"""Tests for src/config.py."""
import unittest

from src.config import Settings, clean_api_key
from src.exceptions import ConfigError


class SettingsTests(unittest.TestCase):
    def test_defaults(self):
        s = Settings.from_env({})
        self.assertIsNone(s.openai_api_key)
        self.assertEqual((s.chunk_size, s.chunk_overlap, s.top_k), (1000, 200, 4))
        self.assertEqual(s.embedding_backend, "sentence-transformers")
        self.assertEqual(s.max_upload_bytes, 50 * 1024 * 1024)

    def test_environment_overrides(self):
        s = Settings.from_env(
            {"OPENAI_API_KEY": "sk-abc", "OPENAI_MODEL": "m", "TOP_K": "7", "CHUNK_SIZE": "500",
             "CHUNK_OVERLAP": "50", "EMBEDDING_BACKEND": "HASHING", "MIN_RELEVANCE": "0.3",
             "OPENAI_BASE_URL": "http://localhost:1234/v1"}
        )
        self.assertEqual((s.openai_api_key, s.openai_model, s.top_k), ("sk-abc", "m", 7))
        self.assertEqual((s.chunk_size, s.chunk_overlap), (500, 50))
        self.assertEqual(s.embedding_backend, "hashing")
        self.assertEqual(s.min_relevance, 0.3)
        self.assertEqual(s.openai_base_url, "http://localhost:1234/v1")

    def test_invalid_values_raise_config_error(self):
        for env in ({"TOP_K": "abc"}, {"TOP_K": "0"}, {"MIN_RELEVANCE": "2"}, {"EMBEDDING_BACKEND": "x"},
                    {"CHUNK_SIZE": "300", "CHUNK_OVERLAP": "300"}, {"MAX_UPLOAD_MB": "-1"}):
            with self.subTest(env=env), self.assertRaises(ConfigError):
                Settings.from_env(env)

    def test_clean_api_key(self):
        self.assertEqual(clean_api_key('  "sk-123"  '), "sk-123")
        for bad in (None, "", "   ", "your_openai_api_key_here", "sk-xxxxxxxx", "<paste key>"):
            self.assertIsNone(clean_api_key(bad), bad)

    def test_env_example_has_no_usable_key(self):
        from pathlib import Path

        text = (Path(__file__).resolve().parent.parent / ".env.example").read_text(encoding="utf-8")
        values = dict(line.split("=", 1) for line in text.splitlines() if "=" in line and not line.startswith("#"))
        self.assertIsNone(clean_api_key(values.get("OPENAI_API_KEY")))
        Settings.from_env({k.strip(): v.strip() for k, v in values.items()})  # must parse cleanly


if __name__ == "__main__":
    unittest.main()
