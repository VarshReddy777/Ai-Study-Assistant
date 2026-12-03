"""Tests for src/llm_handler.py using a fake OpenAI client (no real API call is made)."""
import unittest

from src.exceptions import LLMError, MissingAPIKeyError
from src.llm_handler import LLMHandler
from tests.fakes import FakeOpenAIClient

MESSAGES = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]


def named_error(name, status=None):
    exc = type(name, (Exception,), {})("boom")
    if status is not None:
        exc.status_code = status
    return exc


class LLMHandlerTests(unittest.TestCase):
    def test_missing_key_raises_clear_error(self):
        with self.assertRaises(MissingAPIKeyError) as ctx:
            LLMHandler(api_key=None).generate(MESSAGES)
        self.assertIn("OPENAI_API_KEY", str(ctx.exception))

    def test_placeholder_key_counts_as_missing(self):
        handler = LLMHandler(api_key="your_openai_api_key_here")
        self.assertFalse(handler.is_configured)
        with self.assertRaises(MissingAPIKeyError):
            handler.ensure_configured()

    def test_successful_call_passes_parameters_and_strips_reply(self):
        client = FakeOpenAIClient(content="  Answer (Page 2).  \n")
        handler = LLMHandler(api_key="sk-real", model="test-model", temperature=0.3, max_tokens=123, client=client)
        self.assertEqual(handler.generate(MESSAGES), "Answer (Page 2).")
        request = client.requests[0]
        self.assertEqual(request["model"], "test-model")
        self.assertEqual(request["temperature"], 0.3)
        self.assertEqual(request["max_tokens"], 123)
        self.assertEqual(request["messages"], MESSAGES)

    def test_provider_errors_become_friendly_llm_errors(self):
        cases = {
            "AuthenticationError": "key was rejected",
            "RateLimitError": "Rate limit",
            "APITimeoutError": "timed out",
            "APIConnectionError": "Could not reach",
            "NotFoundError": "Model not found",
            "BadRequestError": "rejected the request",
        }
        for name, expected in cases.items():
            with self.subTest(error=name):
                handler = LLMHandler(client=FakeOpenAIClient(error=named_error(name)))
                with self.assertRaises(LLMError) as ctx:
                    handler.generate(MESSAGES)
                self.assertIn(expected, str(ctx.exception))

    def test_status_code_is_used_when_class_name_is_unknown(self):
        handler = LLMHandler(client=FakeOpenAIClient(error=named_error("WeirdError", status=401)))
        with self.assertRaises(LLMError) as ctx:
            handler.generate(MESSAGES)
        self.assertIn("key was rejected", str(ctx.exception))

    def test_empty_and_malformed_responses_raise(self):
        with self.assertRaises(LLMError):
            LLMHandler(client=FakeOpenAIClient(content="   ")).generate(MESSAGES)
        with self.assertRaises(LLMError):
            LLMHandler(client=FakeOpenAIClient(malformed=True)).generate(MESSAGES)

    def test_error_message_does_not_leak_the_api_key(self):
        client = FakeOpenAIClient(error=named_error("AuthenticationError"))
        handler = LLMHandler(api_key="fake-test-credential-12345", client=client)
        with self.assertRaises(LLMError) as ctx:
            handler.generate(MESSAGES)
        self.assertNotIn("fake-test-credential-12345", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
