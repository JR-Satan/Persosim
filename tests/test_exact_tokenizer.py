from __future__ import annotations

from pathlib import Path
import os
import tempfile
import unittest
from unittest.mock import patch

from personsim_eval.exact_tokenizer import get_exact_encoding
from personsim_eval.runtime_memory import count_agent_tokens, truncate_agent_tokens
from memory_agent.integration.fair_retrieval import count_agent_tokens as native_count


class ExactTokenizerTests(unittest.TestCase):
    def test_missing_resource_never_calls_remote_loader(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"PERSOSIM_TOKENIZER_CACHE": tmp, "TIKTOKEN_CACHE_DIR": tmp}), patch("tiktoken.get_encoding") as remote:
            with self.assertRaises(FileNotFoundError):
                get_exact_encoding()
            remote.assert_not_called()

    def test_invalid_resource_fails_checksum_without_provisioning(self):
        from personsim_eval.exact_tokenizer import TOKENIZER_CACHE_KEY
        with tempfile.TemporaryDirectory() as tmp:
            resource = Path(tmp) / TOKENIZER_CACHE_KEY
            resource.write_bytes(b"not-the-public-table")
            before = sorted(Path(tmp).iterdir())
            with patch.dict(os.environ, {"PERSOSIM_TOKENIZER_CACHE": tmp, "TIKTOKEN_CACHE_DIR": tmp}), patch("tiktoken.get_encoding") as remote:
                with self.assertRaises(ValueError):
                    get_exact_encoding()
                remote.assert_not_called()
            self.assertEqual(sorted(Path(tmp).iterdir()), before)

    def test_verified_constructor_matches_installed_o200k_definition(self):
        import tiktoken
        exact = get_exact_encoding()
        baseline = tiktoken.get_encoding("o200k_base")
        samples = [
            "", "A purely synthetic task with number 12345.",
            "Synthetic user's schedule: 09:30 on Tuesday.\n", "合成示例，不是真实用户。",
            "Café and naïve text — plus emoji: 🙂", "\t  repeated  whitespace\n\nend",
        ]
        for text in samples:
            with self.subTest(length=len(text)):
                self.assertEqual(exact.encode(text), baseline.encode(text))

    def test_core_and_native_share_exact_counts(self):
        text = "An artificial memory record. " * 100
        self.assertEqual(count_agent_tokens(text), native_count(text))
        self.assertLessEqual(count_agent_tokens(truncate_agent_tokens(text, 17)), 17)
        self.assertEqual(count_agent_tokens(""), 0)
        self.assertEqual(truncate_agent_tokens(text, 0), "")

    def test_core_does_not_silently_approximate_on_missing_resource(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"PERSOSIM_TOKENIZER_CACHE": tmp, "TIKTOKEN_CACHE_DIR": tmp}):
            with self.assertRaises(FileNotFoundError):
                count_agent_tokens("must not use character counting")
            with self.assertRaises(FileNotFoundError):
                truncate_agent_tokens("must not use character truncation", 3)


if __name__ == "__main__":
    unittest.main()
