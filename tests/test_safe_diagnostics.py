from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from personsim_eval.safe_diagnostics import safe_diagnostics, safe_error_details, safe_error_message


class SafeDiagnosticsTests(unittest.TestCase):
    def test_error_text_and_nested_provider_fields_are_not_serialized(self):
        marker = "sk-" + "a" * 24
        error = RuntimeError(marker + " private request and conversation")
        error.status_code = 429
        error.code = "rate_limit_exceeded"
        error.diagnostics = {
            "api_key": marker, "body": marker, "url": marker,
            "attempt_count": 2, "retryable": True,
            "transport": {"response_count": 3, "headers": {"Authorization": marker}},
        }
        details = safe_error_details(error)
        summary = safe_error_message(error)
        self.assertNotIn(marker, json.dumps(details) + summary)
        self.assertEqual(details["status_code"], 429)
        self.assertEqual(details["diagnostics"]["attempt_count"], 2)
        self.assertEqual(details["diagnostics"]["transport"], {"response_count": 3})
        self.assertEqual(summary, "RuntimeError: HTTP 429: rate_limit_exceeded")

    def test_no_arbitrary_strings_under_allowed_fields(self):
        marker = "private-" + "x" * 24
        self.assertEqual(safe_diagnostics({"attempt_count": marker, "code": marker}), {})

    def test_exception_string_is_never_called(self):
        class SensitiveError(Exception):
            def __str__(self):
                raise AssertionError("Exception text must not be inspected")
        self.assertEqual(safe_error_message(SensitiveError()), "Exception")

    def test_unknown_status_and_nonfinite_values_are_dropped(self):
        error = ValueError("private input")
        error.status_code = True
        error.code = "private-code"
        self.assertEqual(safe_error_details(error), {"exception_type": "ValueError"})
        self.assertEqual(safe_diagnostics({"elapsed_seconds": float("nan")}), {})


if __name__ == "__main__":
    unittest.main()
