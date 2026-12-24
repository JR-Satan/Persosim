"""Allowlisted diagnostics for public-facing error summaries.

Do not serialize exception text, response bodies, URLs, headers, or arbitrary
provider diagnostics. Detailed conversation/evaluation evidence is kept by the
runtime's private artifacts, not by these error summaries.
"""
from __future__ import annotations

import math
from typing import Any

_SAFE_TYPES = {
    "Exception", "ValueError", "TypeError", "RuntimeError", "TimeoutError",
    "ConnectionError", "OSError", "FileNotFoundError", "PermissionError",
    "NotImplementedError", "MemoryError", "APIError", "APIStatusError",
    "APIConnectionError", "APITimeoutError", "InternalServerError",
    "RateLimitError", "BadRequestError", "AuthenticationError",
    "PermissionDeniedError", "NotFoundError", "ConflictError",
    "UnprocessableEntityError", "RuntimeRequestError", "RuntimeInteractionError",
}
_SAFE_CODES = {
    "rate_limit_exceeded", "insufficient_quota", "invalid_api_key",
    "authentication_error", "context_length_exceeded", "model_not_found",
    "bad_request", "timeout", "internal_error", "provider_error",
}
_NUMERIC_FIELDS = {
    "attempt", "attempts", "attempt_count", "transport_attempt_count",
    "max_attempts", "max_retries", "retry_count", "retry_limit",
    "status_code", "http_status", "timeout_seconds", "elapsed_seconds",
    "retryable", "recoverable", "response_count", "validation_attempt",
}
_CONTAINER_FIELDS = {"retry", "transport", "runtime", "attempt_summary"}


def _attribute(error: BaseException, name: str) -> Any:
    try:
        return getattr(error, name, None)
    except Exception:
        return None


def safe_diagnostics(value: Any, *, _depth: int = 0) -> dict[str, Any]:
    """Retain only documented numeric/boolean counters and stable error codes."""
    if not isinstance(value, dict) or _depth > 3:
        return {}
    result: dict[str, Any] = {}
    for key, item in value.items():
        if key in _NUMERIC_FIELDS and isinstance(item, (bool, int, float)):
            if not isinstance(item, float) or math.isfinite(item):
                result[key] = item
        elif key in {"code", "error_code"} and isinstance(item, str) and item in _SAFE_CODES:
            result[key] = item
        elif key in _CONTAINER_FIELDS:
            nested = safe_diagnostics(item, _depth=_depth + 1)
            if nested:
                result[key] = nested
    return result


def safe_error_details(error: BaseException) -> dict[str, Any]:
    name = type(error).__name__
    result: dict[str, Any] = {"exception_type": name if name in _SAFE_TYPES else "Exception"}
    status = _attribute(error, "status_code")
    if isinstance(status, int) and not isinstance(status, bool) and 100 <= status <= 599:
        result["status_code"] = status
    code = _attribute(error, "code")
    if isinstance(code, str) and code in _SAFE_CODES:
        result["error_code"] = code
    diagnostics = safe_diagnostics(_attribute(error, "diagnostics"))
    if diagnostics:
        result["diagnostics"] = diagnostics
    return result


def safe_error_message(error: BaseException) -> str:
    """Return a useful stable summary without ever calling str(error)."""
    details = safe_error_details(error)
    parts = [details["exception_type"]]
    if "status_code" in details:
        parts.append(f"HTTP {details['status_code']}")
    if "error_code" in details:
        parts.append(details["error_code"])
    return ": ".join(parts)
