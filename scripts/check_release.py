#!/usr/bin/env python3
"""Check a source release without printing credential values.

The default checks the entire directory, not merely Git-tracked files.  Use
--tracked to inspect the actual Git index blobs for a staged source release.
This is a release guard, not a proof that arbitrary datasets are anonymous.
"""
from __future__ import annotations

import argparse
import ast
import base64
import binascii
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
from typing import Iterator, NamedTuple
from urllib.parse import unquote

MAX_FILE_BYTES = 2 * 1024 * 1024
# These project-published inputs were reviewed as a complete release unit.  The
# manifest is bound here too: editing both it and a payload cannot grant entry.
REVIEWED_PUBLIC_DATA = {
    "data/20user_lifeline.json": (2192418, "dd104cef56b82e06e77257835cbfe9de74e66260567d7bdc35076827cade1dea"),
    "data/20user_eval.json": (5285809, "048b6c09e54f5b649d6031f61a860c8ffdd996b86c828a12fd732ab5d2302a22"),
    "data/100user_lifeline.json": (6626930, "f2dd42748856bf72441d992d55c2bb52b66ab3711b931501390c719cfd46b21b"),
    "data/100user_eval.json": (17389087, "6ee1683a57369cb07a9211500ad59611a68ba2a645770fa4da8c80d27fc04333"),
    "data/persona_instances_5x20.jsonl": (125537, "e2a634ff9a0ee6b4c36f2afe56478dad531a7cd82ea47051010c632a1c1886bb"),
    "data/input-manifest.json": (762, "09867dcde11827e522e33016232deca66ceee04179758bb94fd8ffb2618419a0"),
}
PUBLIC_DATA_README = "data/README.md"
FORBIDDEN_DIRS = {
    ".secrets", ".venv", "venv", "__pycache__", ".pytest_cache",
    ".mypy_cache", ".ruff_cache", ".model_cache", ".tokenizer-cache",
    ".cache", ".hf-cache", "outputs", "results", "runs", "pools",
    "snapshots", "node_modules", "build", "dist",
}
FORBIDDEN_SUFFIXES = {
    ".key", ".pem", ".p12", ".pfx", ".der", ".log", ".pyc", ".pyo",
    ".zip", ".tgz", ".gz", ".bz2", ".xz", ".tar", ".pdf", ".sqlite",
    ".sqlite3", ".db", ".npy", ".npz", ".pt", ".pth", ".bin",
}
TOKEN_PATTERNS = (
    ("provider-token", re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}\b")),
    ("google-token", re.compile(r"\bAIza[A-Za-z0-9_-]{35}\b")),
    ("github-token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b")),
    ("aws-access-key", re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b")),
    ("slack-token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{20,}\b")),
    ("private-key", re.compile(r"-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----")),
    ("server-specific-path", re.compile(r"/data/(?:hjr|yuyang|tongdou)(?:/[^\s\"'`<>)]*)?|/root/\.claude(?:/[^\s\"'`<>)]*)?")),
)
CREDENTIAL_NAME = (
    r"(?:[a-z][a-z0-9_-]*[_-])?"
    r"(?:api[-_]?key|key_[0-9]{2}|access[-_]?token|auth[-_]?token|password|client[-_]?secret|secret)"
)
CREDENTIAL_KEY = rf"(?:[\"'](?:{CREDENTIAL_NAME}|authorization)[\"']|{CREDENTIAL_NAME}|authorization)"
QUOTED_VALUE = re.compile(r"(?P<quote>[\"'])(?P<value>(?:\\.|(?!(?P=quote))[^\\\r\n])*)(?P=quote)")
ASSIGNMENT = re.compile(
    rf"(?<![\w\"'/-])(?P<name>{CREDENTIAL_KEY})(?:\s*\])?\s*[:=]\s*" + QUOTED_VALUE.pattern,
    re.I,
)
ENV_ASSIGNMENT = re.compile(
    rf"^[ \t]*(?:export[ \t]+)?(?:-[ \t]+)?(?P<name>{CREDENTIAL_KEY})"
    r"[ \t]*[:=][ \t]*(?P<value>[^\r\n]*)$", re.M | re.I,
)
FLOW_SCALAR_ASSIGNMENT = re.compile(
    rf"(?<![\w\"'/-])(?P<name>{CREDENTIAL_KEY})[ \t]*:[ \t]*"
    r'''(?P<value>(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\$\{[^}\r\n]*\}|[^\r\n,}])+)''', re.I,
)
QUOTED_SCALAR_KEY = r'''(?P<name>"(?:\\.|[^"\\])*"|'(?:''|[^'])*')'''
ESCAPED_FIELD_ASSIGNMENT = re.compile(
    r"^[ \t]*(?:-[ \t]+)?" + QUOTED_SCALAR_KEY + r"[ \t]*[:=][ \t]*(?P<value>[^\r\n]*)$", re.M,
)
ESCAPED_FLOW_ASSIGNMENT = re.compile(
    r"(?<![\w])" + QUOTED_SCALAR_KEY + r"[ \t]*:[ \t]*"
    r'''(?P<value>(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\$\{[^}\r\n]*\}|[^\r\n,}])+)''',
)
HEADER = re.compile(
    r"(?<![\w-])(?P<name>authorization|api-key)[ \t]*:[ \t]*"
    r'''(?P<value>[A-Za-z][A-Za-z0-9_-]*[ \t]+(?:"(?:\\.|[^"\\\r\n])*"|'(?:\\.|[^'\\\r\n])*')|[^"'\r\n]*)''', re.I,
)
PATH_ASSIGNMENT = re.compile(
    rf"(?<![\w-])[\"']?(?:{CREDENTIAL_NAME}|(?:[a-z][a-z0-9_-]*[_-])?(?:authorization|token|key))[\"']?\s*[:=]\s*(?P<value>[^\r\n]*)", re.I,
)
CREDENTIAL_URL = re.compile(
    r"\b(?:https?|socks5|postgres(?:ql)?|mysql|redis|mongodb(?:\+srv)?)://"
    r"(?P<user>[^\s/@]+):(?P<value>[^\s/@]*)@", re.I,
)
CREDENTIAL_QUERY = re.compile(
    r"[?&](?:api[-_]?key|access[-_]?token|auth[-_]?token|token|password|secret)="
    r"(?P<value>[^&\s\"'`#),\]]*)", re.I,
)
ENV_REFERENCE = re.compile(r"\$(?:[A-Za-z_][A-Za-z0-9_]*|\{[A-Za-z_][A-Za-z0-9_]*\})")
SCALAR_SUFFIXES = {".sh", ".yaml", ".yml", ".ini", ".cfg", ".conf", ".toml"}
ENVIRONMENT_CALLS = {"os.getenv", "getenv", "os.environ.get", "environ.get"}
PLACEHOLDERS = {
    "", "none", "null", "test", "test-key", "test_key", "test-api-key",
    "test_api_key", "dummy", "dummy-key", "unused", "not-used", "offline",
    "offline-key", "placeholder", "your-api-key", "your_api_key", "replace-me",
    "replace_me", "changeme", "change-me", "sample", "example", "x",
    "your-access-token", "your_access_token", "your-auth-token", "your_auth_token",
    "your-password", "your_password", "your-client-secret", "your_client_secret",
    "your-secret", "your_secret", "your-token", "your_token",
}
BRACKET_PLACEHOLDERS = PLACEHOLDERS | {
    "api-key", "api_key", "access-token", "access_token", "auth-token", "auth_token",
    "password", "client-secret", "client_secret", "secret", "token", "username", "user",
}
URL_USER_PLACEHOLDERS = {"user", "username", "your-user", "your_user", "your-username", "your_username"}


class Finding(NamedTuple):
    path: str
    line: int
    rule: str
    message: str


class ScanResult(NamedTuple):
    scanned_files: int
    findings: list[Finding]


def safe_path(path: PurePosixPath) -> str:
    """Unsafe names get an opaque stable identity, never partial disclosure."""
    value = path.as_posix()
    unsafe = any(pattern.search(value) for _, pattern in TOKEN_PATTERNS)
    unsafe = unsafe or any(credential_matches(value)) or PATH_ASSIGNMENT.search(value) is not None
    if unsafe:
        identity = hashlib.sha256(value.encode("utf-8", errors="surrogatepass")).hexdigest()[:16]
        return f"[redacted]-{identity}"
    # Escape every terminal control, including ESC; JSON is not the only output.
    return "".join(
        f"\\x{ord(char):02x}" if ord(char) < 32 or ord(char) == 127
        else f"\\u{ord(char):04x}" if 0xD800 <= ord(char) <= 0xDFFF else char
        for char in value
    )


def path_rule(path: PurePosixPath) -> str | None:
    """Reject secret-bearing names, not merely redact their diagnostics."""
    value = path.as_posix()
    if any(pattern.search(value) for _, pattern in TOKEN_PATTERNS):
        return "sensitive-path"
    if PATH_ASSIGNMENT.search(value) or any(credential_matches(value)):
        return "sensitive-path"
    return None


def directory_rule(path: PurePosixPath) -> str | None:
    if ".git" in path.parts:
        return "git-history"
    if (rule := path_rule(path)):
        return rule
    if any(
        part in FORBIDDEN_DIRS or part.startswith(".venv-")
        or part.endswith(".egg-info") for part in path.parts
    ):
        return "private-or-generated-directory"
    return None


def file_rule(path: PurePosixPath) -> str | None:
    if (rule := path_rule(path)):
        return rule
    name = path.name.lower()
    if path.parts[0] == "data" and path.as_posix() not in REVIEWED_PUBLIC_DATA and path.as_posix() != PUBLIC_DATA_README:
        return "real-dataset"
    if name == ".env" or (name.startswith(".env.") and name != ".env.example"):
        return "private-configuration"
    if ".local." in name or name.endswith(".local") or ".secret." in name:
        return "private-configuration"
    if path.parts[:2] == ("configs", "llm") and ".example." not in name and name != "readme.md":
        return "private-configuration"
    if path.suffix.lower() in FORBIDDEN_SUFFIXES:
        return "private-or-generated-file"
    if path.suffix.lower() == ".jsonl" and path.as_posix() not in REVIEWED_PUBLIC_DATA and path.parts[:2] != ("examples", "synthetic"):
        return "run-or-dataset-artifact"
    return directory_rule(path.parent)


def is_placeholder(value: str, *, test_file: bool = False) -> bool:
    # The compatibility argument never exempts a test directory or a short key.
    stripped = value.strip()
    if stripped.lower() in PLACEHOLDERS or stripped == "...":
        return True
    if ENV_REFERENCE.fullmatch(stripped):
        return True
    if stripped.startswith("<") and stripped.endswith(">"):
        return bool(stripped[1:-1]) and stripped[1:-1].lower() in BRACKET_PLACEHOLDERS
    if stripped and set(stripped) <= {"*"}:
        return True
    return re.fullmatch(r"test-[0-9]{1,3}", stripped, re.I) is not None


def strip_inline_comment(value: str, *, ini: bool = False) -> str:
    """Remove separated comments, but preserve hashes inside quoted/escaped text."""
    quote = None
    escaped = False
    for index, char in enumerate(value):
        if escaped:
            escaped = False
            continue
        if char == "\\" and quote != "'":
            escaped = True
        elif quote:
            if char == quote:
                quote = None
        elif char in "\"'":
            quote = char
        elif char in ("#;" if ini else "#") and (index == 0 or value[index - 1].isspace()):
            return value[:index].rstrip()
    return value.rstrip()


def scalar_value(value: str) -> tuple[str, bool]:
    stripped = value.strip()
    if not stripped.startswith(("\"", "'")):
        return stripped, True
    match = QUOTED_VALUE.fullmatch(stripped)
    return (match.group("value"), True) if match else (stripped, False)


def credential_value_rule(name: str, value: str) -> str | None:
    name = name.strip("\"'").lower()
    rule = "literal-credential"
    if name == "authorization":
        if is_placeholder(value):
            return None
        # Basic, Digest, Token and other literal schemes are credentials too.
        scheme = re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*(?:[ \t]+([\s\S]*))?", value.strip())
        if scheme and scheme.group(1) is not None:
            value = scheme.group(1)
            if value.startswith(("'", '"')):
                decoded, supported = scalar_value(value)
                if supported:
                    value = decoded
        elif scheme and value.strip().lower() in {"bearer", "basic", "digest", "token", "negotiate"}:
            value = ""
        rule = "credential-header"
    elif name == "api-key":
        rule = "credential-header"
    return None if is_placeholder(value) else rule


def credential_matches(text: str) -> Iterator[tuple[int, str]]:
    for match in ASSIGNMENT.finditer(text):
        if (rule := credential_value_rule(match.group("name"), match.group("value"))):
            yield match.start(), rule
    for match in HEADER.finditer(text):
        value = strip_inline_comment(match.group("value")).strip()
        if (rule := credential_value_rule(match.group("name"), value)):
            yield match.start(), rule
    for match in CREDENTIAL_URL.finditer(text):
        user = unquote(match.group("user"))
        value = unquote(match.group("value"))
        if not is_placeholder(value) or not (is_placeholder(user) or user.lower() in URL_USER_PLACEHOLDERS):
            yield match.start(), "credential-url"
    for match in CREDENTIAL_QUERY.finditer(text):
        if not is_placeholder(unquote(match.group("value"))):
            yield match.start(), "credential-query"


def dotted_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return dotted_name(node.value) + "." + node.attr
    return ""


def environment_default(node: ast.Call) -> ast.AST | None:
    if len(node.args) > 1:
        return node.args[1]
    return next((item.value for item in node.keywords if item.arg == "default"), None)


def literal_text(node: ast.AST) -> str | None:
    """Read constant string syntax only; do not evaluate expressions or imports."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = literal_text(node.left), literal_text(node.right)
        return left + right if left is not None and right is not None else None
    if isinstance(node, ast.JoinedStr) and all(isinstance(item, ast.Constant) for item in node.values):
        return "".join(str(item.value) for item in node.values)
    if isinstance(node, ast.Call) and dotted_name(node.func) == "str" and len(node.args) == 1 and not node.keywords:
        argument = node.args[0]
        if isinstance(argument, ast.Constant) and isinstance(argument.value, (str, bytes, int, bool, float)):
            return str(argument.value)
    return None


def literal_fragments(node: ast.AST) -> str:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return literal_fragments(node.left) + literal_fragments(node.right)
    if isinstance(node, ast.JoinedStr):
        return "".join(literal_fragments(item) for item in node.values)
    return ""


def encoded_literal_bytes(node: ast.AST) -> bytes | None:
    """Decode a bounded set of literal syntax without invoking inspected code."""
    if isinstance(node, ast.Constant) and isinstance(node.value, bytes):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = encoded_literal_bytes(node.left), encoded_literal_bytes(node.right)
        return left + right if left is not None and right is not None else None
    if not isinstance(node, ast.Call) or len(node.args) != 1 or node.keywords:
        return None
    function = dotted_name(node.func)
    argument = literal_text(node.args[0])
    if argument is None and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, bytes):
        argument = node.args[0].value
    if argument is None:
        return None
    try:
        if function in {"base64.b64decode", "b64decode"}:
            return base64.b64decode(argument, validate=True)
        if function in {"base64.urlsafe_b64decode", "urlsafe_b64decode"}:
            return base64.b64decode(argument, altchars=b"-_", validate=True)
        if function == "bytes.fromhex" and isinstance(argument, str):
            return bytes.fromhex(argument)
    except (ValueError, binascii.Error, UnicodeError):
        return None
    return None


def decoded_credential_literal(node: ast.AST) -> str | None:
    encoded = encoded_literal_bytes(node)
    encoding = "utf-8"
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "decode":
        if len(node.args) > 1 or node.keywords:
            return None
        if node.args:
            encoding = literal_text(node.args[0])
            if encoding not in {"utf-8", "utf8", "ascii"}:
                return None
        encoded = encoded_literal_bytes(node.func.value)
    if encoded is not None:
        try:
            return encoded.decode(encoding)
        except UnicodeError:
            pass
    return None


def unsupported_credential_expression(node: ast.AST) -> bool:
    """Unknown transformations require review; plain runtime references do not."""
    if isinstance(node, ast.Call):
        function = dotted_name(node.func)
        if decoded_credential_literal(node) is not None:
            return False
        if function in ENVIRONMENT_CALLS:
            default = environment_default(node)
            return default is not None and unsupported_credential_expression(default)
        if function in {"field", "Field"}:
            if any(item.arg == "default_factory" and not isinstance(item.value, ast.Constant) for item in node.keywords):
                return True
            default = next((item.value for item in node.keywords if item.arg == "default"), None)
            return default is not None and unsupported_credential_expression(default)
        if function in {"str", "len", "_require"} or isinstance(node.func, ast.Attribute) and node.func.attr == "get":
            return any(unsupported_credential_expression(argument) for argument in node.args)
        return True
    if isinstance(node, (ast.BinOp, ast.BoolOp, ast.IfExp, ast.JoinedStr)):
        return any(unsupported_credential_expression(child) for child in ast.iter_child_nodes(node))
    if isinstance(node, (ast.Attribute, ast.Subscript, ast.FormattedValue)):
        return unsupported_credential_expression(node.value)
    return False


def unsafe_credential_expression(node: ast.AST, name: str) -> bool:
    literal = literal_text(node)
    if literal is None:
        literal = decoded_credential_literal(node)
    if literal is not None:
        return credential_value_rule(name, literal) is not None
    if isinstance(node, ast.Constant):
        return node.value is not None and credential_value_rule(name, str(node.value)) is not None
    if isinstance(node, (ast.BinOp, ast.JoinedStr)):
        fragments = literal_fragments(node)
        return bool(fragments) and credential_value_rule(name, fragments) is not None
    if isinstance(node, ast.Call) and dotted_name(node.func) in ENVIRONMENT_CALLS:
        default = environment_default(node)
        return default is not None and unsafe_credential_expression(default, name)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get":
        default = environment_default(node)
        return default is not None and unsafe_credential_expression(default, name)
    if isinstance(node, ast.Call) and dotted_name(node.func) in {"field", "Field"}:
        default = next((item.value for item in node.keywords if item.arg == "default"), None)
        return default is not None and unsafe_credential_expression(default, name)
    if isinstance(node, ast.BoolOp):
        return any(unsafe_credential_expression(value, name) for value in node.values)
    if isinstance(node, ast.IfExp):
        return unsafe_credential_expression(node.body, name) or unsafe_credential_expression(node.orelse, name)
    return False


def credential_target(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
        return node.slice.value
    return ""


def python_credential_matches(text: str) -> Iterator[tuple[int, str]]:
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError):
        if re.search(r"\b(?:os\.)?(?:getenv|environ\.get)\s*\(", text) or re.search(rf"{CREDENTIAL_KEY}\s*[:=]", text, re.I):
            yield 1, "unsupported-credential-expression"
        return
    for node in ast.walk(tree):
        pairs: list[tuple[str, ast.AST]] = []
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            pairs.extend((credential_target(target), node.value) for target in targets)
        elif isinstance(node, ast.Dict):
            pairs.extend(
                (key.value, value) for key, value in zip(node.keys, node.values)
                if isinstance(key, ast.Constant) and isinstance(key.value, str)
            )
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            # Inspect decoded literal templates, not quote boundaries between
            # separate Python tokens (which are not credential assignments).
            for _, rule in credential_matches(node.value):
                yield node.lineno, rule
            for match in ENV_ASSIGNMENT.finditer(node.value):
                value, _ = scalar_value(strip_inline_comment(match.group("value")))
                if (rule := credential_value_rule(match.group("name"), value)):
                    yield node.lineno, rule
            if node.value.lstrip().startswith(("{", "[")):
                for rule in json_credential_rules(node.value, required=False):
                    yield node.lineno, rule
        elif isinstance(node, ast.Call) and dotted_name(node.func) in ENVIRONMENT_CALLS:
            key = node.args[0] if node.args else next((item.value for item in node.keywords if item.arg == "key"), None)
            default = environment_default(node)
            if isinstance(key, ast.Constant) and isinstance(key.value, str) and default is not None:
                # Bare KEY/TOKEN are also common credential environment names.
                if re.fullmatch(CREDENTIAL_NAME + r"|(?:[a-z][a-z0-9_]*_)?(?:key|token)", key.value, re.I):
                    pairs.append(("api_key", default))
        if isinstance(node, ast.Call):
            pairs.extend((item.arg, item.value) for item in node.keywords if item.arg is not None)
        for name, value in pairs:
            if re.fullmatch(CREDENTIAL_NAME + "|authorization", name, re.I):
                if unsafe_credential_expression(value, name):
                    yield node.lineno, "credential-header" if name.lower() in {"authorization", "api-key"} else "literal-credential"
                elif unsupported_credential_expression(value):
                    yield node.lineno, "unsupported-credential-expression"


def has_indented_continuation(text: str, match: re.Match[str]) -> bool:
    current = match.group(0)
    indent = len(current) - len(current.lstrip(" \t"))
    for line in text[match.end():].splitlines():
        if not line.strip() or line.lstrip().startswith(("#", ";")):
            continue
        return len(line) - len(line.lstrip(" \t")) > indent
    return False


def json_credential_rules(text: str, *, required: bool = True) -> Iterator[str]:
    """Inspect decoded JSON names; duplicate or invalid JSON is not certified."""
    def object_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result
    def reject_constant(_value):
        raise ValueError("Non-JSON constant")
    try:
        document = json.loads(text, object_pairs_hook=object_pairs, parse_constant=reject_constant)
    except json.JSONDecodeError:
        if required:
            yield "unsupported-json"
        return
    except (ValueError, RecursionError):
        yield "unsupported-json"
        return
    pending = [document]
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            for key, item in value.items():
                if re.fullmatch(CREDENTIAL_NAME + "|authorization", key, re.I):
                    if isinstance(item, (dict, list)):
                        yield "unsupported-credential-scalar"
                    elif (rule := credential_value_rule(key, "" if item is None else str(item))):
                        yield rule
                pending.append(item)
        elif isinstance(value, list):
            pending.extend(value)


def markdown_blocks(text: str) -> Iterator[tuple[int, str, str]]:
    """Read fenced snippets with their original line offsets, without execution."""
    opening = None
    body = []
    language = ""
    fence = ""
    for index, line in enumerate(text.splitlines(), 1):
        match = re.match(r"^[ \t]*(`{3,}|~{3,})([^\r\n]*)$", line)
        if opening is None:
            if match:
                fence, language = match.group(1), match.group(2).strip().lower().split(" ", 1)[0]
                opening = index + 1
                body = []
        elif re.fullmatch(r"[ \t]*" + re.escape(fence[0]) + "{" + str(len(fence)) + r",}[ \t]*", line):
            yield opening, language, "\n".join(body)
            opening = None
        else:
            body.append(line)
    if opening is not None:
        yield opening, language, "\n".join(body)


def scalar_credential_matches(text: str, suffix: str) -> Iterator[tuple[int, str]]:
    config_scalar = suffix not in {".sh", ".env"}
    for match in ENV_ASSIGNMENT.finditer(text):
        line = text.count("\n", 0, match.start()) + 1
        value, supported = scalar_value(strip_inline_comment(match.group("value"), ini=suffix in {".ini", ".cfg", ".conf"}))
        if config_scalar and (not supported or value.startswith(("|", ">", "!", "&", "[", "{")) or not value and has_indented_continuation(text, match)):
            yield line, "unsupported-credential-scalar"
        elif (rule := credential_value_rule(match.group("name"), value)):
            yield line, rule
    if suffix in {".yaml", ".yml"}:
        for match in FLOW_SCALAR_ASSIGNMENT.finditer(text):
            value, supported = scalar_value(strip_inline_comment(match.group("value")))
            line = text.count("\n", 0, match.start()) + 1
            if not supported or value.startswith(("|", ">", "!", "&", "[", "{")):
                yield line, "unsupported-credential-scalar"
            elif (rule := credential_value_rule(match.group("name"), value)):
                yield line, rule
    for expression in ([ESCAPED_FIELD_ASSIGNMENT, ESCAPED_FLOW_ASSIGNMENT] if suffix in {".yaml", ".yml"} else [ESCAPED_FIELD_ASSIGNMENT]):
        for match in expression.finditer(text):
            encoded_name = match.group("name")
            try:
                name = json.loads(encoded_name) if encoded_name.startswith('"') else encoded_name[1:-1].replace("''", "'")
            except ValueError:
                if re.search(r"api|key|secret|auth|password|token", encoded_name, re.I):
                    yield text.count("\n", 0, match.start()) + 1, "unsupported-credential-scalar"
                continue
            if not re.fullmatch(CREDENTIAL_NAME + "|authorization", name, re.I):
                continue
            value, supported = scalar_value(strip_inline_comment(match.group("value"), ini=suffix in {".ini", ".cfg", ".conf"}))
            line = text.count("\n", 0, match.start()) + 1
            if not supported or value.startswith(("|", ">", "!", "&", "[", "{")) or not value and has_indented_continuation(text, match):
                yield line, "unsupported-credential-scalar"
            elif (rule := credential_value_rule(name, value)):
                yield line, rule


def content_findings(path: PurePosixPath, text: str) -> list[Finding]:
    findings: list[Finding] = []
    location = safe_path(path)
    seen: set[tuple[int, str]] = set()

    def add(line: int, rule: str) -> None:
        if (line, rule) not in seen:
            findings.append(Finding(location, line, rule, "Remove or replace this release-unsafe value."))
            seen.add((line, rule))

    for rule, pattern in TOKEN_PATTERNS:
        for match in pattern.finditer(text):
            add(text.count("\n", 0, match.start()) + 1, rule)
    for start, rule in credential_matches(text):
        add(text.count("\n", 0, start) + 1, rule)
    suffix = path.suffix.lower()
    if path.name.startswith(".env") or suffix in SCALAR_SUFFIXES:
        for line, rule in scalar_credential_matches(text, ".env" if path.name.startswith(".env") else suffix):
            add(line, rule)
    if suffix == ".json" or text.lstrip().startswith(("{", "[")):
        for rule in json_credential_rules(text, required=suffix == ".json"):
            add(1, rule)
    if suffix == ".jsonl":
        for line, row in enumerate(text.splitlines(), 1):
            if row.strip():
                for rule in json_credential_rules(row):
                    add(line, rule)
    if suffix == ".md":
        scalar_languages = {
            "": ".ini", "yaml": ".yaml", "yml": ".yml", "ini": ".ini",
            "cfg": ".cfg", "conf": ".conf", "toml": ".toml",
            "sh": ".sh", "bash": ".sh", "shell": ".sh", "env": ".env", "dotenv": ".env",
        }
        for offset, language, snippet in markdown_blocks(text):
            if language in scalar_languages:
                for line, rule in scalar_credential_matches(snippet, scalar_languages[language]):
                    add(offset + line - 1, rule)
            if language == "json" or snippet.lstrip().startswith(("{", "[")):
                for rule in json_credential_rules(snippet, required=language == "json"):
                    add(offset, rule)
            if language in {"python", "py"}:
                for line, rule in python_credential_matches(snippet):
                    add(offset + line - 1, rule)
    if suffix == ".py":
        try:
            for line, rule in python_credential_matches(text):
                add(line, rule)
        except RecursionError:
            add(1, "unsupported-credential-expression")
    return findings


def scan_tree(
    root: Path, *, tracked: bool = False, max_bytes: int = MAX_FILE_BYTES,
    require_public_data: bool = False,
) -> ScanResult:
    if not root.is_dir():
        return ScanResult(0, [Finding(".", 0, "invalid-root", "Source root is not a directory.")])
    findings: list[Finding] = []
    paths: list[PurePosixPath] = []
    indexed: dict[PurePosixPath, tuple[str, str]] = {}
    if tracked:
        try:
            raw = subprocess.check_output(["git", "-C", str(root), "ls-files", "--stage", "-z"], stderr=subprocess.DEVNULL)
            for record in raw.split(b"\0"):
                if not record:
                    continue
                metadata, name = record.split(b"\t", 1)
                mode, object_id, stage = (part.decode("ascii") for part in metadata.split())
                rel = PurePosixPath(os.fsdecode(name))
                if stage != "0":
                    findings.append(Finding(safe_path(rel), 0, "unmerged-index", "Resolve the index conflict before releasing files."))
                    continue
                if re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", object_id) is None:
                    raise ValueError("Invalid index object identifier")
                paths.append(rel)
                indexed[rel] = (mode, object_id)
        except (OSError, ValueError, UnicodeError, subprocess.CalledProcessError):
            return ScanResult(0, [Finding(".", 0, "git-enumeration", "Cannot enumerate tracked release files.")])
        if not paths and not findings:
            return ScanResult(0, [Finding(".", 0, "empty-tracked-release", "No files are tracked; use the default directory scan before staging.")])
    else:
        def walk_error(_error: OSError) -> None:
            findings.append(Finding(".", 0, "read-error", "Cannot enumerate part of the source tree."))
        for base, dirs, files in os.walk(root, followlinks=False, onerror=walk_error):
            base_path = Path(base)
            keep: list[str] = []
            for name in sorted(dirs):
                child = base_path / name
                rel = PurePosixPath(child.relative_to(root).as_posix())
                if child.is_symlink():
                    findings.append(Finding(safe_path(rel), 0, "symlink", "A release must not depend on linked external files."))
                elif name == ".git" and base_path == root:
                    continue
                elif (rule := directory_rule(rel)):
                    findings.append(Finding(safe_path(rel), 0, rule, "Exclude this directory from the source release."))
                else:
                    keep.append(name)
            dirs[:] = keep
            for name in sorted(files):
                if name == ".git":
                    findings.append(Finding(".git", 0, "linked-git-history", "Do not include a worktree link or old Git metadata in a release."))
                else:
                    paths.append(PurePosixPath((base_path / name).relative_to(root).as_posix()))
    scanned = 0
    for rel in sorted(set(paths)):
        location = safe_path(rel)
        if rel.is_absolute() or ".." in rel.parts:
            findings.append(Finding(location, 0, "invalid-path", "Release paths must remain inside the source root."))
            continue
        if (rule := file_rule(rel)):
            findings.append(Finding(location, 0, rule, "Exclude this private or generated file from the release."))
            continue
        reviewed_data = REVIEWED_PUBLIC_DATA.get(rel.as_posix())
        path = root.joinpath(*rel.parts)
        try:
            if tracked:
                mode, object_id = indexed[rel]
                if mode == "120000":
                    findings.append(Finding(location, 0, "symlink", "A release must not depend on linked external files."))
                    continue
                if mode not in {"100644", "100755"}:
                    findings.append(Finding(location, 0, "non-regular-file", "Only regular source files may be released."))
                    continue
                size = int(subprocess.check_output(["git", "--no-replace-objects", "-C", str(root), "cat-file", "-s", object_id], stderr=subprocess.DEVNULL))
                if reviewed_data is not None and size != reviewed_data[0]:
                    findings.append(Finding(location, 0, "public-data-size-mismatch", "Public input differs from the reviewed byte count."))
                    continue
                if reviewed_data is None and size > max_bytes:
                    findings.append(Finding(location, 0, "oversized-file", "File exceeds the source-release scan limit; review it explicitly."))
                    continue
                # Inspect the actual index blob, not a potentially cleaned
                # working-tree file hiding a credential that is still staged.
                raw = subprocess.check_output(["git", "--no-replace-objects", "-C", str(root), "cat-file", "blob", object_id], stderr=subprocess.DEVNULL)
            else:
                info = path.lstat()
                if path.is_symlink() or any(root.joinpath(*rel.parts[:i]).is_symlink() for i in range(1, len(rel.parts))):
                    findings.append(Finding(location, 0, "symlink", "A release must not depend on linked external files."))
                    continue
                if not stat.S_ISREG(info.st_mode):
                    findings.append(Finding(location, 0, "non-regular-file", "Only regular source files may be released."))
                    continue
                if reviewed_data is not None and info.st_size != reviewed_data[0]:
                    findings.append(Finding(location, 0, "public-data-size-mismatch", "Public input differs from the reviewed byte count."))
                    continue
                if reviewed_data is None and info.st_size > max_bytes:
                    findings.append(Finding(location, 0, "oversized-file", "File exceeds the source-release scan limit; review it explicitly."))
                    continue
                raw = path.read_bytes()
        except (OSError, ValueError, subprocess.CalledProcessError):
            findings.append(Finding(location, 0, "read-error", "Cannot read this release file."))
            continue
        if reviewed_data is not None:
            if hashlib.sha256(raw).hexdigest() != reviewed_data[1]:
                findings.append(Finding(location, 0, "public-data-hash-mismatch", "Public input differs from the reviewed SHA-256."))
                continue
            # The digest certifies the already reviewed bytes; never content-scan
            # an oversized input whose digest did not match that review.
            scanned += 1
            continue
        if b"\0" in raw:
            findings.append(Finding(location, 0, "binary-file", "Unexpected binary content requires explicit review."))
            continue
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            findings.append(Finding(location, 0, "non-utf8-file", "Content cannot be scanned as UTF-8 source."))
            continue
        scanned += 1
        findings.extend(content_findings(rel, text))
    path_set = set(paths)
    data_present = any(rel.parts and rel.parts[0] == "data" for rel in path_set)
    if not tracked:
        data_path = root / "data"
        data_present = data_present or data_path.exists() or data_path.is_symlink()
    if data_present or require_public_data:
        required_data = set(REVIEWED_PUBLIC_DATA) | {PUBLIC_DATA_README}
        for name in sorted(required_data - {rel.as_posix() for rel in path_set}):
            findings.append(Finding(name, 0, "missing-public-data", "Restore the complete reviewed public data set."))
    if not paths and not findings:
        findings.append(Finding(".", 0, "empty-release", "The source release contains no files."))
    return ScanResult(scanned, sorted(findings, key=lambda item: (item.path, item.line, item.rule)))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--tracked", action="store_true", help="Check the actual Git index blobs (staged/tracked release), not local working-tree content.")
    parser.add_argument("--json", action="store_true", help="Print machine-readable locations and rules; never print matching values.")
    args = parser.parse_args(argv)
    result = scan_tree(args.root.resolve(), tracked=args.tracked, require_public_data=True)
    if args.json:
        print(json.dumps({"scanned_files": result.scanned_files, "findings": [item._asdict() for item in result.findings]}, indent=2))
    else:
        for finding in result.findings:
            print(f"{finding.path}:{finding.line}: {finding.rule}: {finding.message}")
        print(f"Release check: {result.scanned_files} files scanned, {len(result.findings)} findings.")
    return 1 if result.findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
