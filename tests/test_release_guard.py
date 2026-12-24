from __future__ import annotations

import importlib.util
import base64
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_release.py"
SPEC = importlib.util.spec_from_file_location("personsim_release_guard", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
GUARD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GUARD)


class ReleaseGuardTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="personsim-release-guard.")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def write(self, name, text):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def rules(self, **kwargs):
        return {item.rule for item in GUARD.scan_tree(self.root, **kwargs).findings}

    def cli(self, *flags):
        return subprocess.run(
            [sys.executable, "-I", "-B", str(SCRIPT), "--root", str(self.root), *flags],
            capture_output=True, text=True,
        )

    def assert_rejected_cli_redacts(self, *sentinels):
        for flags in ((), ("--json",)):
            run = self.cli(*flags)
            self.assertEqual(run.returncode, 1)
            for sentinel in sentinels:
                self.assertNotIn(sentinel, run.stdout + run.stderr)
            if flags:
                self.assertTrue(json.loads(run.stdout)["findings"])

    def install_public_data_fixture(self):
        names = (
            "data/20user_lifeline.json",
            "data/20user_eval.json",
            "data/100user_lifeline.json",
            "data/100user_eval.json",
            "data/persona_instances_5x20.jsonl",
        )
        reviewed = {}
        files = {}
        for name in names:
            raw = (json.dumps({"artificial_fixture": PurePosixPath(name).stem}, sort_keys=True) + "\n").encode()
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_bytes(raw)
            digest = hashlib.sha256(raw).hexdigest()
            reviewed[name] = (len(raw), digest)
            files[PurePosixPath(name).name] = {"bytes": len(raw), "sha256": digest}
        manifest = (json.dumps({"files": files, "license": "MIT"}, indent=2, sort_keys=True) + "\n").encode()
        (self.root / "data/input-manifest.json").write_bytes(manifest)
        reviewed["data/input-manifest.json"] = (len(manifest), hashlib.sha256(manifest).hexdigest())
        self.write("data/README.md", "")
        patcher = mock.patch.object(GUARD, "REVIEWED_PUBLIC_DATA", reviewed)
        patcher.start()
        self.addCleanup(patcher.stop)
        return reviewed

    def git(self, *arguments, input=None, check=True):
        return subprocess.run(
            ["git", "-C", str(self.root), *arguments],
            input=input, check=check, capture_output=True, text=True,
        )

    def test_safe_templates_and_synthetic_examples(self):
        self.write(".env.example", "PERSONSIM_API_KEY=\n")
        self.write("configs/llm/api.example.md", 'api_key="${PERSONSIM_API_KEY}"\n')
        self.write("examples/synthetic/demo.jsonl", '{"synthetic": true}\n')
        self.write("docs/README.md", "Read the included data documentation.\n")
        self.assertEqual(self.rules(), set())

    def test_exact_public_data_is_allowed_above_the_generic_size_limit(self):
        self.install_public_data_fixture()
        result = GUARD.scan_tree(self.root, max_bytes=1)
        self.assertEqual(result.findings, [])
        self.assertEqual(result.scanned_files, 7)

    def test_release_cli_requires_public_data_even_without_a_data_directory(self):
        self.write("README.md", "Project source fixture.\n")
        run = self.cli("--json")
        self.assertEqual(run.returncode, 1)
        findings = json.loads(run.stdout)["findings"]
        self.assertEqual({item["rule"] for item in findings}, {"missing-public-data"})
        self.assertEqual(len(findings), 7)

    def test_shipped_public_data_matches_hardcoded_review_and_manifest(self):
        root = SCRIPT.resolve().parents[1]
        manifest_path = root / "data/input-manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["license"], "MIT")
        expected_files = {
            PurePosixPath(name).name: {"bytes": size, "sha256": digest}
            for name, (size, digest) in GUARD.REVIEWED_PUBLIC_DATA.items()
            if name != "data/input-manifest.json"
        }
        self.assertEqual(manifest["files"], expected_files)
        self.assertEqual(len(expected_files), 5)
        for name, (size, digest) in GUARD.REVIEWED_PUBLIC_DATA.items():
            raw = (root / name).read_bytes()
            self.assertEqual(len(raw), size, name)
            self.assertEqual(hashlib.sha256(raw).hexdigest(), digest, name)

    def test_public_data_same_length_tampering_fails_hash_verification(self):
        self.install_public_data_fixture()
        path = self.root / "data/20user_eval.json"
        raw = path.read_bytes()
        path.write_bytes(b"X" + raw[1:])
        result = GUARD.scan_tree(self.root, max_bytes=1)
        self.assertEqual({item.rule for item in result.findings}, {"public-data-hash-mismatch"})
        self.assertEqual({item.path for item in result.findings}, {"data/20user_eval.json"})

    def test_public_data_wrong_size_is_rejected_before_oversized_scanning(self):
        self.install_public_data_fixture()
        path = self.root / "data/100user_eval.json"
        path.write_bytes(path.read_bytes() + b" ")
        result = GUARD.scan_tree(self.root, max_bytes=1)
        self.assertEqual({item.rule for item in result.findings}, {"public-data-size-mismatch"})
        self.assertNotIn("oversized-file", {item.rule for item in result.findings})

    def test_modified_public_manifest_cannot_authorize_itself(self):
        self.install_public_data_fixture()
        path = self.root / "data/input-manifest.json"
        raw = path.read_bytes()
        self.assertIn(b'"MIT"', raw)
        path.write_bytes(raw.replace(b'"MIT"', b'"MIU"', 1))
        result = GUARD.scan_tree(self.root)
        self.assertEqual({item.rule for item in result.findings}, {"public-data-hash-mismatch"})
        self.assertEqual({item.path for item in result.findings}, {"data/input-manifest.json"})

    def test_missing_and_extra_public_data_are_rejected(self):
        self.install_public_data_fixture()
        missing = "data/100user_lifeline.json"
        (self.root / missing).unlink()
        self.write("data/unreviewed.json", "{}\n")
        result = GUARD.scan_tree(self.root)
        self.assertEqual({item.rule for item in result.findings}, {"missing-public-data", "real-dataset"})
        self.assertIn(missing, {item.path for item in result.findings if item.rule == "missing-public-data"})

    def test_tracked_public_data_validates_index_blobs_not_working_tree(self):
        self.install_public_data_fixture()
        self.git("init", "--quiet")
        self.git("add", "--", "data")
        result = GUARD.scan_tree(self.root, tracked=True, max_bytes=1)
        self.assertEqual(result.findings, [])
        path = self.root / "data/20user_lifeline.json"
        original = path.read_bytes()
        modified = b"X" + original[1:]
        path.write_bytes(modified)
        self.assertEqual(GUARD.scan_tree(self.root, tracked=True, max_bytes=1).findings, [])
        self.assertEqual({item.rule for item in GUARD.scan_tree(self.root).findings}, {"public-data-hash-mismatch"})
        self.git("add", "--", "data/20user_lifeline.json")
        path.write_bytes(original)
        result = GUARD.scan_tree(self.root, tracked=True, max_bytes=1)
        self.assertEqual({item.rule for item in result.findings}, {"public-data-hash-mismatch"})
        self.assertEqual(GUARD.scan_tree(self.root).findings, [])

    def test_filled_environment_template_is_not_release_safe(self):
        self.write(".env.example", "PERSONSIM_API_KEY=" + "not-a-public-placeholder\n")
        self.assertIn("literal-credential", self.rules())
        self.write(".env.example", "PERSONSIM_API_KEY=${EXTERNAL_KEY}\n")
        self.assertEqual(self.rules(), set())

    def test_provider_token_is_reported_without_disclosure(self):
        candidate = "sk-" + "a" * 24
        self.write("module.py", "# comment\nvalue = " + repr(candidate) + "\n")
        result = GUARD.scan_tree(self.root)
        self.assertEqual(result.findings[0].line, 2)
        self.assertIn("provider-token", self.rules())
        self.assertNotIn(candidate, repr(result))

    def test_other_recognizable_credential_formats(self):
        cases = [
            ("google-token", "AIza" + "A" * 35),
            ("github-token", "ghp_" + "A" * 36),
            ("aws-access-key", "AKIA" + "A" * 16),
            ("slack-token", "xoxb-" + "A" * 24),
            ("private-key", "-----BEGIN " + "PRIVATE KEY-----"),
            ("credential-query", "https://example.com/?access_" + "token=" + "A" * 24),
        ]
        for rule, candidate in cases:
            with self.subTest(rule=rule):
                self.write("sample.txt", candidate + "\n")
                result = GUARD.scan_tree(self.root)
                self.assertIn(rule, {item.rule for item in result.findings})
                self.assertNotIn(candidate, repr(result))

    def test_literal_credential_and_placeholder(self):
        self.write("module.py", 'api_' + 'key="not-a-public-placeholder"\n')
        self.assertIn("literal-credential", self.rules())
        self.write("module.py", 'api_key="YOUR_API_KEY"\n')
        self.assertEqual(self.rules(), set())

    def test_url_credentials_are_not_printed(self):
        candidate = "sk-" + "b" * 24
        self.write("README.md", "https://user:" + candidate + "@example.com/api\n")
        result = GUARD.scan_tree(self.root)
        self.assertIn("credential-url", self.rules())
        self.assertNotIn(candidate, repr(result))

    def test_private_configuration_and_dataset_are_excluded(self):
        self.write(".env", "SENSITIVE=not-a-release-file\n")
        self.write("configs/llm/api.local.md", "private configuration\n")
        self.write("data/unreviewed.json", "[]\n")
        self.assertEqual(self.rules(), {"private-configuration", "real-dataset", "missing-public-data"})

    def test_opaque_campaign_pool_keys_are_checked(self):
        candidate = "opaque-" + "pool-sentinel-" + "z" * 24
        self.write("configs/llm/api.example.md", "[chatanywhere_pool]\nkey_01=" + repr(candidate) + "\n")
        self.assertIn("literal-credential", self.rules())
        self.assert_rejected_cli_redacts(candidate)
        self.write("configs/llm/api.example.md", '[chatanywhere_pool]\nkey_01=""\nkey_01_env="EXTERNAL_KEY"\n')
        self.assertEqual(self.rules(), set())

    def test_yaml_inline_mapping_credentials_are_checked(self):
        name = "api_" + "key"
        candidate = "opaque-" + "flow-sentinel-" + "z" * 24
        for value in (candidate, repr(candidate), "!credential " + candidate):
            with self.subTest(quoted=value.startswith("'")):
                self.write("settings.yaml", "route: {" + name + ": " + value + "}\n")
                self.assertTrue(self.rules())
                self.assert_rejected_cli_redacts(candidate)
        for value in ("YOUR_API_KEY", "${EXTERNAL_KEY}", '"${EXTERNAL_KEY}"'):
            self.write("settings.yaml", "route: {" + name + ": " + value + "}\n")
            self.assertEqual(self.rules(), set())

    def test_generated_directories_are_flagged_without_reading_contents(self):
        self.write("outputs/run.json", "{}\n")
        self.write("native/.venv/lib/large.py", "ignored generated file\n")
        result = GUARD.scan_tree(self.root)
        self.assertEqual(result.scanned_files, 0)
        self.assertEqual(self.rules(), {"private-or-generated-directory"})

    def test_runtime_directories_are_flagged_without_reading_contents(self):
        names = ("runs", "pools", "snapshots", ".cache", ".hf-cache")
        for name in names:
            self.write(f"native/{name}/artifact.txt", "generated content must not be read\n")
        with mock.patch.object(Path, "read_bytes", side_effect=AssertionError("generated contents were read")):
            result = GUARD.scan_tree(self.root)
        self.assertEqual(result.scanned_files, 0)
        self.assertEqual({item.rule for item in result.findings}, {"private-or-generated-directory"})
        self.assertEqual({item.path for item in result.findings}, {f"native/{name}" for name in names})

    def test_old_git_metadata_is_not_part_of_source_scan(self):
        self.write(".git/config", "metadata\n")
        self.write("README.md", "Source release.\n")
        self.assertEqual(self.rules(), set())

    def test_symlink_is_rejected_without_reading_target(self):
        target = self.write("target.txt", "source\n")
        (self.root / "linked.txt").symlink_to(target)
        self.assertIn("symlink", self.rules())

    def test_linked_git_metadata_is_rejected(self):
        target = self.root / "metadata"
        target.mkdir()
        (self.root / ".git").symlink_to(target, target_is_directory=True)
        self.assertIn("symlink", self.rules())

    def test_binary_and_oversized_files_fail_closed(self):
        (self.root / "binary.txt").write_bytes(b"a\0b")
        self.write("large.txt", "a" * 50)
        self.assertEqual(self.rules(max_bytes=10), {"binary-file", "oversized-file"})

    def test_fifo_is_rejected_without_blocking_on_read(self):
        os.mkfifo(self.root / "pipe.txt")
        self.assertEqual(self.rules(), {"non-regular-file"})

    def test_archives_and_invalid_encoding_are_not_silently_skipped(self):
        (self.root / "archive.zip").write_bytes(b"not-a-source-file")
        (self.root / "invalid.txt").write_bytes(b"\xff\xfe")
        self.assertEqual(self.rules(), {"private-or-generated-file", "non-utf8-file"})

    def test_missing_and_empty_roots_fail(self):
        self.assertEqual(self.rules(), {"empty-release"})
        result = GUARD.scan_tree(self.root / "missing")
        self.assertEqual(result.findings[0].rule, "invalid-root")

    def test_server_specific_path(self):
        self.write("launcher.sh", "python " + "/data/" + "hjr/private/run.py\n")
        self.assertIn("server-specific-path", self.rules())

    def test_credential_in_filename_is_redacted(self):
        candidate = "sk-" + "c" * 24
        self.write(candidate + ".txt", candidate)
        result = GUARD.scan_tree(self.root)
        self.assertNotIn(candidate, repr(result))
        self.assertIn("[redacted]", result.findings[0].path)

    def test_json_cli_does_not_expose_matching_values(self):
        candidate = "sk-" + "d" * 24
        self.write("module.py", "value = " + repr(candidate) + "\n")
        run = self.cli("--json")
        self.assertEqual(run.returncode, 1)
        parsed = json.loads(run.stdout)
        self.assertEqual(parsed["scanned_files"], 1)
        self.assertNotIn(candidate, run.stdout + run.stderr)

    def test_tracked_mode_checks_index_even_if_working_tree_is_cleaned(self):
        subprocess.run(["git", "init", "--quiet", str(self.root)], check=True, capture_output=True)
        candidate = "sk-" + "e" * 24
        self.write("module.py", "value = " + repr(candidate) + "\n")
        subprocess.run(["git", "-C", str(self.root), "add", "--", "module.py"], check=True, capture_output=True)
        self.write("module.py", "value = None\n")
        self.assertEqual(self.rules(), set())
        self.assertIn("provider-token", self.rules(tracked=True))

    def test_tracked_mode_ignores_unstaged_changes_but_directory_scan_does_not(self):
        subprocess.run(["git", "init", "--quiet", str(self.root)], check=True, capture_output=True)
        self.write("module.py", "value = None\n")
        subprocess.run(["git", "-C", str(self.root), "add", "--", "module.py"], check=True, capture_output=True)
        candidate = "sk-" + "f" * 24
        self.write("module.py", "value = " + repr(candidate) + "\n")
        self.assertEqual(self.rules(tracked=True), set())
        self.assertIn("provider-token", self.rules())

    def test_tracked_mode_requires_a_nonempty_git_release(self):
        subprocess.run(["git", "init", "--quiet", str(self.root)], check=True, capture_output=True)
        self.write("README.md", "Source release.\n")
        self.assertIn("empty-tracked-release", self.rules(tracked=True))

    def test_replacement_refs_cannot_hide_index_blob_or_size(self):
        # Only temporary blobs/index entries are created; no commits or history.
        self.git("init", "--quiet")
        candidate = "sk-" + "r" * 24
        source = "value = " + repr(candidate) + "\n"
        self.write("module.py", source)
        self.git("add", "--", "module.py")
        original = self.git("rev-parse", ":module.py").stdout.strip()
        replacement = self.git("hash-object", "-w", "--stdin", input="ok\n").stdout.strip()
        self.git("replace", original, replacement)
        self.assertEqual(self.git("cat-file", "blob", original).stdout, "ok\n")
        self.assertIn("provider-token", self.rules(tracked=True))
        self.assertEqual(self.rules(tracked=True, max_bytes=len(source) - 1), {"oversized-file"})
        self.assertNotEqual(self.git("rev-parse", "--verify", "HEAD", check=False).returncode, 0)

    def test_assigned_credentials_in_paths_are_opaque_in_text_and_json(self):
        candidate = "opaque-" + "path-sentinel-" + "r" * 24
        name = "api_" + "key=" + candidate + ".log"
        self.write(name, "excluded artifact\n")
        location = GUARD.safe_path(PurePosixPath(name))
        self.assertNotIn(candidate, location)
        self.assertRegex(location, r"^\[redacted\]-[0-9a-f]{16}$")
        self.assertEqual(location, GUARD.safe_path(PurePosixPath(name)))
        self.assertNotEqual(location, GUARD.safe_path(PurePosixPath("other/" + name)))
        for flags in ((), ("--json",)):
            with self.subTest(flags=flags):
                run = self.cli(*flags)
                self.assertEqual(run.returncode, 1)
                self.assertNotIn(candidate, run.stdout + run.stderr)
                if flags:
                    self.assertEqual(json.loads(run.stdout)["findings"][0]["path"], location)
                else:
                    self.assertIn(location, run.stdout)

    def test_other_credential_assignment_names_are_redacted(self):
        candidate = "opaque-" + "name-sentinel-" + "n" * 24
        for assignment in ("PASSWORD", "ACCESS_TOKEN", "CLIENT_SECRET", "token", "PERSONSIM_TOKEN", "Author" + "ization"):
            with self.subTest(assignment=assignment):
                location = GUARD.safe_path(PurePosixPath(assignment + "=" + candidate + ".log"))
                self.assertNotIn(candidate, location)
                self.assertRegex(location, r"^\[redacted\]-[0-9a-f]{16}$")

    def test_filename_controls_are_escaped_in_both_output_formats(self):
        controls = "".join(chr(code) for code in range(1, 32)) + chr(127)
        name = "controls-" + controls + ".log"
        self.write(name, "excluded artifact\n")
        location = GUARD.safe_path(PurePosixPath(name))
        for code in list(range(1, 32)) + [127]:
            self.assertNotIn(chr(code), location)
            self.assertIn(f"\\x{code:02x}", location)
        self.assertIn("\\x00", GUARD.safe_path(PurePosixPath("nul-\0.txt")))
        for flags in ((), ("--json",)):
            with self.subTest(flags=flags):
                run = self.cli(*flags)
                self.assertEqual(run.returncode, 1)
                self.assertFalse(any(ord(char) < 32 and char != "\n" or ord(char) == 127 for char in run.stdout + run.stderr))
                if flags:
                    self.assertEqual(json.loads(run.stdout)["findings"][0]["path"], location)
                else:
                    self.assertIn(location, run.stdout)

    def test_shell_and_dotenv_inline_comments_do_not_hide_keys(self):
        name = "PERSONSIM_API_" + "KEY"
        candidate = "opaque-" + "comment-sentinel-" + "c" * 24
        for filename in (".env.example", "launcher.sh"):
            for value in (candidate, '"YOUR_API_KEY#' + candidate + '"'):
                with self.subTest(filename=filename, value_kind=value.startswith('"')):
                    self.write(filename, f"export {name}={value} # explanatory comment\n")
                    self.assertIn("literal-credential", self.rules())
                    self.assert_rejected_cli_redacts(candidate)
                    (self.root / filename).unlink()
            self.write(filename, f'{name}="${{EXTERNAL_KEY}}" # safe comment\n')
            self.assertEqual(self.rules(), set())
            (self.root / filename).unlink()

    def test_literal_bearer_and_azure_header_values_are_detected(self):
        candidate = "opaque-" + "header-sentinel-" + "h" * 24
        headers = (("Author" + "ization", "Bearer " + candidate), ("api-" + "key", candidate))
        for header, value in headers:
            for filename, source in (
                ("request.py", "headers = {" + repr(header) + ": " + repr(value) + "}\n"),
                ("README.md", f"{header}: {value}\n"),
                ("launcher.sh", f"curl -H '{header}: {value}' https://example.invalid\n"),
            ):
                with self.subTest(header=header, filename=filename):
                    self.write(filename, source)
                    self.assertTrue(self.rules())
                    self.assert_rejected_cli_redacts(candidate)
                    (self.root / filename).unlink()

    def test_header_environment_and_explicit_placeholders_are_allowed(self):
        for header in ("Author" + "ization", "api-" + "key"):
            for placeholder in ("${EXTERNAL_KEY}", "$EXTERNAL_KEY", "YOUR_API_KEY", "<YOUR_API_KEY>"):
                value = ("Bearer " if header.startswith("Auth") else "") + placeholder
                with self.subTest(header=header, placeholder=placeholder):
                    self.write("request.py", "headers = {" + repr(header) + ": " + repr(value) + "}\n")
                    self.write("README.md", f"{header}: {value}\n")
                    self.assertEqual(self.rules(), set())

    def test_header_runtime_environment_references_are_allowed(self):
        authorization_header = "Author" + "ization"
        azure = "api-" + "key"
        environment_name = "PERSONSIM_API_" + "KEY"
        self.write(
            "request.py",
            f"headers = {{{azure!r}: os.environ[{environment_name!r}], "
            f"{authorization_header!r}: 'Bearer ' + os.getenv({environment_name!r})}}\n",
        )
        self.assertEqual(self.rules(), set())

    def test_yaml_and_ini_unquoted_credential_scalars_are_checked(self):
        name = "api_" + "key"
        candidate = "opaque-" + "scalar-sentinel-" + "s" * 24
        for filename, separator, comment in (("settings.yaml", ":", "#"), ("settings.yml", ":", "#"), ("settings.ini", "=", ";")):
            with self.subTest(filename=filename):
                self.write(filename, f"  {name}{separator} {candidate} {comment} note\n")
                self.assertIn("literal-credential", self.rules())
                self.assert_rejected_cli_redacts(candidate)
                for value in ("${EXTERNAL_KEY}", '"YOUR_API_KEY"', "offline"):
                    self.write(filename, f"{name}{separator} {value} {comment} note\n")
                    self.assertEqual(self.rules(), set())
                (self.root / filename).unlink()

    def test_unsupported_multiline_credentials_fail_closed(self):
        name = "api_" + "key"
        for filename, source in (
            ("settings.yaml", f"{name}: |\n  opaque-value\n"),
            ("settings.yaml", f"{name}: >-\n  opaque-value\n"),
            ("settings.ini", f"{name}=\n  opaque-value\n"),
        ):
            with self.subTest(filename=filename, source_kind=source.splitlines()[0][-1:]):
                self.write(filename, source)
                self.assertIn("unsupported-credential-scalar", self.rules())
                (self.root / filename).unlink()

    def test_only_complete_explicit_placeholders_are_allowed(self):
        allowed = ("${EXTERNAL_KEY}", "$EXTERNAL_KEY", "YOUR_API_KEY", "<YOUR_API_KEY>", "<API_KEY>", "offline", "test-1", "*****", "...")
        rejected = ("${EXTERNAL_KEY:-opaque-value}", "${EXTERNAL_KEY:=opaque-value}", "$EXTERNAL_KEY-suffix", "${EXTERNAL_KEY}suffix", "<opaque-value>", "<YOUR_API_KEY>suffix", "<>", "REAL_OPAQUE_TOKEN", "r4w5")
        for value in allowed:
            with self.subTest(allowed=value):
                self.assertTrue(GUARD.is_placeholder(value, test_file=True))
        for value in rejected:
            with self.subTest(rejected=value):
                self.assertFalse(GUARD.is_placeholder(value, test_file=True))
        self.write("tests/test_fixture.py", "password = " + repr("r4w5") + "\n")
        self.assertIn("literal-credential", self.rules())

    def test_shell_expansion_defaults_and_fragments_are_not_placeholders(self):
        name = "PERSONSIM_API_" + "KEY"
        candidate = "opaque-" + "default-sentinel-" + "d" * 24
        for value in ("${EXTERNAL_KEY:-" + candidate + "}", "${EXTERNAL_KEY}" + candidate, '"${EXTERNAL_KEY}"' + candidate):
            with self.subTest(quoted=value.startswith('"')):
                self.write("launcher.sh", f"{name}={value}\n")
                self.assertIn("literal-credential", self.rules())

    def test_python_environment_literal_defaults_are_checked_statically(self):
        name = "PERSONSIM_API_" + "KEY"
        candidate = "opaque-" + "python-default-sentinel-" + "p" * 24
        for call in ("os.getenv", "getenv", "os.environ.get", "environ.get"):
            for default in (repr(candidate), "default=" + repr(candidate)):
                with self.subTest(call=call, keyword=default.startswith("default=")):
                    self.write("module.py", f"value = {call}({name!r}, {default})\nraise RuntimeError('must never execute')\n")
                    self.assertIn("literal-credential", self.rules())
                    self.assertNotIn(candidate, repr(GUARD.scan_tree(self.root)))
                    self.assert_rejected_cli_redacts(candidate)
            for default in ("", ", None", ", 'offline'", ", os.environ['FALLBACK_KEY']"):
                self.write("module.py", f"value = {call}({name!r}{default})\n")
                self.assertEqual(self.rules(), set())

    def test_python_concatenated_literal_defaults_and_assignments_are_checked(self):
        name = "api_" + "key"
        environment_name = "PERSONSIM_API_" + "KEY"
        candidate = "opaque-" + "fragment-sentinel-" + "f" * 24
        for expression in (
            '"${EXTERNAL_KEY}" + ' + repr(candidate),
            f"os.getenv({environment_name!r}, '${{EXTERNAL_KEY}}' + {candidate!r})",
        ):
            with self.subTest(environment_call=expression.startswith("os.")):
                self.write("module.py", f"{name} = {expression}\n")
                self.assertIn("literal-credential", self.rules())

    def test_python_literal_templates_still_detect_opaque_assignments(self):
        candidate = "opaque-" + "template-sentinel-" + "t" * 24
        name = "api_" + "key"
        for template in (name + "=" + repr(candidate), name + "=" + candidate + " # note"):
            with self.subTest(quoted=template.endswith("'")):
                self.write("module.py", "TEMPLATE = " + repr(template) + "\n")
                self.assertIn("literal-credential", self.rules())
                self.assert_rejected_cli_redacts(candidate)

    def test_malformed_python_environment_expression_fails_closed(self):
        candidate = "opaque-" + "syntax-sentinel-" + "y" * 24
        self.write("module.py", "value = os.getenv('KEY', " + repr(candidate) + "\n")
        self.assertIn("unsupported-credential-expression", self.rules())
        self.assert_rejected_cli_redacts(candidate)

    def test_deep_python_credential_expression_fails_closed(self):
        name = "api_" + "key"
        self.write("module.py", name + " = " + " + ".join(["'offline'"] * 1500) + "\n")
        self.assertIn("unsupported-credential-expression", self.rules())
        self.assert_rejected_cli_redacts("offline")

    def test_url_environment_and_placeholder_values_are_allowed(self):
        scheme = "https" + "://"
        query = "api_" + "key"
        for value in ("${EXTERNAL_KEY}", "$EXTERNAL_KEY", "YOUR_API_KEY", "<YOUR_API_KEY>", "%24%7BEXTERNAL_KEY%7D"):
            with self.subTest(value=value):
                self.write("README.md", f"{scheme}user:{value}@example.invalid/api\n{scheme}example.invalid/?{query}={value}\n")
                self.assertEqual(self.rules(), set())

    def test_opaque_and_fragmented_url_values_fail_without_disclosure(self):
        scheme = "https" + "://"
        query = "api_" + "key"
        candidate = "opaque-" + "url-sentinel-" + "u" * 24
        for value in (candidate, "${EXTERNAL_KEY:-" + candidate + "}", "${EXTERNAL_KEY}" + candidate):
            for url, rule in (
                (f"{scheme}user:{value}@example.invalid/api", "credential-url"),
                (f"{scheme}example.invalid/?{query}={value}", "credential-query"),
            ):
                with self.subTest(rule=rule):
                    self.write("README.md", url + "\n")
                    self.assertIn(rule, self.rules())
                    self.assert_rejected_cli_redacts(candidate)

    def test_url_opaque_username_and_short_query_values_are_rejected(self):
        scheme = "https" + "://"
        query = "api_" + "key"
        candidate = "opaque-" + "username-sentinel-" + "m" * 24
        self.write("README.md", f"{scheme}{candidate}:YOUR_API_KEY@example.invalid/api\n")
        self.assertIn("credential-url", self.rules())
        self.assert_rejected_cli_redacts(candidate)
        (self.root / "README.md").unlink()
        self.write("tests/test_example.txt", f"{scheme}example.invalid/?{query}=r4w5\n")
        self.assertIn("credential-query", self.rules())
        self.assert_rejected_cli_redacts("r4w5")

    def test_unreadable_file_fails_closed_without_error_details(self):
        self.write("module.py", "value = None\n")
        with mock.patch.object(Path, "read_bytes", side_effect=PermissionError("private-error-sentinel")):
            result = GUARD.scan_tree(self.root)
        self.assertEqual({item.rule for item in result.findings}, {"read-error"})
        self.assertNotIn("private-error-sentinel", repr(result))

    def test_unmerged_index_fails_closed(self):
        self.git("init", "--quiet")
        blob = self.git("hash-object", "-w", "--stdin", input="value = None\n").stdout.strip()
        entries = "".join(f"100644 {blob} {stage}\tmodule.py\n" for stage in (1, 2, 3))
        self.git("update-index", "--index-info", input=entries)
        self.assertEqual(self.rules(tracked=True), {"unmerged-index"})

    def test_tracked_symlink_is_rejected_without_reading_blob(self):
        self.git("init", "--quiet")
        blob = self.git("hash-object", "-w", "--stdin", input="external-target\n").stdout.strip()
        self.git("update-index", "--add", "--cacheinfo", f"120000,{blob},linked.txt")
        self.assertEqual(self.rules(tracked=True), {"symlink"})

    def test_sensitive_filename_is_rejected_with_safe_source_contents(self):
        candidate = "opaque-" + "filename-sentinel-" + "z" * 24
        for name in ("api_" + "key=" + candidate + ".py", "sk-" + "z" * 24 + ".py"):
            with self.subTest(assignment=name.startswith("api")):
                file = self.write(name, "value=None\n")
                result = GUARD.scan_tree(self.root)
                self.assertEqual({row.rule for row in result.findings}, {"sensitive-path"})
                self.assertNotIn(candidate, repr(result))
                self.assert_rejected_cli_redacts(candidate)
                file.unlink()

    def test_sensitive_directory_name_is_rejected_without_entering_it(self):
        candidate = "opaque-" + "directory-sentinel-" + "z" * 24
        name = "password=" + candidate
        self.write(name + "/source.py", "value=None\n")
        result = GUARD.scan_tree(self.root)
        self.assertEqual(result.scanned_files, 0)
        self.assertEqual({row.rule for row in result.findings}, {"sensitive-path"})
        self.assertNotIn(candidate, repr(result))

    def test_tracked_sensitive_filename_is_rejected_even_with_clean_blob(self):
        candidate = "opaque-" + "index-name-sentinel-" + "z" * 24
        name = "api_" + "key=" + candidate + ".py"
        self.git("init", "--quiet")
        self.write(name, "value=None\n")
        self.git("add", "--", name)
        result = GUARD.scan_tree(self.root, tracked=True)
        self.assertEqual({row.rule for row in result.findings}, {"sensitive-path"})
        self.assertNotIn(candidate, repr(result))
        for flags in (("--tracked",), ("--tracked", "--json")):
            run = self.cli(*flags)
            self.assertEqual(run.returncode, 1)
            self.assertNotIn(candidate, run.stdout + run.stderr)

    def test_only_root_git_directory_is_exempt(self):
        self.write(".git/config", "local metadata\n")
        self.write("native/.git/retained_history.py", "value=None\n")
        result = GUARD.scan_tree(self.root)
        self.assertEqual(result.scanned_files, 0)
        self.assertEqual({row.rule for row in result.findings}, {"git-history"})

    def test_file_rule_rejects_nested_git_after_glob_expansion(self):
        self.assertEqual(GUARD.file_rule(PurePosixPath("src/.git/source.py")), "git-history")

    def test_decoded_json_credential_names_are_checked(self):
        candidate = "opaque-" + "json-sentinel-" + "z" * 24
        name = "api\\u005fkey"
        self.write("example.json", '{"nested": [{"' + name + '": ' + json.dumps(candidate) + '}]}\n')
        self.assertIn("literal-credential", self.rules())
        self.assert_rejected_cli_redacts(candidate)

    def test_json_duplicate_escaped_keys_and_invalid_json_require_review(self):
        escaped = "api\\u005fkey"
        name = "api_" + "key"
        for source in ('{"' + escaped + '":"offline","' + name + '":"offline"}', '{"broken":', '{"value": ' + 'NaN}'):
            with self.subTest(source_kind=source[:9]):
                self.write("example.json", source)
                self.assertIn("unsupported-json", self.rules())

    def test_json_environment_and_placeholder_values_are_allowed(self):
        name = "api_" + "key"
        for value in ("${EXTERNAL_KEY}", "YOUR_API_KEY", None, "test-0"):
            self.write("example.json", json.dumps({"nested": [{name: value}]}))
            self.assertEqual(self.rules(), set())

    def test_json_complex_credential_requires_review(self):
        self.write("example.json", json.dumps({"api_" + "key": {"resolver": "external"}}))
        self.assertIn("unsupported-credential-scalar", self.rules())

    def test_yaml_escaped_quoted_keys_are_checked_in_blocks_and_flow_maps(self):
        candidate = "opaque-" + "escaped-yaml-sentinel-" + "z" * 24
        for source in ('"api\\u005fkey": ' + candidate, 'route: {"api\\u005fkey": ' + candidate + '}'):
            self.write("example.yaml", source + "\n")
            self.assertIn("literal-credential", self.rules())
            self.assert_rejected_cli_redacts(candidate)

    def test_json_like_unrecognized_extension_is_still_checked_when_valid(self):
        candidate = "opaque-" + "json-text-sentinel-" + "z" * 24
        self.write("example.txt", '{"api\\u005fkey": ' + json.dumps(candidate) + '}\n')
        self.assertIn("literal-credential", self.rules())

    def test_allowed_synthetic_jsonl_checks_each_decoded_record(self):
        candidate = "opaque-" + "jsonl-sentinel-" + "z" * 24
        self.write("examples/synthetic/demo.jsonl", '{"synthetic":true}\n{"api\\u005fkey":' + json.dumps(candidate) + '}\n')
        result = GUARD.scan_tree(self.root)
        self.assertTrue(any(row.line == 2 and row.rule == "literal-credential" for row in result.findings))
        self.assertNotIn(candidate, repr(result))

    def test_basic_digest_and_unknown_literal_auth_schemes_are_rejected(self):
        candidate = "opaque-" + "auth-sentinel-" + "z" * 24
        header = "Author" + "ization"
        for scheme in ("Basic", "Bearer", "Digest", "Token", "Custom"):
            self.write("request.py", "headers=" + repr({header: scheme + " " + candidate}) + "\n")
            self.assertIn("credential-header", self.rules())
            self.assert_rejected_cli_redacts(candidate)

    def test_basic_auth_environment_references_and_placeholders_are_allowed(self):
        header = "Author" + "ization"
        for value in ("${EXTERNAL_AUTH}", "Basic ${EXTERNAL_AUTH}", "Basic YOUR_API_KEY"):
            self.write("request.py", "headers=" + repr({header: value}) + "\n")
            self.assertEqual(self.rules(), set())

    def test_auth_header_quoted_payloads_are_checked(self):
        candidate = "opaque-" + "quoted-auth-sentinel-" + "z" * 24
        header = "Author" + "ization"
        for quote in ("'", '"'):
            self.write("README.md", header + ": Basic " + quote + candidate + quote + "\n")
            self.assertIn("credential-header", self.rules())
            self.assert_rejected_cli_redacts(candidate)
            self.write("README.md", header + ": Basic " + quote + "${EXTERNAL_AUTH}" + quote + "\n")
            self.assertEqual(self.rules(), set())

    def test_fenced_markdown_unquoted_config_is_checked_with_line_offsets(self):
        candidate = "opaque-" + "markdown-sentinel-" + "z" * 24
        name = "api_" + "key"
        for fence, language, separator in (("```", "yaml", ":"), ("~~~", "ini", "="), ("```", "", "=")):
            self.write("README.md", "Heading\n\n" + fence + language + "\n" + name + separator + " " + candidate + "\n" + fence + "\n")
            result = GUARD.scan_tree(self.root)
            self.assertTrue(any(row.line == 4 and row.rule == "literal-credential" for row in result.findings))
            self.assert_rejected_cli_redacts(candidate)

    def test_fenced_markdown_json_escaped_keys_are_checked(self):
        candidate = "opaque-" + "markdown-json-sentinel-" + "z" * 24
        self.write("README.md", '```json\n{"api\\u005fkey":' + json.dumps(candidate) + '}\n```\n')
        self.assertIn("literal-credential", self.rules())

    def test_fenced_markdown_config_placeholders_stay_usable(self):
        name = "api_" + "key"
        for language, source in (("yaml", name + ": ${EXTERNAL_KEY} # note"), ("ini", name + "=YOUR_API_KEY ; note"), ("", name + "=offline ; note")):
            self.write("README.md", "```" + language + "\n" + source + "\n```\n")
            self.assertEqual(self.rules(), set())

    def test_base64_and_hex_literals_are_inspected_without_execution(self):
        candidate = "opaque-" + "encoded-sentinel-" + "z" * 24
        name = "api_" + "key"
        encoded = base64.b64encode(candidate.encode()).decode()
        for expression in ("base64.b64decode(" + repr(encoded) + ").decode()", "b64decode(" + repr(encoded) + ")", "bytes.fromhex(" + repr(candidate.encode().hex()) + ").decode('ascii')"):
            self.write("module.py", name + "=" + expression + "\nraise RuntimeError('must never execute')\n")
            self.assertIn("literal-credential", self.rules())
            self.assert_rejected_cli_redacts(candidate)

    def test_encoded_placeholder_is_allowed(self):
        name = "api_" + "key"
        encoded = base64.b64encode(b"YOUR_API_KEY").decode()
        self.write("module.py", name + "=base64.b64decode(" + repr(encoded) + ").decode()\n")
        self.assertEqual(self.rules(), set())

    def test_unsupported_encoding_and_dynamic_sensitive_calls_require_review(self):
        name = "api_" + "key"
        for expression in ("opaque_decode('encoded')", "decrypt_payload(blob)", "base64.b64decode('malformed').decode()", "b.b64decode('encoded').decode()", "decrypt_payload(blob).text", "decrypt_payload(blob)[0]", "f'{decrypt_payload(blob)}'"):
            self.write("module.py", name + "=" + expression + "\n")
            self.assertIn("unsupported-credential-expression", self.rules())

    def test_keyword_credential_encoding_and_schema_defaults_are_checked(self):
        candidate = "opaque-" + "keyword-sentinel-" + "z" * 24
        name = "api_" + "key"
        encoded = base64.b64encode(candidate.encode()).decode()
        for source in ("client(" + name + "=base64.b64decode(" + repr(encoded) + ").decode())", name + "=field(default=" + repr(candidate) + ")"):
            self.write("module.py", source + "\n")
            self.assertIn("literal-credential", self.rules())

    def test_literal_string_bytes_and_config_lookup_defaults_are_checked(self):
        candidate = "opaque-" + "conversion-sentinel-" + "z" * 24
        name = "api_" + "key"
        for expression in ("str(" + repr(candidate) + ")", repr(candidate[:8].encode()) + " + " + repr(candidate[8:].encode()), "config.get('key', " + repr(candidate) + ")"):
            self.write("module.py", name + "=" + expression + "\n")
            self.assertIn("literal-credential", self.rules())
            self.assert_rejected_cli_redacts(candidate)


if __name__ == "__main__":
    unittest.main()
