from __future__ import annotations

import hashlib
import base64
import importlib.util
import json
from pathlib import Path, PurePosixPath
import tarfile
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "export_release.py"
SPEC = importlib.util.spec_from_file_location("personsim_export_release", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
EXPORT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EXPORT)


class SourceExportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="persosim-export-test.")
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.root = self.base / "source"
        self.root.mkdir()
        self.write("MANIFEST.in", "include MANIFEST.in README.md src/*.py\nprune .git\nglobal-exclude *.pyc\n")
        self.write("README.md", "Reviewed artificial source fixture.\n")
        self.write("src/core.py", "value = None\n")

    def write(self, name, text):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path

    def install_public_data_fixture(self):
        from unittest import mock
        guard = EXPORT._guard()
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
            if name == "data/100user_eval.json":
                raw = b'"' + b"x" * 2046 + b'"'
            else:
                raw = (json.dumps({"artificial_fixture": PurePosixPath(name).stem}, sort_keys=True) + "\n").encode()
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
            digest = hashlib.sha256(raw).hexdigest()
            reviewed[name] = (len(raw), digest)
            files[PurePosixPath(name).name] = {"bytes": len(raw), "sha256": digest}
        manifest = (json.dumps({"files": files, "license": "MIT"}, indent=2, sort_keys=True) + "\n").encode()
        (self.root / "data/input-manifest.json").write_bytes(manifest)
        reviewed["data/input-manifest.json"] = (len(manifest), hashlib.sha256(manifest).hexdigest())
        self.write("data/README.md", "Artificial reviewed-data fixture.\n")
        with (self.root / "MANIFEST.in").open("a", encoding="utf-8") as handle:
            handle.write("include data/README.md data/input-manifest.json\n")
            handle.write("include data/20user_lifeline.json data/20user_eval.json\n")
            handle.write("include data/100user_lifeline.json data/100user_eval.json\n")
            handle.write("include data/persona_instances_5x20.jsonl\n")
        for patcher in (
            mock.patch.object(EXPORT, "_guard", return_value=guard),
            mock.patch.object(guard, "REVIEWED_PUBLIC_DATA", reviewed),
            mock.patch.object(guard, "MAX_FILE_BYTES", 1024),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        return guard, reviewed

    def export(self, name="source.tar.gz"):
        path = self.base / name
        result = EXPORT.export_release(self.root, path)
        return path, result

    def test_allowlist_and_payload_hashes(self):
        self.install_public_data_fixture()
        self.write("unselected.md", "This reviewed note is not selected.\n")
        self.write(".git/config", "Local Git metadata is not source.\n")
        path, result = self.export()
        self.assertEqual(result["source_files"], 10)
        with tarfile.open(path) as archive:
            self.assertEqual(len(archive.getmembers()), 11)
            self.assertEqual(len(archive.getnames()), len(set(archive.getnames())))
            manifest = json.load(archive.extractfile("persosim-clean/SOURCE_MANIFEST.json"))
            for record in manifest["files"]:
                member = archive.getmember("persosim-clean/" + record["path"])
                data = archive.extractfile(member).read()
                self.assertEqual(hashlib.sha256(data).hexdigest(), record["sha256"])
                self.assertEqual(len(data), record["bytes"])
                self.assertTrue(member.isfile())
                self.assertEqual(member.mtime, 0)
            self.assertFalse(any(".git" in member.name or "unselected" in member.name for member in archive))

    def test_public_data_archive_contains_verified_large_payload_and_hashes(self):
        guard, reviewed = self.install_public_data_fixture()
        path, result = self.export()
        self.assertEqual(result["source_files"], 10)
        with tarfile.open(path) as archive:
            source_manifest = json.load(archive.extractfile("persosim-clean/SOURCE_MANIFEST.json"))
            records = {record["path"]: record for record in source_manifest["files"]}
            for name, (size, digest) in reviewed.items():
                member = archive.getmember("persosim-clean/" + name)
                raw = archive.extractfile(member).read()
                self.assertEqual(len(raw), size)
                self.assertEqual(hashlib.sha256(raw).hexdigest(), digest)
                self.assertEqual(records[name], {"path": name, "bytes": size, "sha256": digest})
            self.assertGreater(len(archive.extractfile("persosim-clean/data/100user_eval.json").read()), guard.MAX_FILE_BYTES)

    def test_every_reviewed_public_path_must_be_selected(self):
        from unittest import mock
        guard, reviewed = self.install_public_data_fixture()
        manifest_path = self.root / "MANIFEST.in"
        original = manifest_path.read_text(encoding="utf-8")
        required = sorted(set(reviewed) | {guard.PUBLIC_DATA_README})
        self.assertEqual(len(required), 7)
        for index, omitted in enumerate(required):
            with self.subTest(omitted=omitted):
                lines = []
                for line in original.splitlines():
                    parts = line.split()
                    if parts and parts[0] == "include":
                        patterns = [pattern for pattern in parts[1:] if pattern != omitted]
                        if patterns:
                            lines.append(" ".join([parts[0], *patterns]) + "\n")
                    else:
                        lines.append(line + "\n")
                manifest_path.write_text("".join(lines), encoding="utf-8")
                output = self.base / f"omitted-{index}.tar.gz"
                try:
                    with mock.patch.object(guard, "scan_tree", wraps=guard.scan_tree) as scan:
                        with self.assertRaises(EXPORT.ExportError):
                            EXPORT.export_release(self.root, output)
                    scan.assert_called_once_with(self.root, require_public_data=True)
                    self.assertFalse(output.exists())
                finally:
                    manifest_path.write_text(original, encoding="utf-8")

    def test_manifest_prune_and_global_exclude_cannot_drop_public_data(self):
        self.install_public_data_fixture()
        manifest_path = self.root / "MANIFEST.in"
        original = manifest_path.read_text(encoding="utf-8")
        directives = (
            "prune data\n",
            "prune data/20user_eval.json\n",
            "global-exclude *.json\n",
            "global-exclude *.jsonl\n",
            "global-exclude README.md\n",
        )
        for index, directive in enumerate(directives):
            with self.subTest(directive=directive):
                manifest_path.write_text(original + directive, encoding="utf-8")
                output = self.base / f"filtered-{index}.tar.gz"
                try:
                    with self.assertRaises(EXPORT.ExportError):
                        EXPORT.export_release(self.root, output)
                    self.assertFalse(output.exists())
                finally:
                    manifest_path.write_text(original, encoding="utf-8")

    def test_export_requires_public_data_when_data_directory_is_absent(self):
        output = self.base / "without-public-data.tar.gz"
        with self.assertRaises(EXPORT.ExportError):
            EXPORT.export_release(self.root, output)
        self.assertFalse(output.exists())

    def test_root_source_manifest_collision_is_rejected_before_archive_creation(self):
        self.install_public_data_fixture()
        self.write("SOURCE_MANIFEST.json", "{}\n")
        with (self.root / "MANIFEST.in").open("a", encoding="utf-8") as handle:
            handle.write("include SOURCE_MANIFEST.json\n")
        output = self.base / "manifest-collision.tar.gz"
        with self.assertRaises(EXPORT.ExportError):
            EXPORT.export_release(self.root, output)
        self.assertFalse(output.exists())

    def test_public_data_tampering_missing_and_extra_files_block_export(self):
        self.install_public_data_fixture()
        payload = self.root / "data/20user_eval.json"
        manifest = self.root / "data/input-manifest.json"
        original_payload = payload.read_bytes()
        original_manifest = manifest.read_bytes()
        cases = ("payload", "manifest", "missing", "extra", "oversized")
        for index, case in enumerate(cases):
            with self.subTest(case=case):
                if case == "payload":
                    payload.write_bytes(b"X" + original_payload[1:])
                elif case == "manifest":
                    manifest.write_bytes(original_manifest.replace(b'"MIT"', b'"MIU"', 1))
                elif case == "missing":
                    payload.unlink()
                elif case == "extra":
                    self.write("data/unreviewed.json", "{}\n")
                elif case == "oversized":
                    payload.write_bytes(original_payload + b" ")
                output = self.base / f"rejected-{index}.tar.gz"
                with self.assertRaises(EXPORT.ExportError):
                    EXPORT.export_release(self.root, output)
                self.assertFalse(output.exists())
                if case != "missing" or not payload.exists():
                    payload.write_bytes(original_payload)
                manifest.write_bytes(original_manifest)
                extra = self.root / "data/unreviewed.json"
                if extra.exists():
                    extra.unlink()

    def test_exporter_rechecks_public_hash_if_full_scan_is_bypassed(self):
        from unittest import mock
        guard, _ = self.install_public_data_fixture()
        path = self.root / "data/20user_lifeline.json"
        raw = path.read_bytes()
        path.write_bytes(b"X" + raw[1:])
        with mock.patch.object(guard, "scan_tree", return_value=guard.ScanResult(0, [])):
            with self.assertRaises(EXPORT.ExportError):
                self.export()
        self.assertFalse((self.base / "source.tar.gz").exists())

    def test_exports_are_reproducible(self):
        self.install_public_data_fixture()
        first, one = self.export("first.tar.gz")
        second, two = self.export("second.tar.gz")
        self.assertEqual(first.read_bytes(), second.read_bytes())
        self.assertEqual(one["sha256"], two["sha256"])

    def test_never_overwrites_output(self):
        self.install_public_data_fixture()
        path, _ = self.export()
        original = path.read_bytes()
        with self.assertRaises(EXPORT.ExportError):
            EXPORT.export_release(self.root, path)
        self.assertEqual(path.read_bytes(), original)

    def test_output_and_symlink_aliases_cannot_enter_source(self):
        link = self.base / "alias"
        link.symlink_to(self.root, target_is_directory=True)
        for path in (self.root / "bad.tar.gz", link / "bad.tar.gz"):
            with self.assertRaises(EXPORT.ExportError):
                EXPORT.export_release(self.root, path)
        self.assertFalse((self.root / "bad.tar.gz").exists())

    def test_private_unselected_content_still_blocks_export(self):
        self.write("data/20user_eval.json", "[]\n")
        with self.assertRaises(EXPORT.ExportError):
            self.export()
        self.assertFalse((self.base / "source.tar.gz").exists())

    def test_selected_and_unselected_links_are_rejected(self):
        for name in ("src/link.py", "unselected-link.md"):
            link = self.root / name
            link.symlink_to(self.root / "README.md")
            with self.assertRaises(EXPORT.ExportError):
                self.export()
            link.unlink()

    def test_unknown_recursive_and_escaping_rules_fail_closed(self):
        for directive in ("recursive-include src *.py", "include ../outside.md", "include **/*.py", "include /outside.md"):
            self.write("MANIFEST.in", directive + "\n")
            with self.assertRaises(EXPORT.ExportError):
                self.export()

    def test_missing_explicit_file_is_not_silently_dropped(self):
        self.write("MANIFEST.in", "include missing.md\n")
        with self.assertRaises(EXPORT.ExportError):
            self.export()

    def test_final_payload_content_is_checked(self):
        self.write("src/core.py", "api_" + "key=" + repr("opaque-" + "export-sentinel") + "\n")
        with self.assertRaises(EXPORT.ExportError) as caught:
            self.export()
        self.assertNotIn("export-sentinel", str(caught.exception))

    def test_secret_filename_cannot_enter_payload_or_manifest(self):
        candidate = "opaque-" + "filename-sentinel-" + "z" * 24
        for name in ("api_" + "key=" + candidate + ".py", "sk-" + "z" * 24 + ".py"):
            with self.subTest(assignment=name.startswith("api")):
                path = self.write("src/" + name, "value=None\n")
                with self.assertRaises(EXPORT.ExportError) as failure:
                    self.export()
                self.assertNotIn(candidate, str(failure.exception))
                self.assertFalse((self.base / "source.tar.gz").exists())
                path.unlink()

    def test_expanded_nested_git_is_rejected_even_if_full_scan_is_bypassed(self):
        from unittest import mock
        self.write("MANIFEST.in", "include MANIFEST.in README.md src/*/*.py\n")
        self.write("src/.git/history.py", "value='artificial-history'\n")
        with self.assertRaises(EXPORT.ExportError):
            self.export()
        guard = EXPORT._guard()
        with mock.patch.object(EXPORT, "_guard", return_value=guard), mock.patch.object(guard, "scan_tree", return_value=guard.ScanResult(0, [])):
            with self.assertRaises(EXPORT.ExportError):
                self.export()
        self.assertFalse((self.base / "source.tar.gz").exists())

    def test_old_content_bypass_classes_all_block_export(self):
        candidate = "opaque-" + "content-sentinel-" + "z" * 24
        header = "Author" + "ization"
        encoded = base64.b64encode(candidate.encode()).decode()
        cases = (
            ("src/example.json", '{"api\\u005fkey":' + json.dumps(candidate) + '}\n'),
            ("src/example.py", "headers=" + repr({header: "Basic " + candidate}) + "\n"),
            ("docs/example.md", "```yaml\napi_" + "key: " + candidate + "\n```\n"),
            ("src/example.py", "api_" + "key=base64.b64decode(" + repr(encoded) + ").decode()\n"),
        )
        for name, source in cases:
            with self.subTest(name=name):
                self.write("MANIFEST.in", "include MANIFEST.in README.md src/core.py " + name + "\n")
                path = self.write(name, source)
                with self.assertRaises(EXPORT.ExportError) as failure:
                    self.export()
                self.assertNotIn(candidate, str(failure.exception))
                self.assertFalse((self.base / "source.tar.gz").exists())
                path.unlink()

    def test_final_payload_path_check_is_independent_of_full_tree_scan(self):
        from unittest import mock
        candidate = "opaque-" + "name-sentinel-" + "z" * 24
        self.write("src/api_" + "key=" + candidate + ".py", "value=None\n")
        guard = EXPORT._guard()
        with mock.patch.object(EXPORT, "_guard", return_value=guard), mock.patch.object(guard, "scan_tree", return_value=guard.ScanResult(0, [])):
            with self.assertRaises(EXPORT.ExportError):
                self.export()
        self.assertFalse((self.base / "source.tar.gz").exists())

    def test_sensitive_archive_filename_is_rejected_without_creating_it(self):
        candidate = "opaque-" + "archive-name-sentinel-" + "z" * 24
        output = self.base / ("api_" + "key=" + candidate + ".tar.gz")
        with self.assertRaises(EXPORT.ExportError) as failure:
            EXPORT.export_release(self.root, output)
        self.assertNotIn(candidate, str(failure.exception))
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
