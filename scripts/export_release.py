#!/usr/bin/env python3
"""Export the reviewed source allowlist into a new external archive.

No Git metadata, private inputs, environments, or runtime products are copied.
The five hash-bound public benchmark payloads and their manifest are included.
This stdlib exporter interprets only the supported MANIFEST.in directives; it
does not rely on package-build defaults or execute any inspected source.
"""
from __future__ import annotations

import argparse
import fnmatch
import gzip
import hashlib
import importlib.util
import io
import json
from pathlib import Path, PurePosixPath
import shlex
import stat
import tarfile


ARCHIVE_MANIFEST = "SOURCE_MANIFEST.json"


class ExportError(ValueError):
    """A fixed, non-sensitive source-release diagnostic."""


def _guard():
    path = Path(__file__).resolve().with_name("check_release.py")
    spec = importlib.util.spec_from_file_location("persosim_export_guard", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def reviewed_paths(root: Path) -> list[PurePosixPath]:
    """Read direct include globs; forbid arbitrary recursive build rules."""
    guard = _guard()
    try:
        lines = (root / "MANIFEST.in").read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError):
        raise ExportError("Cannot read the reviewed source manifest.") from None
    includes, prunes, excludes = [], [], []
    for line in lines:
        try:
            parts = shlex.split(line, comments=True)
        except ValueError:
            raise ExportError("Unsupported source manifest syntax.") from None
        if not parts:
            continue
        command, patterns = parts[0], parts[1:]
        if command not in {"include", "prune", "global-exclude"} or not patterns:
            raise ExportError("Unsupported source manifest directive.")
        for pattern in patterns:
            path = PurePosixPath(pattern)
            if path.is_absolute() or ".." in path.parts or "**" in pattern or ".git" in path.parts:
                if command == "prune" and pattern == ".git":
                    continue
                raise ExportError("Source manifest paths must remain inside the checkout.")
        {"include": includes, "prune": prunes, "global-exclude": excludes}[command].extend(patterns)
    selected: set[PurePosixPath] = set()
    for pattern in includes:
        try:
            matches = list(root.glob(pattern))
        except (OSError, ValueError):
            raise ExportError("Cannot enumerate reviewed source files.") from None
        if not matches and not any(char in pattern for char in "*?["):
            raise ExportError("A named reviewed source file is missing.")
        for path in matches:
            rel = PurePosixPath(path.relative_to(root).as_posix())
            if any(fnmatch.fnmatchcase(rel.as_posix(), item) or rel.as_posix().startswith(item.rstrip("/") + "/") for item in prunes):
                continue
            if any(fnmatch.fnmatchcase(rel.name, item) for item in excludes):
                continue
            if ".git" in rel.parts or guard.file_rule(rel) is not None or guard.directory_rule(rel) is not None:
                raise ExportError("The reviewed payload contains a prohibited file.")
            if any(root.joinpath(*rel.parts[:index]).is_symlink() for index in range(1, len(rel.parts) + 1)):
                raise ExportError("The reviewed payload contains a linked file.")
            try:
                mode = path.lstat().st_mode
            except OSError:
                raise ExportError("Cannot inspect a reviewed source file.") from None
            if not stat.S_ISREG(mode):
                raise ExportError("The reviewed payload must contain only regular files.")
            selected.add(rel)
    if not selected:
        raise ExportError("The reviewed source payload is empty.")
    return sorted(selected)


def export_release(root: Path, output: Path) -> dict:
    root = root.resolve()
    output = output.absolute()
    if not root.is_dir():
        raise ExportError("Source root is not a directory.")
    if output.resolve().is_relative_to(root):
        raise ExportError("Archive output must be outside the source checkout.")
    if output.exists() or output.is_symlink():
        raise ExportError("Archive output must be a new file.")
    if not output.parent.is_dir() or output.suffixes[-2:] != [".tar", ".gz"]:
        raise ExportError("Use an existing external directory and a .tar.gz filename.")
    guard = _guard()
    if guard.path_rule(PurePosixPath(output.name)) is not None:
        raise ExportError("Archive filename must not contain sensitive values.")
    selected = reviewed_paths(root)
    selected_names = {rel.as_posix() for rel in selected}
    if ARCHIVE_MANIFEST in selected_names:
        raise ExportError("SOURCE_MANIFEST.json is reserved for generated archive metadata.")
    result = guard.scan_tree(root, require_public_data=True)
    if result.findings:
        raise ExportError("Full-directory release check failed; run check_release.py for locations.")
    required_public_data = set(guard.REVIEWED_PUBLIC_DATA) | {guard.PUBLIC_DATA_README}
    if not required_public_data <= selected_names:
        raise ExportError("The reviewed source payload must include the complete public data set.")
    payload = []
    records = []
    for rel in selected:
        try:
            raw = root.joinpath(*rel.parts).read_bytes()
        except OSError:
            raise ExportError("Cannot read a reviewed source file.") from None
        digest = hashlib.sha256(raw).hexdigest()
        reviewed_data = guard.REVIEWED_PUBLIC_DATA.get(rel.as_posix())
        if reviewed_data is not None:
            if (len(raw), digest) != reviewed_data:
                raise ExportError("Reviewed public data failed the final integrity check.")
        else:
            if len(raw) > guard.MAX_FILE_BYTES or b"\0" in raw:
                raise ExportError("The reviewed payload contains unsupported content.")
            try:
                text = raw.decode("utf-8")
            except UnicodeError:
                raise ExportError("Cannot read a reviewed UTF-8 source file.") from None
            if guard.content_findings(rel, text):
                raise ExportError("Reviewed source content failed the final release check.")
        payload.append((rel.as_posix(), raw))
        records.append({"path": rel.as_posix(), "bytes": len(raw), "sha256": digest})
    manifest = {"format": "persosim-clean-source-v1", "files": records}
    payload.append((ARCHIVE_MANIFEST, (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()))
    assert len({name for name, _ in payload}) == len(payload), "Archive payload paths must be unique."
    created = False
    try:
        with output.open("xb") as handle:
            created = True
            with gzip.GzipFile(fileobj=handle, mode="wb", filename="", mtime=0) as compressor:
                with tarfile.open(fileobj=compressor, mode="w") as archive:
                    for name, raw in sorted(payload):
                        info = tarfile.TarInfo("persosim-clean/" + name)
                        info.size, info.mode, info.mtime = len(raw), 0o644, 0
                        info.uid = info.gid = 0
                        info.uname = info.gname = ""
                        archive.addfile(info, io.BytesIO(raw))
        digest = hashlib.sha256(output.read_bytes()).hexdigest()
    except OSError:
        if created:
            try:
                output.unlink()
            except OSError:
                pass
        raise ExportError("Cannot create the external source archive.") from None
    return {"source_files": len(records), "archive_files": len(payload), "sha256": digest}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = export_release(args.root, args.output)
    except ExportError as error:
        print(str(error))
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
