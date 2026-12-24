# Source-release checklist

This repository distributes **code, five reviewed MIT-licensed public benchmark
inputs, and explicitly synthetic examples**. It must not distribute credentials,
private persona histories, private evaluation records, raw model conversations,
experiment outputs, downloaded models, or virtual environments. A secret-free
working tree is not a guarantee that an existing Git history is secret-free.

## Before sharing a folder

1. Keep private configuration and unreviewed datasets outside the folder being
   shared. The five hash-bound files in `data/` are the only bundled benchmark
   payloads; do not add another dataset beside them. Do not fill in
   `.env.example` or API example templates with real credentials.
2. Review new fixtures manually. A small file, a public-looking identifier, or a
   redacted API key does not make a conversation or dataset anonymous.
3. Run the offline guard regressions, then the full-directory guard:

   ```sh
   python3 -I -B tests/test_release_guard.py
   python3 -I -B scripts/check_release.py
   ```

   Use `python3 -I -B` for Python checks: isolated imports avoid ambient local
   modules, and `-B` prevents bytecode from polluting the source tree. A successful
   scan reports zero findings. The guard reports only relative locations, line
   numbers, rule names, and fixed remediation messages, never matching credential
   values. Unsafe filenames use stable opaque identifiers; all C0/DEL terminal
   controls (including ESC) are escaped in paths in both text and JSON reports.
   Unreadable, binary, non-UTF-8, oversized, nonregular, and linked files fail the
   scan rather than being silently treated as safe. Secret-bearing file and
   directory names cause findings, even when file contents are clean; redacting
   the reported name does not make it releasable. Only the checkout's root `.git`
   metadata is excluded from this source-file scan. Nested `.git` directories
   are rejected, and no `.git` path may enter an exported payload.
4. Inspect the actual file list. The ignore file is a convenience, not a security
   boundary: an ignored private file is still present when an entire folder is
   zipped or copied. Do not share the original working directory wholesale.
5. Re-run the offline tests after changing code or examples. Build artifacts,
   caches, and test outputs must go to fresh temporary directories outside the
   source release. After **all** tests and other checks finish, run the final
   full-directory scan again; do not package a tree scanned only before tests:

   ```sh
   python3 -I -B scripts/check_release.py
   ```

6. Export only the reviewed `MANIFEST.in` payload to a **new external file**:

   ```sh
   python3 -I -B tests/test_export_release.py
   python3 -I -B scripts/check_release.py
   python3 -I -B scripts/export_release.py --output /external/persosim-clean-source.tar.gz
   ```

   The stdlib exporter scans the complete checkout before selecting direct
   allowlist patterns, checks the exact bytes it packages, and never uses Git
   history or package-build auto-inclusion. It rejects links, missing named
   source files, unsafe content or names, nested Git paths, unknown manifest
   directives, and overwrites. The expanded file names are validated again,
   independently of the full-directory scan and literal manifest patterns.
   `SOURCE_MANIFEST.json` records every included source path, size, and SHA-256.
   Given identical source bytes, archive bytes are reproducible. Extract into
   a fresh external directory and run its `scripts/check_release.py` before
   distributing the archive. Do not add raw traces or unreviewed datasets alongside it.

## Before updating an existing Git repository

- Transfer only the reviewed source files, not the original `.git` directory.
- Inspect `git status --short --untracked-files=all` before staging anything.
- After deliberately staging the intended release, use:

  ```sh
  python3 -I -B scripts/check_release.py --tracked
  ```

  This checks **the actual Git index blobs**, including files that an ignore
  rule cannot remove from Git. Cleaning a working-tree file after staging it
  does not hide an unsafe staged version from this check. Index size/content
  reads ignore Git replacement refs, and unresolved index conflicts fail closed.
  Unstaged local edits are not part of the index scan, so use the full-directory
  scan as well when sharing a folder. Run tests before the final scans, and
  repeat both scans if files or the index change afterward. The index check
  intentionally fails for an empty, unstaged Git repository. Use the default
  directory scan for a fresh clean tree.
- Check the staged diff and the upstream repository's existing history separately.
  Removing a credential from the latest files does not revoke it or remove old
  copies. If a credential was previously published, revoke/rotate it and decide
  how to remediate history before publication. Do not rewrite history casually.
- Do not attach raw evaluation traces as public CI artifacts or release assets.

## What the guard does not prove

The guard catches known credential formats, opaque literal credential
assignments, literal Authorization schemes including Basic/Bearer/Digest and
Azure `api-key` headers, credential-bearing
URLs, machine-specific paths, prohibited configuration/data paths, generated
directories, and unsupported source artifacts. Simple quoted/unquoted dotenv,
shell, YAML, INI/config, and TOML credential scalars are checked; quoted hashes
are preserved while separated inline comments are ignored. Unsupported complex
or multiline credential scalars fail closed rather than being certified safe.
Campaign `key_01`-style credentials and YAML flow-map credential scalars are
checked as well; environment-reference field names are not credential values.
JSON credential names are checked after JSON decoding, including Unicode
escapes, nested objects, and explicitly allowed synthetic JSONL records. Invalid
or duplicate-key JSON files fail with a review-required finding. Markdown fenced
JSON and simple YAML/INI/TOML/shell/environment examples are checked too; document
code blocks do not provide an exemption for unquoted credentials. Quoted YAML
mapping keys are decoded before matching credential names, including flow maps.
In Python source files, `os.getenv`, imported `getenv`, `os.environ.get`, and
`environ.get` literal defaults are inspected with static syntax parsing. Scanned
code and shell text are **never executed**, and no external scanner or API is
required.

Literal base64 and hexadecimal credential expressions are decoded statically
using a small supported syntax set. No inspected function is executed. Unknown
encoding transformations or direct credential-producing calls cause
`unsupported-credential-expression` and require independent review; they are not
certified safe merely because a known token prefix is absent. Ordinary runtime
references, explicit environment lookups, and supported configuration/schema
helpers remain usable. This is not general alias, data-flow, or program analysis.

Only complete environment references such as `$PERSONSIM_API_KEY` and
`${PERSONSIM_API_KEY}`, explicit markers such as `YOUR_API_KEY`/`<YOUR_API_KEY>`,
and documented dummy values are placeholders. A variable expansion with a
literal default, a concatenated literal fragment, or an arbitrary angle-bracket
value is not exempt. The same explicit placeholder checks apply to URL auth and
query values. Test directories have no general credential exemption; only
explicit artificial values such as `test-1` or `offline` are allowed.

This is a local regression check, **not a general detector of personal
information or a formal privacy certification**. Static checks do not resolve
arbitrary aliases, data flows, encodings, or configuration languages. A value
passed through a separate unrecognized variable or indirect helper still needs
human provenance review; a clean scan cannot establish that data is anonymous.
The primary protection is the source allowlist, exact SHA-256 bindings for the
five reviewed public inputs, and the exclusion of every other dataset and all
experiment outputs. Any newly introduced data requires an independent
provenance and privacy review.
