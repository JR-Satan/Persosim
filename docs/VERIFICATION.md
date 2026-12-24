# Verification commands and scope

Run these checks from the source checkout with the prepared core interpreter.
Keep generated fixtures, run outputs, native stores and caches outside the
checkout. No live API credential is needed for the default regression suite.

```sh
.venv/bin/python -B -m pytest -q
.venv/bin/python -B -m pytest -q tests/test_offline.py --allow-loopback
python3 -I -B scripts/check_release.py
```

The default tests cover core and native-integration contracts using synthetic
inputs. Optional loopback tests exercise a local scripted service; they do not
contact an external model provider. Historical checks need explicitly supplied
external artifacts and may be skipped when those artifacts are unavailable.

## Core pipeline

With tokenizer resources prepared, run the scripted Lifelong-to-Scaling chain
into a new external output path:

```sh
.venv/bin/python -B scripts/run_offline_chain.py --output-root "$PERSOSIM_OUTPUT_ROOT/core-chain"
```

The chain covers Lifelong, separate post-hoc judging, explicit source filtering,
frozen K=2 preflight/workspace creation, Scaling, post-hoc and final aggregation.
Its retrieval audit checks distinct non-target peers, same-task exclusion,
source qualification and visible token budgets. Scripted pass rates test the
execution pipeline, not model quality.

## Native backends

The four native systems need their own pinned environments and prepared public
model resources. The loopback smoke entry point is
`memory_agent/integration/scripts/run_native_offline_chain.py`; K=1 is for small
installation checks. Formal native K=2 also requires the actual validated
preflight and qualified pool, passed to execution, post-hoc and summary stages.
See [EVAL_RUNTIME](EVAL_RUNTIME.md) for the commands and required artifacts.

A complete interaction phase and complete post-hoc summary do not guarantee
that every vendor memory operation succeeded. Inspect native write/update
status and structured-output warnings when changing a chat model; do not treat
fallbacks that suppress memory evolution as warning-free compatibility.

## Source release

After checks finish, run the full-directory guard and export a new external
archive following the [release checklist](RELEASE_CHECKLIST.md). The exporter
uses the reviewed source allowlist, excludes Git history and private/generated
artifacts, and writes a per-file SHA-256 manifest. This is an integrity and
release-boundary check, not an anonymity or data-provenance certification.

[API configuration](../README.md#api-configuration) is documented briefly in the
main README. Internal provider tests, operational notes and raw execution
records are not included in the source release.
