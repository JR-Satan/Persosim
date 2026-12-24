# Runtime checks and release scope

Project tests, test helpers and GitHub CI workflows are not distributed. This
page documents only runtime-readiness and source-release checks. Keep outputs,
native stores and caches outside the source checkout.

## Read-only readiness

With the core environment and tokenizer resources prepared:

```sh
python3 -I -B setup_runtime.py --check-only --inputs "$PERSOSIM_DATA_DIR"
python3 -I -B scripts/check_release.py
```

Read-only readiness validates installed prerequisites, input identities and
resource availability. It does not install packages, download models or call a
live provider.

## Optional offline pipeline

To exercise the runtime stages without an API credential, use a new external
output path:

```sh
.venv/bin/python -B scripts/run_offline_chain.py --output-root "$PERSOSIM_OUTPUT_ROOT/core-chain"
```

This covers Lifelong, post-hoc, source filtering, frozen K=2 workspace creation,
Scaling and final aggregation with scripted responses. Its rates verify wiring,
not model quality. Native backends need their own environments and prepared
resources; see [EVAL_RUNTIME](EVAL_RUNTIME.md).

## Source release

Before sharing code, run the full-directory guard and export only the reviewed
allowlist following the [release checklist](RELEASE_CHECKLIST.md). Exported
archives exclude Git history, private configuration and runtime products and
include a per-file SHA-256 manifest. Integrity checks are not an anonymity or
data-provenance certification.

[API configuration](../README.md#api-configuration) and the directory structure
are described in the main README. Internal operational notes and raw execution
records remain outside the public release.
