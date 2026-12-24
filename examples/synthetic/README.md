# Synthetic, external PersoSim inputs

These are **artificial plumbing fixtures**, not benchmark records or model-quality results. The generator uses only the Python standard library and fictitious constants; it never reads an existing release, private configuration, historical outputs, or model resources. No generated JSON is included in the source checkout.

See the [field dictionary and worked records](../../docs/DATA_SCHEMA.md) for
runtime/evaluator/persona joins and the [data license/access guide](../../docs/DATA_LICENSE.md)
for the distinction between project-authored artificial fixtures and separately
licensed external benchmark inputs.

## Contract and provenance

`examples/generate_synthetic_data.py` requires an explicit new/empty directory **outside** the checkout. It refuses overwrites and source-directory aliases, including symlinks.

- Default `--users 20`: five families (`apu`, `cap`, `gds`, `pbg`, `sed`), four users per family, 50 canonical ordered tasks per user, 1,000 eligible tasks. No 100-user files are required.
- Optional `--users 100`: 20 users per family and 5,000 tasks, plus the identical four-per-family 20-user subset.
- The unchanged public runtime/evaluator contract is used for `20user_lifeline.json`, `20user_eval.json`, and, when requested, their `100user` counterparts. `persona_instances_5x20.jsonl` contains the selected population; its filename is required by the current runtime.
- Seed, recall, stale, conflict, cross-task dependency, and privacy-boundary cases are artificial. Temporal facts have concrete writers, effective dates, supersession links, and matching evaluator checks. The ten-task canary is dependency-closed without reducing the full population.
- `synthetic-manifest.json` is separate from these payloads. It records synthetic provenance, counts, file sizes, and SHA-256 hashes. Payloads do not gain synthetic metadata or relaxed schema fields. Bytes are deterministic across output directories.

Callable interface: `generate_synthetic_data(output_dir, users=20)` returns the manifest after writing it. Its module also exports test-only fictitious constants for semantic assertions.

## Generate and run from any working directory

All generated inputs, outputs, and resource caches below are external. The `chain` directory must not already exist unless deliberately using `--resume`.

```sh
CHECKOUT=/path/to/persosim-clean
WORK="$(mktemp -d /tmp/persosim-synthetic.XXXXXX)"
python3 -I -B "$CHECKOUT/examples/generate_synthetic_data.py" --output-dir "$WORK/inputs"
export PERSOSIM_DATA_DIR="$WORK/inputs"
export PERSOSIM_OUTPUT_ROOT="$WORK/outputs"
export PERSOSIM_TOKENIZER_CACHE="$WORK/tokenizer"
export PERSOSIM_MODEL_CACHE="$WORK/models"
```

Package installation and public-resource preparation are **explicit, separate steps**. They require package/public-resource access unless verified local tokenizer tables are supplied. Neither requires real benchmark inputs or calls a model API.

```sh
python3 -I -B "$CHECKOUT/setup_runtime.py" --install-core --core-venv "$WORK/core" --skip-check
python3 -I -B "$CHECKOUT/setup_runtime.py" --prepare-tokenizer
# Restricted-network alternative supplying both local tables for the preceding command:
# python3 -I -B "$CHECKOUT/setup_runtime.py" --prepare-tokenizer --tokenizer-file /external/o200k_base.tiktoken --cl100k-tokenizer-file /external/cl100k_base.tiktoken

"$WORK/core/bin/python" -I -B "$CHECKOUT/setup_runtime.py" --check-only --inputs "$WORK/inputs" --core-venv "$WORK/core"
"$WORK/core/bin/python" -I -B "$CHECKOUT/scripts/preflight_aggregate_runner.py" --data-dir "$WORK/inputs"
"$WORK/core/bin/python" -I -B "$CHECKOUT/scripts/run_offline_chain.py" --data-dir "$WORK/inputs" --output-root "$WORK/chain"
```

By default, the chain uses the existing full 20-user Lifelong campaign, post-hoc evaluator, evaluator-pass-only Population Experience, frozen/isolated all-user K=2 Scaling workspace, and full 20-user Scaling campaign. The peer audit rejects target-user leaks, duplicate peer users, and retrieval stages without exactly two peers. Scripted rates verify plumbing only. `--all-models` retains the existing four-model axis; it is not needed for a one-model smoke run.

For the optional full-release **input check**, generate with `--users 100` into a different fresh directory and add `--full-release` to `setup_runtime.py --check-only`. The K=2 population chain still uses the established 20-user contract.

## Read-only checks and cache selection

`setup_runtime.py` with no preparation flags, or with `--check-only`, performs read-only verification. Missing manifests, input files, environments, packages, tokenizer tables, or requested native public-model resources fail visibly. It does not install packages, download resources, create caches, copy inputs into `data/`, or run pytest. `--check-only` cannot be combined with preparation or artifact-producing tests. `--skip-check` explicitly means runtime readiness has not been asserted. `--inputs DIR --skip-check` verifies the external manifest in place without requiring an installed runtime.

Exact core token counts require the local `o200k_base` table with SHA-256 `446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d`, stored under cache key `fb374d419588a4632f3f557e76b4b70aebbca790`. StructMem/LightMem additionally require a verified local `cl100k_base` table. Neither tokenizer table has an approximation or runtime download.

Tokenizer cache precedence is `PERSOSIM_TOKENIZER_CACHE`, `TIKTOKEN_CACHE_DIR`, `DATA_GYM_CACHE_DIR`, then an external home cache (`$XDG_CACHE_HOME/persosim/tokenizer` or `~/.cache/persosim/tokenizer`). Empty values are ignored. `PERSOSIM_MODEL_CACHE` selects the shared native cache; its default is the corresponding external `persosim/models` directory. Preparation passes the adapters' actual `huggingface/hub` directory explicitly to public-model downloads, using the exact revisions in `requirements/model-resources.json`. It records a separate resource manifest in the external model-cache root for read-only inventory/hash checks; it does not record one in the source checkout.

## Tests and native prerequisites

Root `conftest.py` generates fresh external 20-user inputs before core/integration test imports, including a warm-import harness, and supplies a lazy optional 100-user fixture. Pytest does not depend on source/data or historical runs. Default tests block networking. Local wire tests are visibly skipped unless `--allow-loopback` is supplied; that flag still prohibits external networking. Historical-output checks need an explicit existing external `--historical-output-root`, otherwise they skip visibly.

Core tests require an installed core interpreter and the verified local tokenizer tables. They do not need provider credentials. Use `-B`, `-p no:cacheprovider`, and an external `--basetemp` for a clean checkout. `--run-offline-tests` is a separate, explicit setup action, not part of read-only checking.

Real native installation/end-to-end execution is a separate prerequisite, not established by the synthetic adapter-unit tests. Use Linux and Python **3.11**, separate native environments, the unchanged requirements pins, bundled vendor source, and CPU PyTorch **2.5.1** preparation before native dependency installation. Setup validates native interpreter compatibility before installation and never silently upgrades a mismatched existing native environment.

```sh
python3 -I -B "$CHECKOUT/setup_runtime.py" --native all --install-native --native-python python3.11 --skip-check
python3 -I -B "$CHECKOUT/setup_runtime.py" --native all --prepare-models --skip-check
"$WORK/core/bin/python" -I -B "$CHECKOUT/setup_runtime.py" --check-only --inputs "$WORK/inputs" --core-venv "$WORK/core" --native all
```

A-Mem, StructMem, and LightMem require their fixed public Sentence-Transformers and, where applicable, LLMLingua snapshots. `--check-only --native SYSTEM` additionally requests offline model loading in the selected native interpreter; matching inventory/hashes alone is not proof that native dependencies can load a model, and neither step runs a native end-to-end conversation. Mem0 has no local model prefetch but uses provider embeddings in real runs. Real native runs also need explicit external API configuration (or an explicitly selected local offline wire backend). No native pins, temperatures, numeric budgets, memory identities, freeze, isolation, or recovery rules are replaced by the synthetic fixtures.
