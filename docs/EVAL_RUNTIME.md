# Evaluation runtime and reproduction

This guide describes the retained **current** protocol. `K` is the number of
distinct non-target peer users visible to a Scaling target; the main condition
is **K=2**. Smoke checks use fictitious inputs and scripted responses, not model
quality measurements. The five bundled public input files are MIT licensed.
Live runs use those files or separately authorized custom inputs and privately
supplied routes. No credentials or private endpoint values belong in commands,
screenshots, released artifacts, or error summaries.

## Prepare a source checkout

The core needs Python >=3.10 and an editable installation. **Linux/Python 3.11**
is the supported native preparation profile, with four **separate** environments.
`setup_runtime.py --install-core` explicitly prepares the core `.venv`;
`--native SYSTEM --install-native --native-python python3.11` explicitly prepares
a selected native environment. Merely selecting `--native` does not install it.
An existing environment can prepare the pinned profile with
`python -m pip install -r requirements/core-lock.txt -e .`. The broader
`python -m pip install -e '.[test]'` installs from lower bounds and is not the
locked reproduction profile.
A wheel alone does not carry the checkout's scripts and native vendor trees.

Before starting a process, optionally select a custom input directory with
`PERSOSIM_DATA_DIR`; the default is the bundled `data/` release. Keep private
configuration, outputs, and caches separate with `PERSOSIM_LLM_CONFIG_DIR`,
`PERSOSIM_OUTPUT_ROOT`, `PERSOSIM_NATIVE_OUTPUT_ROOT`,
`PERSOSIM_TOKENIZER_CACHE`, and `PERSOSIM_MODEL_CACHE`. CLI input/output arguments
remain available. Exact visible budgets use the checksum-verified public
`o200k_base` table; StructMem/LightMem additionally need `cl100k_base` during
LLMLingua initialization. There is no approximate counting fallback.
`setup_runtime.py --prepare-tokenizer` prepares both tables. On restricted
networks, use `--tokenizer-file /path/to/o200k_base.tiktoken` and
`--cl100k-tokenizer-file /path/to/cl100k_base.tiktoken`. Preparation without
local files may download the public tables. With no preparation flag, a missing
table is an error, not an implicit download. Native embeddings/compression
models are additional resources, not part of the source release.

Bootstrap options retained for controlled setup:

- `--install-core`: explicitly create/install the editable core environment;
  installation needs no data. `--core-venv DIR` selects its location.
- `--native SYSTEM ... --install-native --native-python python3.11`: explicitly
  create separate pinned Linux/Python 3.11 native environments.
- `--prepare-tokenizer [--tokenizer-file FILE]
  [--cl100k-tokenizer-file FILE]`: explicitly provision both public tokenizer
  tables; supplied local files must pass checksum validation.
- `--native SYSTEM --prepare-models`: explicitly prefetch native public models.
- `--inputs DIR`: verify authorized or generator-created inputs **in place**;
  `--input-manifest FILE` supplies an explicit size/SHA-256 manifest.
- `--full-release`: explicitly require/validate the optional 100-user pair too.
- `--check-only`: read-only package/input/tokenizer/model/contract checks, with
  **no pip, downloads, cache creation, or pytest**. Incompatible preparation or
  artifact-producing flags are rejected.
- `--run-offline-tests`: explicitly run artifact-producing pytest, separately
  from read-only checks, using fresh external test directories.
- `--skip-check`: preparation/manifest verification only, **not** runtime readiness.
- `--no-model-prefetch`: compatibility flag; models are never prefetched implicitly.

Package indexes, tokenizer storage, and model hubs may be contacted during
preparation. **No live model provider calls** is a different claim from **no
network downloads**. After resources are present, set `HF_HUB_OFFLINE=1` and
`TRANSFORMERS_OFFLINE=1` to prevent hub access. Native integration also defaults
to `LITELLM_LOCAL_MODEL_COST_MAP=true`, using LiteLLM's bundled pricing/context
metadata instead of its remote cost-map request; an explicit user override is
required to refresh that metadata. Keep native dependency pins and
`requirements/a_mem-linux-lock.txt`; the unused legacy remote-install recipe is
omitted from this source version.

The local public-model specification is [model-resources.json](../requirements/model-resources.json):
it pins the MiniLM and LLMLingua commit revisions and required configuration,
tokenizer and weight-file alternatives. Explicit preparation records the actual
snapshot file inventory and hashes. A basic resource check validates those files;
`--check-only --native SYSTEM` also requests offline loading in that system's
prepared interpreter. It can fail on incompatible native dependencies even when
file hashes match. Neither check runs the complete native conversation pipeline
or contacts a live model provider. See [REPRODUCIBILITY](REPRODUCIBILITY.md).

## Artificial contract checks

The stdlib-only generator writes into a new/empty external directory:

```sh
python3 -B examples/generate_synthetic_data.py --output-dir "$PERSOSIM_DATA_DIR" --users 20
```

`--users 100` additionally produces the 100-user contract pair. The generator
constructs fictitious records and a separate synthetic provenance manifest; it
does not read released records, API files, caches, or prior runs.

```sh
.venv/bin/python -B -m pytest -q
.venv/bin/python -B scripts/run_offline_chain.py --output-root "$PERSOSIM_OUTPUT_ROOT/artificial-chain"
```

Default pytest uses fresh external synthetic inputs and output directories,
collecting `tests/` and `memory_agent/integration/tests/`. It does not collect
`memory_agent/{mem0,a_mem,structmem,lightmem}/tests/`. External network access is
blocked. A missing tokenizer/dependency/model is reported, not silently replaced
with a different tokenizer or a successful live test.

Optional **loopback** wire tests use `-m loopback --allow-loopback`; that option
opens local sockets only, never external routes. Optional **native** tests select
one native directory explicitly with that system's interpreter. Historical output
checks are opt-in and must receive an explicit external directory; no old runs
are discovered in the source tree. These categories must not be presented as
provider-backed evaluation.

## Staged core reproduction

Read [API configuration in the main README](../README.md#api-configuration)
before choosing Lifelong/Scaling role models and routes.

Set `CORE_PY=.venv/bin/python`, `MODEL_SLUG` to a key of `PHASE1_MODELS` in
`src/personsim_eval/phase1_campaign.py`, and `API_CONFIG` to an external private
configuration file. Do not put API keys in shell arguments. Use a **new** output
root for a new data release or protocol. These commands are live unless an
explicit supported `--offline` flag is supplied; do not mix the two modes.

```sh
PHASE="$PERSOSIM_OUTPUT_ROOT/lifelong"
SOURCE="$PERSOSIM_OUTPUT_ROOT/qualified-source/$MODEL_SLUG"
PREFLIGHT="$PERSOSIM_OUTPUT_ROOT/scaling-preflight/$MODEL_SLUG-k2.json"
SCALING="$PERSOSIM_OUTPUT_ROOT/scaling/$MODEL_SLUG-k2"
"$CORE_PY" -B scripts/validate_aggregate_runtime.py --dataset 20user
"$CORE_PY" -B scripts/preflight_all_lifelines.py
"$CORE_PY" -B scripts/run_lifelong_phase1_campaign.py --phase-root "$PHASE" --model "$MODEL_SLUG" --api-config "$API_CONFIG" --run-only
"$CORE_PY" -B scripts/run_posthoc.py --root "$PHASE/models/$MODEL_SLUG" --api-config "$API_CONFIG"
"$CORE_PY" -B scripts/build_model_artifacts.py --model-dir "$PHASE/models/$MODEL_SLUG"
"$CORE_PY" -B scripts/filter_scaling_source.py --source-model-dir "$PHASE/models/$MODEL_SLUG" --output-root "$SOURCE" --filter evaluator-pass
"$CORE_PY" -B scripts/prepare_population_k2_scaling.py --model-dir "$SOURCE" --source-protocol "$PHASE/formal_protocol.json" --output "$PREFLIGHT"
"$CORE_PY" -B scripts/initialize_scaling_k_workspace.py --preflight "$PREFLIGHT" --experiment-root "$SCALING"
"$CORE_PY" -B scripts/audit_scaling_k_workspace.py --experiment-root "$SCALING"
"$CORE_PY" -B scripts/run_scaling_k_campaign.py --experiment-root "$SCALING" --api-config "$API_CONFIG" --run-only
"$CORE_PY" -B scripts/run_posthoc.py --root "$SCALING/conditions" --api-config "$API_CONFIG"
"$CORE_PY" -B scripts/run_scaling_k_campaign.py --experiment-root "$SCALING" --api-config "$API_CONFIG"
```

`filter_scaling_source.py` is the required Lifelong→Scaling source boundary.
Its default `evaluator-pass` filter keeps successful interactions with current
passing judgments. `--filter none` (alias `unfiltered`) deliberately keeps all
complete frozen records and is a different experiment. The selected filter and
source hashes are propagated into preflight/run metadata and checked on resume;
do not change filters within an existing workspace.

Repeat `--model` for the requested Lifelong subset. Route discovery is limited
to that subset and its shared simulator/judge/embedding services, initialized
from the first selected condition. The default condition discovers `api.local.md`;
non-default conditions discover `api.external.local.md`. An explicit
`--api-config` bypasses that discovery. Selection does **not** rewrite the frozen
four-model identities. The current K=2 producer inherits the source evaluator,
secondary evaluator, voting policy, and applicable execution settings from the
explicit source protocol; never infer it from an unrelated output directory.

The final Scaling invocation is required after post-hoc: it aggregates judged
results and marks the workspace `complete` only when every expected baseline and
condition task has a current boolean judgment. A `run_complete` interaction
phase alone, missing post-hoc evidence, or any unresolved judgment is not a
completed experiment and cannot produce a complete overview. Verify the final
workspace and summary files before using outputs; the
[execution map](REPRODUCIBILITY.md) identifies the expected artifacts.

Post-hoc validates complete run/persona/task identities and frozen input hashes.
Cached judgments must match both the input and the versioned judge-policy binding.
Legacy external judgments without the new binding, or a deliberate change of
judge/model/voting settings, require an explicit `--force` re-evaluation. It appends
new evidence rather than rewriting history. Invalid or identity-mismatched input
must be repaired from its authorized original source; `--force` does not bypass
input validation. Native qualification consumes the latest current verdict,
including unresolved final attempts, rather than selecting an older passing row.

`prepare_scaling_k_experiment.py` retains the exploratory five-family/K sweep.
Its default preflight output and the workspace initializer's default input are
both beneath **`PERSOSIM_OUTPUT_ROOT/scaling-preflight/`**, not `configs/scaling/`.
They retain their filename and CLI overrides. The initializer and Scaling
campaign retain the same default experiment root. The audit script retains a
different exploratory default root, so pass `--experiment-root` explicitly, as
above. `run_offline_chain.py` uses explicit paths under its supplied output root;
its `scaling_preflight/` subdirectory is an override, not the producer's default.

## Frozen settings and evidence

The core campaign defaults are unchanged:

| Role or boundary | Completion cap | Timeout | Transport retries |
| --- | ---: | ---: | ---: |
| Tested agent | 4096 tokens | 240 s | 1 |
| User simulator | 2048 tokens | 90 s | 3 |
| Campaign evaluator | 32768 tokens | 180 s | 2 |
| Separate post-hoc evaluator | 32768 tokens | 180 s | 3 |
| Transcript embedding | configured model | 90 s | 4 |

All campaign role temperatures are **0.0**. Completion caps include provider
hidden reasoning where applicable; they are not memory allowances. The default
user simulator and four tested models remain the identifiers in the retained
source. Native routing has its **own retained caps and retries** (including the
8192-token tested-agent cap and transport retry ceiling 4); do not transplant
core settings into it. Native update/embedding identities are in
`integration.registry.SYSTEM_RELEASES` and the per-system READMEs.

`2plus1` means primary and secondary independently judge the **same frozen
input**, with one primary tie-break if the initial valid pass/fail votes do not
agree. A whole coherent verdict is selected; flags from different judges are
not spliced. Structural invalidity is not a valid vote; without two agreeing
valid verdicts the result stays `pass=null`. The default campaign judges and
secondary judge are frozen in its protocol. Semantic evaluator attempt ceilings
remain 2, or 3 when stale-state checks require it; transport retries and tie-break
votes are separate layers. Changing judges, voting, or temperatures requires a
new root, not reinterpretation of an existing run.

Core NaiveRAG self memory uses **`memory_vs_naiverag_fair_v3`** with a shared
**2048-token** visible allowance and Q-short (request plus latest target-user
utterance) for self retrieval. Native self memory instead uses **2048 tokens of
recent transcript plus an independent 2048-token older/native pool** (up to 4096
self-memory tokens). Native candidate-pool size is **50**. Peer examples have an
independent **2048 tokens per selected source user**; K=2 can therefore add up
to 4096 peer memory tokens, separate from self memory. Self chronology, source
filtering, query schedules, packing, and non-authority are specified in the
[peer-memory contract](scaling_peer_memory_contract.md). Opt-in independent
recent/older NaiveRAG budgets require a fresh protocol/root; they must not be
confused with the authoritative native 2048+2048 profile.

## Native lifecycle and recovery

[API configuration in the main README](../README.md#api-configuration)
summarizes native role models and the separate memory-update route. Preserve
those identities when freezing the population and preparing Scaling preflight.

Native Lifelong stores are per-system/per-run/per-user and start empty. Dual
writes retain the observed transcript audit alongside native representations.
Freeze completed shards using `integration/scripts/freeze_population.py`, then
build the **separate qualified provenance manifest** with
`integration/scripts/build_qualified_population_pool.py`. Qualification does
not rewrite the frozen native store: it gates retrieval with the evaluator-pass
allowlist. `integration/scripts/prepare_scaling_k2.py` freezes the formal K=2
preflight from that qualified pool and the actual API routing/model choices; it
requires the full 20-user population. Scaling consumes and validates this
preflight before opening a backend, opens other-user source shards read-only,
starts fresh target state, and verifies vendor/adapter/data/pool identities. Do
not rebuild source memory by ingesting gold data or another model's interactions.

For a staged native run, set `SYSTEM` to one of the four native systems and
`PERSONA_IDS` to the complete authorized 20-user inventory (no example/private
identities are embedded here). Core/tokenizer/native resources must already be
prepared. The native CLI reads the qualified pool and the native K=2 preflight,
**not** the core Scaling workspace format. The preflight is a required execution
constraint for K=2, not an informational sidecar.

```sh
NATIVE_PY="memory_agent/$SYSTEM/.venv/bin/python"
NATIVE_ROOT="$PERSOSIM_NATIVE_OUTPUT_ROOT"
SOURCE_RUN="$NATIVE_ROOT/$SYSTEM/lifelong/example-lifelong"
POOL="$NATIVE_ROOT/$SYSTEM/pool/example-qualified-pool"
NATIVE_PREFLIGHT="$PERSOSIM_OUTPUT_ROOT/scaling-preflight/$SYSTEM-k2.json"
for PERSONA_ID in $PERSONA_IDS; do
  "$NATIVE_PY" -B memory_agent/integration/scripts/run_condition.py --system "$SYSTEM" --setting lifelong --data-dir "$PERSOSIM_DATA_DIR" --output-root "$NATIVE_ROOT" --run-id example-lifelong --persona-id "$PERSONA_ID" --api-config "$API_CONFIG" --defer-evaluation
done
"$CORE_PY" -B scripts/run_posthoc.py --root "$SOURCE_RUN/users" --api-config "$API_CONFIG"
"$NATIVE_PY" -B memory_agent/integration/scripts/freeze_population.py --system "$SYSTEM" --source-users-root "$SOURCE_RUN/users" --pool-root "$POOL" --source-run-id example-lifelong
"$NATIVE_PY" -B memory_agent/integration/scripts/build_qualified_population_pool.py --frozen-population-manifest "$POOL/population_manifest.json" --lifelong-run-root "$SOURCE_RUN" --output "$POOL/qualified_population_manifest.json"
"$NATIVE_PY" -B memory_agent/integration/scripts/prepare_scaling_k2.py --qualified-pool-manifest "$POOL/qualified_population_manifest.json" --output "$NATIVE_PREFLIGHT" --api-config "$API_CONFIG"
for PERSONA_ID in $PERSONA_IDS; do
  "$NATIVE_PY" -B memory_agent/integration/scripts/run_condition.py --system "$SYSTEM" --setting scaling --data-dir "$PERSOSIM_DATA_DIR" --output-root "$NATIVE_ROOT" --run-id example-scaling --persona-id "$PERSONA_ID" --api-config "$API_CONFIG" --pool-manifest "$POOL/qualified_population_manifest.json" --peer-k 2 --scaling-preflight "$NATIVE_PREFLIGHT" --defer-evaluation
done
"$CORE_PY" -B scripts/run_posthoc.py --root "$NATIVE_ROOT/$SYSTEM/scaling/example-scaling/users" --api-config "$API_CONFIG" --scaling-preflight "$NATIVE_PREFLIGHT" --pool-manifest "$POOL/qualified_population_manifest.json"
```

The K=2 preflight binds the qualified-pool SHA-256, target/candidate inventory,
model identities, route fingerprints, evaluation strategy, and native
recent/older 2048+2048 budget. Missing or drifting bindings fail before native
backend construction. Its SHA-256 is recorded in each run configuration and
checked on resume. Native K=2 post-hoc judging and the downstream summary pass
also require the real `--scaling-preflight` and `--pool-manifest` files; they
revalidate the preflight document, qualified pool, complete model/route map,
and run identity rather than trusting the hash string recorded in
`run_config.json`. The multi-system summarizer takes one `SYSTEM=/path` pair for
each option. K=1 is only for small non-formal smoke chains.

All users run their full 50-task Lifelong/Scaling sequence by default. Do not
change native role defaults, vote policy, or completion caps between these stages.
For scheduling instead of a shell loop, retained native campaign/supervisor
entry points are available; use their `--help` and preserve the same identities.

The Lifelong scheduler keeps fixed shared worker slots (default 5), retries only
failed personas, and retains the per-persona ceiling (default 3); it does not
silently degrade to a different concurrency protocol. Scaling retains its
default maximum 8 attempts and 20-second retry cooldown. Frozen data hashes,
protocol/prompt hashes, checkpoints, append-only interaction/evaluation evidence,
native-store identity, and task ledgers are the resume authority. A blocked or
degraded run is not complete. Use the existing root only for a compatible resume;
inspect reported recovery state rather than resetting counters, deleting partial
records, or altering the source pool. Post-hoc recovery must not rerun successful
interactions or feed evaluator state back into memory. Error summaries are
sanitized separately; evaluation evidence is not globally rewritten or redacted
by a generic JSON filter.
