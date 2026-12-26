# Evaluation runtime and reproduction

This guide describes the retained **current** protocol. `K` is the number of
distinct non-target peer users visible to a Scaling target; the main condition
is **K=2**. The five bundled public input files are MIT licensed. Live runs use
those files or separately authorized custom inputs and privately supplied
routes. No credentials or private endpoint values belong in commands,
screenshots, released artifacts, or error summaries.

## Prepare a source checkout

The core needs Python >=3.10 and an editable installation. **Linux/Python 3.11**
is the supported native preparation profile, with four **separate** environments.
`setup_runtime.py --install-core` explicitly prepares the core `.venv`;
`--native SYSTEM --install-native --native-python python3.11` explicitly prepares
a selected native environment. Merely selecting `--native` does not install it.
An existing environment can prepare the pinned profile with
`python -m pip install -r requirements/core-lock.txt -e .`. The broader
`python -m pip install -e .` installs from lower bounds and is not the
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
- `--inputs DIR`: verify the bundled inputs or authorized external inputs
  **in place**; `--input-manifest FILE` supplies an explicit size/SHA-256 manifest.
- `--full-release`: explicitly require/validate the optional 100-user pair too.
- `--check-only`: read-only package/input/tokenizer/model/contract checks, with
  **no pip, downloads or cache creation**. Incompatible preparation flags are
  rejected. The public runtime does not include the project test suite or CI.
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

The scripted `--offline` flags retained by the formal core campaign,
post-hoc, and workspace/preflight entry points are alternatives to live model
calls. They do not change the data contract or replace a formal experiment.
Do not mix offline and live modes in one output root.

## Staged core reproduction

### RQ1 reference histories

`scripts/run_reference_history.py` generates Tasks1–25 once and continues a
tested assistant on Tasks26–50. It uses independent recent2048/older2048 pools,
cap8192 and deferred DS/Kimi judging. Each command handles one user/model pair;
repeat over the intended user inventory. Reference conditions are
`qwen4_max`/`qwen4-max`, `kimi_k3_1_pro`/`dashscope.kimi-k3.1-pro`, and
`glm_5_3`/`dashscope.glm-5.3`. Configure their authorized provider routes in the
external API file. Omitting `--live` performs a read-only, zero-call preflight.

```sh
"$CORE_PY" -B scripts/run_reference_history.py prefix --reference-id "$REFERENCE_ID" --reference-model "$REFERENCE_MODEL" --persona-id "$PERSONA_ID" --output-root "$REFERENCE_ROOT" --run-id "$REFERENCE_RUN" --api-config "$API_CONFIG" --live
"$CORE_PY" -B scripts/run_reference_history.py continue --reference-id "$REFERENCE_ID" --reference-dir "$REFERENCE_ROOT/$REFERENCE_RUN" --tested-agent-model "$TESTED_MODEL" --persona-id "$PERSONA_ID" --output-root "$TARGET_ROOT" --run-id "$TARGET_RUN" --api-config "$API_CONFIG" --live
"$CORE_PY" -B scripts/run_posthoc.py --root "$TARGET_ROOT" --api-config "$API_CONFIG"
```

Set the variables to distinct new output directories and safe run names.
Prefix defaults to task-end25 and continuation to task-end50. `--task-end`
can bound a first run within the phase; `--resume` extends the ordered horizon
without replaying completed tasks. A reference seal is created only after all
25 complete natural interactions and matching memory/embedding artifacts exist.
Failed but completed reference interactions remain memory. Target files contain
only Tasks26–50; reference evaluations are never imported into target memory or
rejudged. Data, source-file hashes, models and execution-code provenance are
checked on reuse/resume. Existing private prefixes need explicit schema
conversion and validation; this entry point does not silently import them.

### Lifelong and Scaling

Read [API configuration in the main README](../README.md#api-configuration)
before choosing Lifelong/Scaling role models and routes.

Set `CORE_PY=.venv/bin/python`, `MODEL_SLUG` to a key of `PAPER_MODELS` in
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
"$CORE_PY" -B scripts/run_lifelong_phase1_campaign.py --profile paper --phase-root "$PHASE" --model "$MODEL_SLUG" --api-config "$API_CONFIG" --run-only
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
profile model identities. The paper profile uses `gemini_3_6_flash` →
`gemini-3.6-flash`, DS as simulator, recent2048/older2048 independent pools and
tested-agent cap8192. The unchanged legacy `gemini_3_flash` binding remains
`gemini-3-flash-preview`; it must not be relabeled in an existing root.
The current K=2 producer inherits the source evaluator,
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

The initializer requires the explicit `--preflight` file produced by
`prepare_population_k2_scaling.py`, and the audit script should receive the
same `--experiment-root`. Keep the intermediate sources and output roots
distinct; do not reuse an existing protocol/root after a configuration change.

## Frozen settings and evidence

The legacy core campaign defaults are unchanged. Select `--profile paper` for
the published paper model axis and independent-memory configuration:

| Role or boundary | Completion cap | Timeout | Transport retries |
| --- | ---: | ---: | ---: |
| Tested agent (paper / legacy) | 8192 / 4096 tokens | 240 s | 1 |
| User simulator | 2048 tokens | 90 s | 3 |
| Campaign evaluator | 32768 tokens | 180 s | 2 |
| Separate post-hoc evaluator | 32768 tokens | 180 s | 3 |
| Transcript embedding | configured model | 90 s | 4 |

All campaign role temperatures are **0.0**. Completion caps include provider
hidden reasoning where applicable; they are not memory allowances. The paper
simulator is `dashscope.deepseek-v4.1-flash-1017`; the legacy simulator remains
`gpt-4o-mini`. Native routing has its **own retained caps and retries** (including the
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

The legacy core NaiveRAG profile uses **`memory_vs_naiverag_fair_v3`** with a shared
**2048-token** visible allowance. The paper profile uses independent **2048
recent + 2048 older** pools (`naiverag_independent_recent_older_v4`). Both use
Q-short (request plus latest target-user utterance) for self retrieval.
Native self memory uses **2048 tokens of
recent transcript plus an independent 2048-token older/native pool** (up to 4096
self-memory tokens). Native candidate-pool size is **50**. Peer examples have an
independent **2048 tokens per selected source user**; K=2 can therefore add up
to 4096 peer memory tokens, separate from self memory. Self chronology, source
filtering, query schedules, packing, and non-authority are specified in the
[peer-memory contract](scaling_peer_memory_contract.md). Opt-in independent
recent/older NaiveRAG budgets require a fresh protocol/root. Revised native
simulator continuity also uses independent recent2048/older2048 pools and a new
resume binding; historical shared-pool sources cannot be silently reused under
that protocol. These code changes do not rewrite historical results.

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
each option. 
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
