# Experiment and execution map

This map records the executable Lifelong and Scaling K=2 stages, their input
identities, and their completion artifacts. Artificial tests exercise contracts;
their scripted rates are not model-quality measurements.

## Input and software identities

| Resource | Binding |
| --- | --- |
| Runtime/evaluator inputs | Five bundled MIT-licensed files under `data/`; `input-manifest.json` records bytes/SHA-256 |
| Synthetic inputs | Separately generated external fixtures with `synthetic-manifest.json`; never mixed with the bundled inputs |
| Source checkout | Exported `SOURCE_MANIFEST.json` with source paths, sizes and SHA-256 |
| Core environment | Linux/Python 3.11 reproduction profile, `requirements/core-lock.txt`; lower bounds in pyproject describe broader source support |
| Native environments | Separate environments with `requirements/a_mem-linux-lock.txt`, `mem0.txt`, `structmem.txt`, `lightmem.txt`; CPU PyTorch 2.5.1 preparation |
| Local public models | `requirements/model-resources.json`: fixed commit revisions and required files |
| Exact tokenizers | Public `o200k_base` and `cl100k_base` tables, each checksum-verified during explicit preparation |
| Live services | Authorized private routes and requested model identifiers; credentials and private endpoints are never released in metadata |

The bundled data need no external URL or mutable branch reference. Custom
external inputs remain supported through `PERSOSIM_DATA_DIR` and an explicit
manifest, but are reviewed separately from the five hash-bound bundled files.

## Core model conditions

The frozen model identities are in `src/personsim_eval/phase1_campaign.py`:

| Condition slug | Tested model |
| --- | --- |
| `deepseek_v4_flash` | `dashscope.deepseek-v4.1-flash-1017` |
| `gpt_5_4_mini` | `gpt-5.4-mini` |
| `gemini_3_flash` | `gemini-3-flash-preview` |
| `claude_haiku_4_5` | `claude-haiku-4-5-20251001` |

Use the source constants as the authority. Selecting a subset changes scheduled
work, not the model identities. Native memory conditions are `mem0`, `a_mem`,
`structmem`, and `lightmem`; update/embedding identities are in
`memory_agent/integration/registry.py`.

## Stages and completion artifacts

Set private configuration, output, and resource paths. The exact live commands
are in [EVAL_RUNTIME](EVAL_RUNTIME.md).

| Stage | Entry point | Required completion evidence |
| --- | --- | --- |
| Input validation | `scripts/validate_aggregate_runtime.py`, `preflight_all_lifelines.py` | Strict identity/order/authority/dependency validation, zero model calls |
| Lifelong interaction | `run_lifelong_phase1_campaign.py --run-only` | Per-user interactions, frozen inputs and memory artifacts; 20×50 tasks per selected model |
| Lifelong judging | `run_posthoc.py` | Complete current judgments with matching input/judge-policy bindings |
| Model artifacts | `build_model_artifacts.py` | Complete model summary and memory bank/index |
| **Source filtering** | **`filter_scaling_source.py --filter evaluator-pass`** | A new source bank with explicit filter identity, source provenance and hashes; `--filter none` is a deliberately different unfiltered experiment |
| K=2 plan | `prepare_population_k2_scaling.py` | Preflight bound to source protocol, target population and selected source bank |
| Frozen workspace | `initialize_scaling_k_workspace.py`, `audit_scaling_k_workspace.py` | Source hashes, target isolation and workspace readiness |
| Scaling interaction | `run_scaling_k_campaign.py --run-only` | Fresh target memory, 20×50 interactions and frozen inputs |
| Scaling judging | `run_posthoc.py --root …/conditions` | A current boolean judgment for every selected target task |
| Native K=2 judging | `run_posthoc.py --root …/users --scaling-preflight … --pool-manifest …` | A current boolean judgment bound to the revalidated native K=2 preflight and qualified pool |
| Final Scaling aggregation | `run_scaling_k_campaign.py` without `--run-only` | Final overview/results and `status=complete`; rejected unless all required judgments are complete |

The source-filter choice is frozen in downstream metadata. It must not be
changed by reinterpreting an existing workspace; use a new output root for a new
filter or protocol. The artificial one-command chain invokes the same explicit
filter stage and records `offline=true`.

## Native K=2 constraint

Native execution uses its own qualified population and preflight, not the core
workspace format. `integration/scripts/prepare_scaling_k2.py` freezes the actual
model/route bindings, qualified-pool hash, full target/candidate inventory and
K=2. Every formal native K=2 condition receives that preflight through
`--scaling-preflight`; construction rejects missing, stale, or mismatched
bindings before opening a native backend. The preflight SHA-256 is part of the
run configuration and resume checks. Post-hoc judging and native summaries also
revalidate the actual preflight file and qualified pool rather than accepting a
hash string or run metadata alone. K=1 is reserved for small non-formal smoke
chains.

Native self memory has separate 2048-token recent and 2048-token older/native
pools. Peer examples retain an independent 2048-token allowance per selected
source user. Changing any of these values requires a new protocol/root.

## Checks and verification limits

CI has a core regression job using the pinned profile and explicit public
resource preparation; it needs no provider credentials. Default test collection
includes synthetic core/integration contracts and the complete artificial chain.
Heavyweight native backend tests and loopback smoke are separate opt-in layers.

For local checks, use a prepared core interpreter, external verified tokenizer
cache, and `python -B -m pytest -q`. `--check-only` does not install or download.
Native execution additionally needs its authorized private routes and local
resources. Raw outputs remain external and private. A successful process exit
without the required completion artifact does not establish completion.
