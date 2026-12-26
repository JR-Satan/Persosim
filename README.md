# PersoSim

PersoSim evaluates personalized assistants using reference histories, sequential
Lifelong interactions, and Scaling K=2 with experience from two other users.
It includes core runners and native Mem0, A-Mem, StructMem, and LightMem integrations.

## Contents

- `src/personsim_eval/`: interaction, memory, and evaluation code.
- `scripts/`: campaigns, post-hoc judging, source filtering, and aggregation.
- `memory_agent/`: native adapters and their vendor source.
- `configs/llm/`: role-based API configuration template.
- `data/`: benchmark inputs and integrity manifest.
- `requirements/`: dependency pins and public-model specifications.

## Data

| Files | Contents |
| --- | --- |
| `20user_lifeline.json`, `20user_eval.json` | 20 users × 50 tasks |
| `100user_lifeline.json`, `100user_eval.json` | 100 users × 50 tasks |
| `persona_instances_5x20.jsonl` | 100 persona instances in five families |

Inputs are bundled under `data/`. [input-manifest.json](data/input-manifest.json)
records their sizes and SHA-256 hashes.

## Installation

Use Python 3.10+ for the core and Linux/Python 3.11 for native integrations.
Run from the repository root; keep configuration, outputs, and caches in a
separate work directory.

```sh
PERSOSIM_WORK="$HOME/persosim-work"
export PERSOSIM_DATA_DIR="$PWD/data"
export PERSOSIM_LLM_CONFIG_DIR="$PERSOSIM_WORK/config"
export PERSOSIM_OUTPUT_ROOT="$PERSOSIM_WORK/outputs"
export PERSOSIM_NATIVE_OUTPUT_ROOT="$PERSOSIM_WORK/native-outputs"
export PERSOSIM_TOKENIZER_CACHE="$PERSOSIM_WORK/tokenizer"
export PERSOSIM_MODEL_CACHE="$PERSOSIM_WORK/models"
python3 -B setup_runtime.py --install-core --skip-check
python3 -B setup_runtime.py --prepare-tokenizer
python3 -B setup_runtime.py --check-only --inputs "$PERSOSIM_DATA_DIR"
CORE_PY=.venv/bin/python
```

An existing environment can install the pinned core with
`python -m pip install -r requirements/core-lock.txt -e .`.

## API configuration

Copy [api.example.md](configs/llm/api.example.md) to
`$PERSOSIM_LLM_CONFIG_DIR/api.md`, then set the key and base-URL environment
variables named in each section.

| Role | API key environment variable |
| --- | --- |
| Tested assistant | `PERSONSIM_AGENT_API_KEY` |
| User simulator | `PERSONSIM_SIMULATOR_API_KEY` |
| Primary and secondary evaluators | `PERSONSIM_JUDGE_API_KEY` |
| Transcript embedding | `PERSONSIM_EMBEDDING_API_KEY` |
| Native memory updates | `PERSONSIM_MEMORY_API_KEY` |

```sh
mkdir -p "$PERSOSIM_LLM_CONFIG_DIR"
cp configs/llm/api.example.md "$PERSOSIM_LLM_CONFIG_DIR/api.md"
chmod 600 "$PERSOSIM_LLM_CONFIG_DIR/api.md"
API_CONFIG="$PERSOSIM_LLM_CONFIG_DIR/api.md"
```

LLM models are selected by runner options. The native memory-update model is
configured by each adapter; its API section selects credentials only.

## Running experiments

The following pipeline runs Lifelong, judges its interactions, and uses passing
interactions as the source bank for Scaling. Set `MODEL_SLUG` to a model in
[PAPER_MODELS](src/personsim_eval/phase1_campaign.py). These commands call the
configured model APIs.

```sh
MODEL_SLUG=deepseek_v4_flash
PHASE="$PERSOSIM_OUTPUT_ROOT/lifelong"
SOURCE="$PERSOSIM_OUTPUT_ROOT/qualified-source/$MODEL_SLUG"
PREFLIGHT="$PERSOSIM_OUTPUT_ROOT/scaling-preflight/$MODEL_SLUG-k2.json"
SCALING="$PERSOSIM_OUTPUT_ROOT/scaling/$MODEL_SLUG-k2"
"$CORE_PY" -B scripts/run_lifelong_phase1_campaign.py --profile paper --phase-root "$PHASE" --model "$MODEL_SLUG" --api-config "$API_CONFIG" --run-only
"$CORE_PY" -B scripts/run_posthoc.py --root "$PHASE/models/$MODEL_SLUG" --api-config "$API_CONFIG"
"$CORE_PY" -B scripts/build_model_artifacts.py --model-dir "$PHASE/models/$MODEL_SLUG"
"$CORE_PY" -B scripts/filter_scaling_source.py --source-model-dir "$PHASE/models/$MODEL_SLUG" --output-root "$SOURCE" --filter evaluator-pass
"$CORE_PY" -B scripts/prepare_population_k2_scaling.py --model-dir "$SOURCE" --source-protocol "$PHASE/formal_protocol.json" --output "$PREFLIGHT"
"$CORE_PY" -B scripts/initialize_scaling_k_workspace.py --preflight "$PREFLIGHT" --experiment-root "$SCALING"
"$CORE_PY" -B scripts/run_scaling_k_campaign.py --experiment-root "$SCALING" --api-config "$API_CONFIG" --user-simulator-model dashscope.deepseek-v4.1-flash-1017 --recent-token-budget 2048 --tested-agent-max-output-tokens 8192 --run-only
"$CORE_PY" -B scripts/run_posthoc.py --root "$SCALING/conditions" --api-config "$API_CONFIG"
"$CORE_PY" -B scripts/run_scaling_k_campaign.py --experiment-root "$SCALING" --api-config "$API_CONFIG" --user-simulator-model dashscope.deepseek-v4.1-flash-1017 --recent-token-budget 2048 --tested-agent-max-output-tokens 8192
```

Use new output directories when changing inputs or models. Keep settings and
source banks fixed on resume. The last Scaling command aggregates judged
results; completion requires a current judgment for every expected task.

[run_reference_history.py](scripts/run_reference_history.py) provides `prefix`
and `continue` commands for reference-history experiments; use each command's
`--help` for its required arguments.

Native setup: [Mem0](memory_agent/mem0/README.md),
[A-Mem](memory_agent/a_mem/README.md),
[StructMem](memory_agent/structmem/README.md), and
[LightMem](memory_agent/lightmem/README.md). Native Scaling requires a frozen,
qualified population pool and the preflight produced by
[prepare_scaling_k2.py](memory_agent/integration/scripts/prepare_scaling_k2.py);
pass it to the native runner with `--scaling-preflight`.

## License and citation

PersoSim code and bundled inputs use the [MIT license](LICENSE).
Vendor code, installed dependencies, and downloaded models retain their own
licenses. Native source is locally adapted from the linked upstream projects.
The tiktoken adaptation retains its [MIT notice](licenses/tiktoken-LICENSE.txt).
Citation metadata is in [CITATION.cff](CITATION.cff).
