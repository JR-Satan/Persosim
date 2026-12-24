# PersoSim

PersoSim evaluates personalized assistants through **on-policy Lifelong**
interaction and **Scaling K=2** with experience from other users. This is the
**1.0.0 clean source checkout**: current core runners, four native memory
integrations, reviewed vendor source, five public MIT-licensed input files,
dependency pins, and reproducible runtime entry points. Citation metadata remains
anonymous for double-blind review.

The supported artifact is a **source checkout plus an editable installation**.
A core wheel is not a standalone native runtime: scripts, vendor trees, native
virtual environments, and public model resources are not installed by it.

## Included data and release boundary

`data/` contains exactly:

| File | Contents |
| --- | --- |
| `20user_lifeline.json`, `20user_eval.json` | 20 users × 50 ordered tasks |
| `100user_lifeline.json`, `100user_eval.json` | 100 users × 50 ordered tasks |
| `persona_instances_5x20.jsonl` | 100 persona instances in five families |

These five PersoSim-published inputs are **MIT licensed**, like the
PersoSim-owned code. `data/input-manifest.json` records their bytes and SHA-256;
the release guard independently rejects modified, missing, additional, or
unreviewed data files. No external URL or mutable branch is required to use them.

Private API configuration, provider responses, historical runs, native stores,
raw model conversations, downloaded models, virtual environments, and caches
are not shipped. Artificial smoke-test outputs are scripted contract checks,
not model-quality measurements. Vendor components and model resources retain
their own licenses.

## Directory structure

```text
Persosim/
├── README.md                  Overview, API configuration and quick start
├── pyproject.toml             Core package metadata and runtime dependencies
├── requirements-runtime.txt   Shared runtime installation requirements
├── setup_runtime.py           Core/native setup, resources and input checks
├── src/personsim_eval/        Lifelong runner, post-hoc judging and Scaling
├── scripts/                   Campaign, filtering, preflight and export entry points
├── memory_agent/
│   ├── integration/           Four native adapters, dual writes, pools and runners
│   ├── mem0/                  Mem0 integration notes; package installed separately
│   ├── a_mem/vendor/A-mem/    Retained A-Mem source and license
│   ├── structmem/vendor/      StructMem backend source and license
│   └── lightmem/vendor/       LightMem backend source and license
├── configs/llm/               Secret-free API configuration template
├── data/                      Five benchmark payloads and their integrity manifest
├── requirements/              Core/native dependency pins and local-model metadata
├── docs/                      Runtime protocol, data schema and release guidance
├── examples/                  Optional artificial input generator
├── MANIFEST.in                Reviewed source-release allowlist
├── .env.example               Secret-free location/environment template
├── LICENSE                    Project MIT license
└── CITATION.cff               Anonymous citation metadata
```

Project tests, test helpers, CI workflows, private API files and actual run
outputs are not distributed. Native environments, tokenizers and downloaded
models are prepared separately; place caches and run products outside the
checkout.

## Current experiment

1. **Lifelong:** each user starts with an empty, isolated memory store and runs
   tasks sequentially. Memory comes from that user's actual earlier interactions;
   evaluator answers are not memory.
2. **Post-hoc:** judge frozen interactions separately. The campaign default is
   two independent first votes plus one primary tie-break when needed (`2plus1`),
   with temperature **0.0**. Unresolved/invalid judgments remain unknown.
3. **Explicit source filter:** after Lifelong judging and before Scaling, run
   `scripts/filter_scaling_source.py`. The default `evaluator-pass` choice admits
   only successful interactions with current `pass=true`. `--filter none` is an
   explicitly different unfiltered experiment; its identity and source hashes
   are frozen downstream.
4. **Scaling, K=2:** every target starts fresh, reads the selected immutable
   source bank, and receives examples from **two distinct non-target users**.
   Same-task peer provenance is excluded and peer examples are non-authoritative.
5. **Final aggregation:** Scaling is complete only when every expected baseline
   and condition task has a current boolean judgment. Missing or unresolved
   judgments cannot produce a `complete` workspace.

Core NaiveRAG retains a shared **2048-token** self-memory default. Native self
memory uses **2048 recent-transcript tokens plus an independent 2048-token
older/native pool**. Each selected peer has a separate **2048-token** allowance.
All visible budgets use exact tokenization. Models, vote policy, budgets, prompts,
data bindings, source filters, and source-pool hashes must stay frozen on resume.

## Locations and private configuration

Bundled inputs are used by default. Custom authorized inputs remain external;
generated artificial inputs must also stay outside the checkout. Outputs,
private configuration, and caches use independent locations:

| Environment variable | Location |
| --- | --- |
| `PERSOSIM_DATA_DIR` | Bundled `data/` or an external input directory |
| `PERSOSIM_LLM_CONFIG_DIR` | Private configuration directory |
| `PERSOSIM_OUTPUT_ROOT` | Core run artifacts and `scaling-preflight/` |
| `PERSOSIM_NATIVE_OUTPUT_ROOT` | Native run artifacts |
| `PERSOSIM_TOKENIZER_CACHE` | Verified public tokenizer cache |
| `PERSOSIM_MODEL_CACHE` | Public native embedding/compression resources |

Use the [configuration template](configs/llm/api.example.md) and the brief
[API configuration](#api-configuration) instructions below. Keep credentials in
named environment variables or protected files outside the checkout, never in
command arguments. Real-data runs must use explicitly authorized provider routes.

The [field dictionary](docs/DATA_SCHEMA.md) documents runtime, evaluator,
persona, state, and output fields. [Data licensing](docs/DATA_LICENSE.md) covers
the five bundled inputs and the separate boundary for custom external data.

## API configuration

Copy [api.example.md](configs/llm/api.example.md) to a protected external
directory, set its permissions to `0600`, populate the named `*_env` bindings,
and pass the file with `--api-config`. Set complete key/base-URL pairs for each
service; a chat model is not an embedding model.

| Stage | Models and configuration |
| --- | --- |
| **Lifelong** | Configure the tested agent, User Simulator, primary/secondary Evaluator, and transcript embedding. Core `--model` selects a tested-model slug; native runners use `--agent-model`. Select the other LLM roles with `--user-simulator-model`, `--evaluator-model`, and `--secondary-evaluator-model`. The default vote policy is `--evaluation-strategy 2plus1`, with temperature `0.0`. |
| **Scaling** | Preserve the Lifelong model, judge policy, embedding and native memory-update identities. Core K=2 inherits the explicit source protocol and filtered bank; native K=2 requires the qualified pool and `--scaling-preflight`. Repeat the same native role-model options when preparing preflight and running Scaling. Post-hoc reads frozen run configs, not new judge-model options. Use a new root/pool/preflight if the configuration changes. |

| API-file section | Purpose |
| --- | --- |
| `[chatanywhere_pool]` | Tested-agent relay; core requires `key_01`–`key_05`, while a native run uses its selected `--relay-slot`. The section name does not restrict the provider. |
| `[deepseek]` | Both Evaluator routes and the supported core DeepSeek simulator choices. Core's default `gpt-4o-mini` simulator uses the relay; `[user_simulator]` is a native-only route override. |
| `[embedding]` | Dedicated transcript embedding key/base URL; retain `text-embedding-3-small` for the formal core pipeline. |
| `[memory_agent]` | Native memory-update route. Stock Mem0 uses this route for both its update LLM and native embedding; separating those services requires an explicitly configured custom client. |

Native role defaults are `dashscope.deepseek-v4.1-flash-1017` for the tested
agent, simulator and primary judge, and `dashscope.kimi-k3.1-pro` for the
secondary judge. Native **memory-update** models are separate: the retained
adapters use `gpt-4o-mini`. Role CLI options and `[memory_agent]` routes do not
change an adapter's `llm_model`; a custom model must match adapter construction
and the frozen population manifest. A-Mem/StructMem/LightMem native embeddings
use prepared local MiniLM models rather than an embedding API.

There is no universal `reasoning_effort` API-file setting in this checkout.
Custom request options must be applied by the actual core and vendor clients.
See [EVAL_RUNTIME](docs/EVAL_RUNTIME.md) for the staged commands.

## Installation and checks

Use Python **3.10 or later** for the core; **Linux/Python 3.11** is the supported
native preparation profile. Run commands from the checkout root. Preparation is
explicit: `--install-core`, `--prepare-tokenizer`, and `--prepare-models` may
access package/public download services, but never call a live model provider.
With no preparation flags, bootstrap is a read-only check.

```sh
WORK=$(mktemp -d)
export PERSOSIM_DATA_DIR="$PWD/data"
export PERSOSIM_LLM_CONFIG_DIR="$WORK/private-config"
export PERSOSIM_OUTPUT_ROOT="$WORK/outputs"
export PERSOSIM_NATIVE_OUTPUT_ROOT="$WORK/native-outputs"
export PERSOSIM_TOKENIZER_CACHE="$WORK/tokenizer"
export PERSOSIM_MODEL_CACHE="$WORK/models"
python3 -B setup_runtime.py --install-core --skip-check
python3 -B setup_runtime.py --prepare-tokenizer
python3 -B setup_runtime.py --check-only --inputs "$PERSOSIM_DATA_DIR"
.venv/bin/python -B scripts/run_offline_chain.py --output-root "$PERSOSIM_OUTPUT_ROOT/core-chain"
```

For an existing environment, use
`python -m pip install -r requirements/core-lock.txt -e .` for the pinned core
profile. `python -m pip install -e .` uses the broader lower-bound runtime
requirements. `setup_runtime.py --check-only` performs no pip, downloads or
cache creation. `--core-venv` selects another prepared environment. The public
runtime does not install or require our project test suite.

Tokenizer preparation provisions both public tables:

- `o200k_base` for exact visible-memory budgets;
- `cl100k_base`, required implicitly by LLMLingua in StructMem/LightMem.

On restricted networks, supply them explicitly:

```sh
python3 -B setup_runtime.py --prepare-tokenizer --tokenizer-file /external/o200k_base.tiktoken --cl100k-tokenizer-file /external/cl100k_base.tiktoken
```

The optional offline pipeline uses scripted responses and no provider key;
its scores verify runtime wiring, not model quality. Native runtime environments
and resource preparation are documented in [EVAL_RUNTIME](docs/EVAL_RUNTIME.md).
Public model revisions and required files are fixed in
`requirements/model-resources.json`.

To generate separate artificial inputs instead of using the bundled data:

```sh
export PERSOSIM_DATA_DIR="$WORK/artificial-inputs"
python3 -B examples/generate_synthetic_data.py --output-dir "$PERSOSIM_DATA_DIR"
python3 -B setup_runtime.py --check-only --inputs "$PERSOSIM_DATA_DIR"
```

## Staged execution

Use the staged commands in [EVAL_RUNTIME](docs/EVAL_RUNTIME.md):

- core: Lifelong → post-hoc → model artifacts → **filter_scaling_source.py** →
  K=2 preflight/workspace → Scaling → post-hoc → strict final aggregation;
- native: Lifelong → post-hoc → frozen population/qualification → native K=2
  preflight → Scaling with **`--scaling-preflight`** → post-hoc with the same
  preflight and qualified pool.

Formal native K=2 construction requires a valid preflight and rejects pool,
model, route, evaluation, target, or hash drift before opening a backend.
Post-hoc judging and native summaries revalidate the actual frozen preflight
and qualified pool rather than trusting metadata hashes. K=1 is reserved for
small non-formal smoke chains. A successful interaction phase alone never
establishes final completion.

Additional references:

- [Scaling peer-memory contract](docs/scaling_peer_memory_contract.md)
- [Experiment and execution map](docs/REPRODUCIBILITY.md)
- [Clean-version boundary](docs/CLEAN_VERSION.md)
- [Verification commands and scope](docs/VERIFICATION.md)
- [Adversarial findings and repairs](docs/REPAIR_STATUS.md)
- [Third-party provenance](docs/THIRD_PARTY.md)
- Native systems: [Mem0](memory_agent/mem0/README.md),
  [A-Mem](memory_agent/a_mem/README.md),
  [StructMem](memory_agent/structmem/README.md),
  [LightMem](memory_agent/lightmem/README.md)

## Release and citation

Run the full-directory guard before sharing code, then export to a new external file:

```sh
python3 -I -B scripts/check_release.py
python3 -I -B scripts/export_release.py --output /external/persosim-clean-source.tar.gz
```

The archive includes a per-file SHA-256 manifest and excludes Git metadata. See
the [source-release checklist](docs/RELEASE_CHECKLIST.md).

PersoSim-owned code and the five bundled inputs retain the root
[MIT license](LICENSE). Vendor components retain their own licenses. The local
LightMem license-metadata correction and provenance limits are documented in
[THIRD_PARTY](docs/THIRD_PARTY.md). Citation metadata is in
[CITATION.cff](CITATION.cff) and intentionally identifies only
**PersoSim contributors** for double-blind review.
