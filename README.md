# PersoSim

PersoSim is a compact runtime for evaluating memory-augmented personal
assistants on ordered, on-policy user lifelines. This public repository starts
with deliberately comparable memory paths:

- `naive_rag` — the reference baseline: the latest completed task transcript
  plus one semantically retrieved older transcript.
- `mem0` — an optional integration of [Mem0](https://github.com/mem0ai/mem0)
  through the same adapter contract; no Mem0 source is vendored here.
- `lightmem` — a dependency-free flat semantic memory implementation with one
  compressed record per completed task.
- `structmem` — a dependency-free topical-memory implementation that retrieves
  deterministic summaries of semantically grouped task records.
- `a_mem` — a dependency-free associative-memory implementation that combines
  semantic similarity, lexical overlap, and task-note graph links.

The public `lightmem`, `structmem`, and `a_mem` implementations are clean,
reproducible adapters designed for this benchmark; they do not vendor or claim
to reproduce the respective upstream projects' implementation details.

The repository includes released 20-persona and 100-persona Lifelong
aggregates, each with 50 tasks per persona, plus
`persona_instances_5x20.jsonl` metadata (100 instances, five balanced
families).

## Design constraints

- A persona has one sequential, on-policy trajectory per condition.
- Every memory backend is isolated to one persona and must emit source-task
  provenance for every retrieval candidate.
- The runner rejects cross-user candidates before the Tested Agent sees them.
- The Evaluator is post-hoc; its output is never inserted into memory.
- Every condition has the same per-stage native retrieval limit (2) and the
  same 2,048-token cap applied after retrieval.
- Scaling keeps the target's self memory fresh and separate from a read-only,
  same-system peer pool. Peer records are procedural examples, never facts
  about the target persona.

## Installation

Python 3.10 or newer is required.

```bash
git clone <YOUR_REPOSITORY_URL> persosim
cd persosim
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
```

The three dependency-free adapters require no extra installation. For Mem0
support, install the optional dependency:

```bash
pip install -e '.[mem0,dev]'
```

## Configure providers

Copy the template locally and fill one OpenAI-compatible API route. The copied
file is ignored by Git.

```bash
cp configs/api.example.md configs/api.md
chmod 600 configs/api.md
```

`[global]` contains the single `base_url` and `api_key` shared by default. The
role sections select models and generation settings:

| Role | Purpose |
|---|---|
| `tested_agent` | Model being compared |
| `user_simulator` | Generates the two natural user turns per task |
| `evaluator` | Produces a strict post-hoc JSON verdict |
| `embedding` | Indexes and queries NaiveRAG transcripts |

`memory` is used only by adapters such as Mem0 and also inherits `[global]` by
default.

If one role needs another provider, add `base_url` and `api_key` only to that
role's section. Never commit `api.md`, `.env`, output folders, or provider
response logs.

## Run NaiveRAG

This runs three tasks for `cap_002`. It creates a fresh run root and refuses to
overwrite an existing one.

```bash
python scripts/run_lifelong.py \
  --run-id demo-naiverag-001 \
  --persona-id cap_002 \
  --task-limit 3 \
  --memory-system naive_rag \
  --tested-agent-model deepseek-v4-flash \
  --user-simulator-model gpt-4o-mini \
  --evaluator-model deepseek-v4-pro \
  --embedding-model text-embedding-3-small
```

To run another memory system, change only this argument in the command above:

```bash
--memory-system lightmem  # or: structmem, a_mem, mem0
```

## Run Mem0

Mem0 is optional and uses the same task stream, role settings, output schema,
and visible-memory budget.

```bash
pip install -e '.[mem0]'

python scripts/run_lifelong.py \
  --run-id demo-mem0-001 \
  --persona-id cap_002 \
  --memory-system mem0 \
  --task-limit 3 \
  --tested-agent-model deepseek-v4-flash \
  --user-simulator-model gpt-4o-mini \
  --evaluator-model deepseek-v4-pro \
  --embedding-model text-embedding-3-small
```

## Run the 100-user release

The 100-user release uses the same runtime and role settings as the 20-user
release. Pass `data/100user_lifeline.json`; its paired
`data/100user_eval.json` is selected automatically. Each `run_lifelong.py`
invocation runs exactly one persona's ordered 50-task trajectory.

For example, run all 50 tasks for one 100-user persona:

```bash
python scripts/run_lifelong.py \
  --data data/100user_lifeline.json \
  --run-id release100-cap-002 \
  --persona-id cap_002 \
  --memory-system naive_rag \
  --tested-agent-model deepseek-v4-flash \
  --user-simulator-model gpt-4o-mini \
  --evaluator-model deepseek-v4-pro \
  --embedding-model text-embedding-3-small
```

To run one model over all 100 personas, use the model-axis launcher without
`--persona-id`. It schedules one independent sequential trajectory per
persona; it does not share memory, transcripts, or outputs across users.

```bash
python scripts/run_model_axis.py \
  --data data/100user_lifeline.json \
  --run-id release100-naiverag \
  --model deepseek-v4-flash \
  --memory-system naive_rag \
  --user-simulator-model gpt-4o-mini \
  --evaluator-model deepseek-v4-pro \
  --embedding-model text-embedding-3-small
```

Use `--persona-id <ID>` one or more times with `run_model_axis.py` to run a
specified subset.

## Build an Evaluator-pass Scaling pool

Scaling never reads raw Lifelong output directly. First complete a Lifelong
population run for **one** memory system, then freeze a pool that admits only
tasks whose post-hoc Evaluator verdict is `pass: true`. The builder records the
source-artifact hashes and refuses to overwrite an existing pool.

For example, create a 20-user LightMem Lifelong population and its qualified
pool:

```bash
python scripts/run_model_axis.py \
  --data data/20user_lifeline.json \
  --output-root outputs/lifelong \
  --run-id 20user-lightmem \
  --model deepseek-v4-flash \
  --memory-system lightmem \
  --user-simulator-model gpt-4o-mini \
  --evaluator-model deepseek-v4-pro \
  --embedding-model text-embedding-3-small

python scripts/build_experience_pool.py \
  --lifelong-root outputs/lifelong/deepseek_v4_flash/lightmem/20user-lightmem \
  --output outputs/pools/lightmem-20user-evaluator-pass.json
```

Use the analogous `100user_lifeline.json` command for a 100-user pool. A pool
is bound to its memory-system name; it cannot be used with another system.

## Run Scaling K=2

Scaling starts a new empty self-memory store for every target persona. At each
of the two user-message stages it retrieves at most two distinct, non-target
peer examples from the frozen Evaluator-pass pool, combines them with the
target's own retrieved memory, and applies the same 2,048-token visible-memory
cap used by Lifelong. Omit `--persona-id` to run all personas sequentially.

```bash
python scripts/run_scaling.py \
  --data data/20user_lifeline.json \
  --run-id 20user-lightmem-k2 \
  --peer-pool outputs/pools/lightmem-20user-evaluator-pass.json \
  --persona-id cap_002 \
  --peer-k 2 \
  --memory-system lightmem \
  --tested-agent-model deepseek-v4-flash \
  --user-simulator-model gpt-4o-mini \
  --evaluator-model deepseek-v4-pro \
  --embedding-model text-embedding-3-small
```

The runner rejects a mismatched pool/system, a pool containing non-passing
records, an existing output root, or a pool that cannot provide two distinct
non-target personas. Scaling outputs retain peer source IDs for audit while the
peer pool itself remains read-only.

## Add another memory system

Implement `MemoryBackend` in `src/memory.py`:

```python
class MyMemory:
    system_name = "my_memory"

    def write_task(self, write: MemoryWrite) -> None: ...
    def retrieve(self, query: str, limit: int) -> list[MemoryCandidate]: ...
    def close(self) -> None: ...
```

## Data release and license

The code is MIT licensed. 