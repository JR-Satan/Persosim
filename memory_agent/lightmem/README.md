# LightMem native integration

LightMem is PersoSim's **fact-entry** native condition over the retained
LightMemory source in `vendor/LightMem/`; it does not enable StructMem's
supplementary-summary store. Its documented backend identity is
**`13a45e942d1b03517d863f78b0ab730f4547d6a1`**, native update model
**`gpt-4o-mini`**, and local embedding model
**`sentence-transformers/all-MiniLM-L6-v2`**. Native compression/topic segmentation
and retrieval remain the retained LightMemory implementation, not NaiveRAG.

After core/tokenizer preparation in [EVAL_RUNTIME](../../docs/EVAL_RUNTIME.md),
prepare the separate **Linux/Python 3.11** environment from the checkout root:

```sh
python3 -B setup_runtime.py --native lightmem --install-native --native-python python3.11 --skip-check
python3 -B setup_runtime.py --native lightmem --prepare-models --skip-check
memory_agent/lightmem/.venv/bin/python -B -m pytest -q memory_agent/lightmem/tests
```

`requirements/lightmem.txt` plus the retained bootstrap CPU Torch pin are the
supported native dependencies. Native preparation checks Linux/Python 3.11
compatibility without upgrading pins. Explicit package/tokenizer/MiniLM/LLMLingua
downloads are separate from live provider calls. Prefetch model resources before hub-offline mode; the clean source does
not ship weights/caches or silently replace missing resources.

Optional loopback-only lifecycle smoke after preparation:

```sh
memory_agent/lightmem/.venv/bin/python -B memory_agent/integration/scripts/run_native_offline_chain.py --system lightmem --users 3 --tasks 6 --peer-k 1 --port 0 --output-root "$PERSOSIM_NATIVE_OUTPUT_ROOT/artificial-lightmem"
```

The local scripted server and artificial inputs test installation plumbing.
The smoke uses K=1; formal K=2 additionally requires a validated
`--scaling-preflight`. Loopback wire pytest tests require `--allow-loopback`;
external networking remains blocked. Live runs require a private native update route in
addition to the tested-agent/simulator/evaluator routes; do not publish keys or
private endpoint values.

The local integration checks extraction coverage, retains observed interaction
provenance/checkpoints, and suppresses content-producing native logs. The reserved
GraphMem pass-body and logging/bug repairs are **local snapshot changes**, not a
verified pristine upstream version. Native state is per user/run/system and starts
empty for Lifelong. In Scaling, other-user source shards stay immutable/read-only;
only interaction-success **and** evaluator-pass source tasks qualify, with **all**
contributors required for an aggregate candidate. Exclude same-task provenance
before distinct-user K=2 selection and start a fresh target store.

Self memory uses **2048 recent-transcript tokens plus an independent 2048-token
older/native pool**, with exact `o200k_base` accounting. Every selected peer
receives its own 2048-token allowance. Preserve native rankings,
models, freeze checks, task ledgers, and compatible recovery state.

**Local license metadata correction:** `pyproject.toml` now references this copy's
[LICENSE](vendor/LightMem/LICENSE), whose MIT text and copyright are unchanged.
The historical Apache-2.0 metadata discrepancy remains documented; this correction
does not assert verified upstream ancestry or relicense vendor code under the root
license. See [THIRD_PARTY](../../docs/THIRD_PARTY.md),
[EVAL_RUNTIME](../../docs/EVAL_RUNTIME.md), and the
[peer-memory contract](../../docs/scaling_peer_memory_contract.md).
