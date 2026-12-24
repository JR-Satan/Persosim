# StructMem native integration

StructMem is PersoSim's **event-entry plus supplementary-summary** condition over
the retained LightMemory source in `vendor/LightMem/`. It remains distinct from
LightMem's fact-only condition. Its documented backend identity is
**`13a45e942d1b03517d863f78b0ab730f4547d6a1`**, native update model
**`gpt-4o-mini`**, and local embedding model
**`sentence-transformers/all-MiniLM-L6-v2`**. Compression uses the retained
LLMLingua configuration; period-boundary consolidation is preserved.

After core/tokenizer preparation in [EVAL_RUNTIME](../../docs/EVAL_RUNTIME.md),
prepare the separate **Linux/Python 3.11** environment from the checkout root:

```sh
python3 -B setup_runtime.py --native structmem --install-native --native-python python3.11 --skip-check
python3 -B setup_runtime.py --native structmem --prepare-models --skip-check
memory_agent/structmem/.venv/bin/python -B -m pytest -q memory_agent/structmem/tests
```

Use `requirements/structmem.txt` and the bootstrap's retained CPU Torch pin,
not the vendor project's unrelated installation defaults. Native preparation
checks Linux/Python 3.11 compatibility without upgrading pins. Explicit
package/tokenizer/MiniLM/LLMLingua downloads are preparation, not live
model-provider calls. Prefetch before enabling hub
offline mode; missing resources must remain explicit.

Optional loopback-only native lifecycle smoke:

```sh
memory_agent/structmem/.venv/bin/python -B memory_agent/integration/scripts/run_native_offline_chain.py --system structmem --users 3 --tasks 6 --peer-k 1 --port 0 --output-root "$PERSOSIM_NATIVE_OUTPUT_ROOT/artificial-structmem"
```

It uses artificial inputs and a local scripted server for installation checks.
The smoke uses K=1; formal K=2 additionally requires a validated
`--scaling-preflight`. Loopback wire pytest tests require `--allow-loopback`;
that option never opens external providers. Keep live native-update routing private
and separate from tested-agent/evaluator credentials.

Local integration repairs include extraction-coverage checks, deterministic
missing-timestamp **metadata** repair (not memory text/vector replacement),
per-store backend topic/summary runtime-state isolation, and logging safeguards.
Both the reserved GraphMem pass-body and these local changes are **not pristine
upstream claims**. Do not remove them while retaining the same frozen run identity.

Lifelong starts empty per user/run and stores actual earlier interactions.
Scaling reads frozen other-user native shards, admits a summary only when **all**
contributing tasks have interaction success and evaluator pass, excludes the
current task before distinct-user K=2 selection, and starts fresh target state.
Self memory uses **2048 recent-transcript tokens plus an independent 2048-token
older/native pool**; each selected peer has its own 2048-token allowance. Frozen identities, checkpoints, and task ledgers
must agree before a resume; never mutate source shards for recovery.

**Local license metadata correction:** `pyproject.toml` now references this copy's
[LICENSE](vendor/LightMem/LICENSE), whose MIT text and copyright are unchanged.
The historical Apache-2.0 metadata discrepancy remains documented; this is not
an upstream ancestry or transitive-license audit. The root license does not
relicense vendor code. See
[THIRD_PARTY](../../docs/THIRD_PARTY.md), [EVAL_RUNTIME](../../docs/EVAL_RUNTIME.md),
and the [peer-memory contract](../../docs/scaling_peer_memory_contract.md).
