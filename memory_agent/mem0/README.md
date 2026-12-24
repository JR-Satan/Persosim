# Mem0 native integration

This is PersoSim's native Mem0 condition, not a replacement transcript-only RAG
implementation. It uses the installed **`mem0ai==2.0.12`** distribution, retains
**`gpt-4o-mini`** for native memory updates and **`text-embedding-3-small`** for
native embeddings, and stores per-user native state locally. These identities
are frozen in `integration.registry.SYSTEM_RELEASES`.

After core/tokenizer preparation in [EVAL_RUNTIME](../../docs/EVAL_RUNTIME.md),
prepare the separate **Linux/Python 3.11** environment from the checkout root:

```sh
python3 -B setup_runtime.py --native mem0 --install-native --native-python python3.11 --skip-check
memory_agent/mem0/.venv/bin/python -B -m pytest -q memory_agent/mem0/tests
```

`requirements/mem0.txt` is the active native pin set. Preparation may download
packages/the public tokenizer; no live model provider is needed for offline
tests. Real Mem0 embedding/update calls need a privately configured memory route,
which is separate from the tested-agent and evaluator routes. Do not place keys
or real endpoint values in commands or published artifacts.

Optional loopback-only native lifecycle smoke, after resources are prepared:

```sh
memory_agent/mem0/.venv/bin/python -B memory_agent/integration/scripts/run_native_offline_chain.py --system mem0 --users 3 --tasks 6 --peer-k 1 --port 0 --output-root "$PERSOSIM_NATIVE_OUTPUT_ROOT/artificial-mem0"
```

This starts a local scripted server, not a live provider. Its inputs and outcomes
are artificial installation checks. The smoke uses K=1; formal K=2 additionally
requires a validated `--scaling-preflight`. Local wire **pytest** tests require
`--allow-loopback`; that flag never permits external networking.

Each Lifelong user starts empty and writes only actual earlier interactions.
The local adapter checks task/user/run identity and rejects zero-memory writes;
when native extraction is empty it uses Mem0's supported raw-message fallback,
with observed transcript content only, never evaluator/gold data. Task ledgers,
checkpoints, and provenance must remain aligned on resume.

Scaling starts fresh target state and reads immutable other-user Lifelong shards.
Peer qualification requires interaction success **and** evaluator pass; current
task provenance is excluded before distinct-user K=2 selection. Self memory uses
**2048 recent-transcript tokens plus an independent 2048-token older/native
pool**; each selected peer has its own 2048-token allowance. Do not mutate a
frozen peer shard or reuse a different model's pool.

See [EVAL_RUNTIME](../../docs/EVAL_RUNTIME.md), the
[peer-memory contract](../../docs/scaling_peer_memory_contract.md), and
[third-party notices](../../docs/THIRD_PARTY.md). Mem0 is not vendored here; its
installed distribution retains its own licenses/notices, not the root MIT license.
