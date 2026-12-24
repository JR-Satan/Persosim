# A-Mem native integration

PersoSim's A-Mem condition uses the retained local **agentic-memory** source in
`vendor/A-mem/`, with documented native reference
**`ceffb860f0712bbae97b184d440df62bc910ca8d`**. Native memory updates remain
**`gpt-4o-mini`**, with local **`all-MiniLM-L6-v2`** embeddings. Native notes and
associations are retrieved through A-Mem, not replaced with NaiveRAG transcripts.
The reference is declared metadata, not a byte-verified pristine upstream snapshot.

After core/tokenizer preparation in [EVAL_RUNTIME](../../docs/EVAL_RUNTIME.md),
use A-Mem's separate **Linux/Python 3.11** environment, from the checkout root:

```sh
python3 -B setup_runtime.py --native a_mem --install-native --native-python python3.11 --skip-check
python3 -B setup_runtime.py --native a_mem --prepare-models --skip-check
memory_agent/a_mem/.venv/bin/python -B -m pytest -q memory_agent/a_mem/tests
```

The bootstrap uses **`requirements/a_mem-linux-lock.txt`**, the retained CPU
Torch pin, and local vendor installation **without dependency resolution**.
Do not substitute `requirements/a_mem.txt`: it is a legacy remote-install recipe,
not the current lock. Package/model/tokenizer preparation can access download
services; offline contract tests make no live provider calls. Prefetch MiniLM
before using hub-offline mode; no model weights or environment are shipped here.

Optional loopback-only lifecycle smoke after preparation:

```sh
memory_agent/a_mem/.venv/bin/python -B memory_agent/integration/scripts/run_native_offline_chain.py --system a_mem --users 3 --tasks 6 --peer-k 1 --port 0 --output-root "$PERSOSIM_NATIVE_OUTPUT_ROOT/artificial-a-mem"
```

This uses a local scripted server and artificial inputs for installation checks.
The smoke uses K=1; formal K=2 additionally requires a validated
`--scaling-preflight`. Local wire pytest tests require `--allow-loopback`;
external networking remains blocked. Live runs need private routing for the native update model in addition
to tested-agent/simulator/judge routes, never credentials in CLI arguments.

Native state is per user/run/system and begins empty for Lifelong. The integration
serializes/checkpoints notes, retains task provenance and observed-transcript
audits, and rejects incompatible resume identities. Scaling freezes completed
source shards, gates all contributing task provenance on interaction success
and evaluator pass, reads other-user shards only, and starts fresh target state.
Same-task peer provenance is excluded before distinct-user K=2 selection.

Visible self memory uses **2048 recent-transcript tokens plus an independent
2048-token older/native pool**, with exact `o200k_base` accounting. Each selected
peer receives a separate 2048-token allowance. Native rankings,
update model, embedding identity, freeze checks, and ledger recovery are not
changed to make an installation/smoke test pass.

See [EVAL_RUNTIME](../../docs/EVAL_RUNTIME.md) and the
[peer-memory contract](../../docs/scaling_peer_memory_contract.md). The retained
[vendor MIT license](vendor/A-mem/LICENSE) and notices remain in force; the root
MIT license does not relicense vendors. See [THIRD_PARTY](../../docs/THIRD_PARTY.md)
for upstream-reference and local-snapshot boundaries.
