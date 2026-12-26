# Mem0

PersoSim uses [Mem0](https://github.com/mem0ai/mem0) through
`mem0ai==2.0.12`, with `gpt-4o-mini` memory updates and
`text-embedding-3-small` native embeddings.

After [core and tokenizer setup](../../README.md#installation), prepare the
Linux/Python 3.11 environment from the repository root:

```sh
python3 -B setup_runtime.py --native mem0 --install-native --native-python python3.11 --skip-check
python3 -B setup_runtime.py --native mem0 --check-only
```

Configure the memory-update API in `[memory_agent]` and transcript embedding
in `[embedding]`. Each user has an isolated native store.
Use [run_condition.py](../integration/scripts/run_condition.py) for Lifelong
and Scaling; `--help` lists its arguments.

Mem0 is installed separately and retains its distribution's licenses and notices.
