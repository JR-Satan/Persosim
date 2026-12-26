# A-Mem

PersoSim uses locally adapted [A-Mem](https://github.com/agiresearch/A-mem)
source in `vendor/A-mem/`, with `gpt-4o-mini` memory updates and local
`all-MiniLM-L6-v2` embeddings. Retrieval uses native notes and associations.

After [core and tokenizer setup](../../README.md#installation), prepare the
Linux/Python 3.11 environment from the repository root:

```sh
python3 -B setup_runtime.py --native a_mem --install-native --native-python python3.11 --skip-check
python3 -B setup_runtime.py --native a_mem --prepare-models --skip-check
python3 -B setup_runtime.py --native a_mem --check-only
```

Setup uses [a_mem-linux-lock.txt](../../requirements/a_mem-linux-lock.txt) and
the local vendor source. Configure memory updates in `[memory_agent]`.
Use [run_condition.py](../integration/scripts/run_condition.py) for Lifelong
and Scaling; `--help` lists its arguments.

The vendor source retains its [MIT license](vendor/A-mem/LICENSE).
