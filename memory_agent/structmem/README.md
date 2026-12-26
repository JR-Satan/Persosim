# StructMem

StructMem stores event entries and supplementary summaries over locally adapted
[LightMem](https://github.com/zjunlp/LightMem) source in `vendor/LightMem/`.
It uses `gpt-4o-mini` memory updates, local `all-MiniLM-L6-v2` embeddings,
and LLMLingua compression.

After [core and tokenizer setup](../../README.md#installation), prepare the
Linux/Python 3.11 environment from the repository root:

```sh
python3 -B setup_runtime.py --native structmem --install-native --native-python python3.11 --skip-check
python3 -B setup_runtime.py --native structmem --prepare-models --skip-check
python3 -B setup_runtime.py --native structmem --check-only
```

Setup uses [structmem.txt](../../requirements/structmem.txt).
Configure memory updates in `[memory_agent]`.
Use [run_condition.py](../integration/scripts/run_condition.py) for Lifelong
and Scaling; `--help` lists its arguments.

The vendor source retains its [MIT license](vendor/LightMem/LICENSE);
package metadata references that license file.
