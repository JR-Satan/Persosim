# Third-party source, provenance, and licenses

PersoSim's root MIT license covers PersoSim-owned code and the five bundled
public benchmark input files; it **does not relicense vendors, installed
dependencies, tokenizer resources, or model weights**. Keep all vendor license
files and notices with their source. This document records what the checkout
declares and retains, not a legal resolution or an upstream byte-for-byte
verification.

## Retained components

| Component | Local source / native pin | Documented upstream reference |
| --- | --- | --- |
| Mem0 | Installed `mem0ai==2.0.12`; no Mem0 source vendored here | [mem0ai/mem0](https://github.com/mem0ai/mem0) |
| A-Mem | `memory_agent/a_mem/vendor/A-mem/`; native identity `ceffb860f0712bbae97b184d440df62bc910ca8d` | [agiresearch/A-mem](https://github.com/agiresearch/A-mem) |
| StructMem backend | `memory_agent/structmem/vendor/LightMem/`; native identity `13a45e942d1b03517d863f78b0ab730f4547d6a1` | [zjunlp/LightMem](https://github.com/zjunlp/LightMem) |
| LightMem backend | `memory_agent/lightmem/vendor/LightMem/`; same declared native identity | [zjunlp/LightMem](https://github.com/zjunlp/LightMem) |

The upstream links/revision strings come from retained source documentation and
`integration.registry.SYSTEM_RELEASES`. They are **documented references**, not
proof that every retained byte is identical to those upstream revisions. No
network comparison against upstream was performed for this clean checkout.
Local file checksums can identify a local snapshot; they do not establish its
upstream ancestry. StructMem and LightMem are distinct local adapter conditions
even though they declare the same LightMem backend reference.

A-Mem's retained `LICENSE` is MIT with the AGI Research notice. Mem0 is an
installed distribution: its own license/notices must accompany that installation;
this source checkout has not independently verified its distribution contents.
Native environments use the reviewed `requirements/` pins rather than arbitrary
latest vendor dependencies. A-Mem uses `a_mem-linux-lock.txt` and the local source
installed without dependency resolution; its legacy remote-install recipe is
not the supported source-release installation route.

## Local LightMem license-metadata correction — both copies

Both retained LightMem trees include the same MIT `LICENSE`, with the ZJUNLP
copyright notice. Their original `pyproject.toml` instead declared Apache-2.0.
The local clean source now uses the PEP 621 declaration `license = {file = "LICENSE"}`
in both `memory_agent/lightmem/vendor/LightMem/pyproject.toml` and
`memory_agent/structmem/vendor/LightMem/pyproject.toml`, directly referencing
that existing license file.

This corrects the local package metadata; it does not replace the license text,
remove copyright notices or relicense the vendors under PersoSim's root license.
The bundled MIT documents remain byte-for-byte unchanged. Record this as a local
metadata correction when comparing the snapshot to upstream: the original
Apache-2.0 declaration remains a historical discrepancy, not an assertion that
upstream maintainers have clarified it. Upstream ancestry and the entire
transitive license chain have not been independently certified.

## Local changes, not pristine upstream

The retained source includes PersoSim integration choices and local repairs:

- Both LightMem `src/lightmem/memory/graph.py` files have a local **pass body**
  for the reserved `GraphMem` extension point. This import/syntax repair is not
  a new graph-memory implementation or a verified upstream change.
- Upstream images, tutorial notebooks, and local documentation files that were
  not part of the reviewed source snapshot are not bundled. Their broken local
  references have been removed from the retained A-Mem and LightMem READMEs;
  external upstream links remain external content, not bundled artifacts.
- Native logging is locally configured for no output log files and suppression
  of content-producing library loggers. LiteLLM defaults to its bundled local
  model-cost map (`LITELLM_LOCAL_MODEL_COST_MAP=true`) rather than fetching
  mutable remote pricing metadata during import. Logging/safe-diagnostic and
  offline-resource repairs belong to this local integration, not pristine
  upstream behavior. Evaluator/transcript evidence is retained separately from
  error summaries.
- StructMem locally repairs missing timestamp **metadata** for supplementary
  lookup while leaving memory text/vectors intact, and isolates/persists backend
  topic/summary runtime state per native store.
- Mem0 and LightMemory integrations locally check extraction coverage and use
  observed-interaction fallback paths where supported, rather than reporting
  successful zero-memory writes. These contain no evaluator/gold authority.
- Adapter checkpoints, task provenance, freeze/read-only checks, qualified-pool
  gating, and fair visible-memory packing are PersoSim integration code.

Treat these as a **locally modified source snapshot** when reproducing or
comparing to upstream. Changing one condition back to an upstream default can
change the experiment even if its declared revision string is unchanged.

## Fixed public-model resources

`requirements/model-resources.json` records the public model source URLs,
licenses, exact commit revisions and required configuration/tokenizer/weight
files. The two fixed resources are:

| Public model | Fixed revision | License recorded from the retained model card |
| --- | --- | --- |
| `sentence-transformers/all-MiniLM-L6-v2` | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` | Apache-2.0 |
| `microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank` | `5f0c82792b7ea14c6484e015b6a072009496b7f2` | Apache-2.0 |

These selections preserve existing public-cache revisions; they are not a claim
of the latest upstream revision or a verified paper-approved model selection.
The download/source URLs in the specification identify the public revisions.
Keep model cards and license notices with separately obtained model resources.
No weights or public-cache files are included in this source release.

Inventory/hash validation and native offline-loading checks are distinct. An
installed native environment may still fail to load a correctly hashed model.
Cold installation, live providers and a complete native end-to-end run need
separate acceptance evidence; source provenance does not certify them.

## Non-source resources

The local exact-tokenizer constructor follows OpenAI tiktoken's public
`o200k_base` definition, including the pattern and special-token constants.
Its source attribution is in `src/personsim_eval/exact_tokenizer.py`; retain the
[tiktoken MIT copyright/license notice](licenses/tiktoken-LICENSE.txt) with this
adaptation. This notice does not license an external benchmark or model weights.

The public `o200k_base` tokenizer table is checksum-verified during preparation
and stored in an external cache, not bundled as benchmark data. Native embedding
and compression models are separate downloads; their licenses and notices are
not replaced by the root license. Installed Python packages likewise retain
their own licenses. The source checkout does not contain downloaded weights,
package environments, provider credentials, or a license audit of every
transitive dependency. See [EVAL_RUNTIME](EVAL_RUNTIME.md) for preparation and
network boundaries.
