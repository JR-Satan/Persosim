# Clean source version

The software version is **1.0.0**, as declared in `pyproject.toml` and
`CITATION.cff`. Citation metadata intentionally uses **PersoSim contributors**
for double-blind review; no personal author list is embedded here.

## Supported artifact

A **source checkout with an editable installation** is the supported runtime.
It contains the current core runners, four native adapter systems, reviewed
vendor source/metadata/licenses, native dependency pins, five public benchmark
input files, synthetic-fixture generation, tests, and researcher documentation.
Native systems need separate pinned environments and public model resources.
A standalone core/native wheel is **not** promised: it does not provide the
checkout's scripts, native vendor layout, input files, or downloaded models.

## Bundled public inputs

`data/` contains exactly these MIT-licensed public inputs:

- `20user_lifeline.json` and `20user_eval.json`;
- `100user_lifeline.json` and `100user_eval.json`;
- `persona_instances_5x20.jsonl`;
- `input-manifest.json`, recording their byte counts and SHA-256 hashes;
- `README.md`, explaining the data boundary.

The release guard independently binds the five payloads to reviewed SHA-256
values. Modified, missing, additional, or unreviewed data files are rejected.
The files are inputs, not run outputs. No repository URL or mutable branch is
needed to use the bundled copies.

Private API configuration, provider responses, historical outputs, native
snapshots, model/tokenizer caches, virtual environments, bytecode, one-off
controllers, operational handoffs, and working notes remain excluded. Missing
upstream vendor images, notebooks, and local documentation links are omitted
rather than replaced with unreviewed content. Artificial test inputs and outputs
are generated into external temporary directories.

## Current protocol

The main sequence is **Lifelong → post-hoc → explicit source-filter script →
K=2 Scaling**. `scripts/filter_scaling_source.py` is the stage boundary. Its
default is evaluator-pass filtering; an explicitly selected unfiltered bank is
a different, visibly labeled experiment. The selected filter and its source
hashes are propagated into preflight/run metadata and checked on resume.

Final Scaling aggregation requires a complete current boolean judgment for every
expected baseline and condition task. Interaction completion alone is not a
completed Scaling workspace.

Core NaiveRAG retains its shared **2048-token** self-memory default. Native self
memory uses **2048 recent-transcript tokens plus an independent 2048-token
older/native pool**. Peer memory remains **2048 tokens per selected source user**.
All use exact tokenization. Native formal K=2 runs consume and validate their
preflight, including source-pool hash, model/route bindings, target inventory,
and K; K=1 remains available for small non-formal smoke checks.

`o200k_base` supports exact visible-budget accounting. StructMem and LightMem
additionally require the public `cl100k_base` table during LLMLingua
initialization. Explicit tokenizer preparation provisions both tables;
read-only checks never download them implicitly.

## Validation boundaries

Default pytest covers core and integration contracts with external synthetic
fixtures, not the four heavyweight native directories. Native smoke tests use
separate interpreters and prepared public resources. Loopback tests are opt-in;
external providers are not contacted by offline checks. Package and public
resource preparation may require downloads. These are distinct claims.

No live-provider result, full formal native campaign, or remote CI execution is
implied by local source/synthetic checks. Missing resources and skipped optional
checks must remain visible. See [VERIFICATION](VERIFICATION.md) for the current
execution record.

## Third-party caveats

Vendor revision strings are documented upstream references, not verified
pristine byte snapshots. Local GraphMem pass-body, logging, extraction-coverage,
timestamp/runtime-state, and adapter repairs are part of this source. Vendor
license files and copyright notices are preserved. Both local LightMem
`pyproject.toml` files reference their existing MIT `LICENSE`; this is a local
metadata correction, not an upstream legal clarification. The root MIT license
covers PersoSim-owned code and the five bundled public input files; it does not
relicense vendors, dependencies, tokenizer resources, or model weights. See
[THIRD_PARTY](THIRD_PARTY.md).
