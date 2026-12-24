# Data licensing, provenance, and integrity

## Included project-published benchmark

The clean source release includes these five current PersoSim benchmark files
under the project's root [MIT license](../LICENSE):

| File | Structural scope |
| --- | --- |
| `data/20user_lifeline.json` | 20 users, 50 ordered tasks per user |
| `data/20user_eval.json` | Evaluator data for the same 20 users and tasks |
| `data/100user_lifeline.json` | 100 users, 50 ordered tasks per user |
| `data/100user_eval.json` | Evaluator data for the same 100 users and tasks |
| `data/persona_instances_5x20.jsonl` | 100 persona instances |

`data/input-manifest.json` is the release's size-and-SHA-256 inventory and states
the MIT license. No download URL or dataset version is required for this
included project-published release. The source-release guard separately binds
all five payloads and the manifest to hardcoded, reviewed byte counts and hashes;
a locally edited manifest cannot authorize a changed payload. The exporter also
verifies the bytes and records a per-file SHA-256 in `SOURCE_MANIFEST.json`
without executing any input.

## Separate synthetic fixtures

`examples/generate_synthetic_data.py` constructs examples from fictitious
constants using only the Python standard library. It does not read the included
benchmark. The generator and project-authored worked examples in
[DATA_SCHEMA](DATA_SCHEMA.md) are artificial test material, not benchmark
records, and must not be used to report model quality. Generated fixtures carry
a separate `synthetic-manifest.json`; their provenance remains distinct even
though the generator itself accompanies the MIT-licensed source.

## External inputs and runs

External input copies, downloaded resources, private datasets, evaluation
outputs, extracted memories, traces, and historical run archives are not part of
this benchmark release. Their own licenses, consent requirements, access
restrictions, attribution, and retention terms remain separate. Vendor code and
model weights likewise keep their own licenses; see [THIRD_PARTY](THIRD_PARTY.md).

Keep external inputs and run products outside the source checkout and use only
data you are authorized to obtain and process. Do not place access tokens, signed
URLs, private paths, or application records in the input manifest. Read-only
runtime verification establishes file consistency, not ownership or permission
to redistribute an external resource.

Public reports may cite this included release and publish reviewed aggregate
metrics. They should not disclose provider errors, API configuration, or private
experiment artifacts. Use the [release checklist](RELEASE_CHECKLIST.md) before
sharing a source archive.
