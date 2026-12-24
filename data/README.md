# Included public benchmark inputs

This directory contains the five current project-published PersoSim benchmark
files, distributed under the project's [MIT license](../LICENSE):

- `20user_lifeline.json` and `20user_eval.json`: 20 users with 50 tasks each;
- `100user_lifeline.json` and `100user_eval.json`: 100 users with 50 tasks each;
- `persona_instances_5x20.jsonl`: 100 persona instances.

`input-manifest.json` records each payload's byte count and SHA-256 together with
the MIT license declaration. Runtime setup checks the payload sizes and hashes
against this manifest before using the input release.

The artificial examples under `examples/synthetic/` are separate test fixtures,
not copies of this benchmark. Experiment outputs, extracted memories, external
run directories, and privately supplied inputs must remain outside this source
release. See the [field dictionary](../docs/DATA_SCHEMA.md) and
[data licensing guidance](../docs/DATA_LICENSE.md).

Keep private API files and actual run products outside the source checkout.
