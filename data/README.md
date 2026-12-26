# Benchmark inputs

These files use the project's [MIT license](../LICENSE):

| Files | Contents |
| --- | --- |
| `20user_lifeline.json`, `20user_eval.json` | 20 users × 50 tasks |
| `100user_lifeline.json`, `100user_eval.json` | 100 users × 50 tasks |
| `persona_instances_5x20.jsonl` | 100 persona instances |

The lifeline files contain task requests and simulated-user context; the
evaluation files contain task requirements for judging.
[input-manifest.json](input-manifest.json) records payload sizes and SHA-256
hashes, which runtime setup verifies before use.
