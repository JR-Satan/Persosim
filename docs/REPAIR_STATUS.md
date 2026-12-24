# Adversarial findings and repair status

Updated 2026-12-19. These changes apply only to the clean source checkout.
The original working repository and historical artifacts were not modified.

## Current repairs

| Finding | Current resolution |
| --- | --- |
| Final Scaling could mark unresolved judgments complete | Final aggregation binds frozen preflight/workspace, condition, task rows, evaluator inputs, and peer audits to the same run contract before writing any complete artifact. Mixed conditions, wrong-condition rows, stale audits, and unresolved judgments are rejected. The no-work-items CLI uses the same gate. |
| Core source filter could accept stale judgments or wrong identity | Evaluator-pass filtering uses the same strict current run/post-hoc/frozen-input/latest-history validation as final aggregation and cross-checks interaction/memory flags. Baseline evidence and the eligibility ledger are frozen into preflight/workspace inventories; sparse banks are rejected before K=2 execution. |
| Native self-memory budget conflict | The authoritative native profile is **2048 recent-transcript tokens plus an independent 2048-token older/native pool**. Code, run metadata, public contracts, and exact-token regressions use the same rule. Core NaiveRAG's shared default is documented separately. |
| Scaling policy metadata did not reflect actual filtering | `scripts/filter_scaling_source.py` is an explicit Lifelong→Scaling stage. Its default is evaluator-pass; `none`/`unfiltered` is a deliberately different experiment. The actual choice, source provenance, hashes, evaluation strategy, and resume bindings are propagated independently of recent-budget options. |
| Native K=2 preflight was informational and stale | Native K=2 construction requires a structured validated preflight and revalidates it against the actual peer pool, eligibility, K, models, routes, evaluation policy, and 2048+2048 budgets before backend creation. Campaign K/K2-preflight transitions and completed-user run_config drift are rejected. Post-hoc judging enforces the approved evaluator routes before provider calls; parallel launch and summarizer consume and validate the same binding. |
| Native offline initialization missed cl100k | Explicit tokenizer preparation covers both public `o200k_base` and `cl100k_base` tables, including local-file provisioning and selected-native read-only checks. No hidden download or approximate fallback is introduced. |
| LiteLLM attempted a remote cost-map fetch during native import | Native integration defaults to LiteLLM's bundled local cost map, avoiding mutable remote pricing metadata. An explicit override remains available, and a no-remote-fetch regression covers the default. |
| Double-blind citation was incomplete/inconsistent | `CITATION.cff` consistently identifies **PersoSim contributors** and an anonymous paper; personal author details and repository-account identifiers are not included. |
| Public input access and licensing were unclear | Exactly five public benchmark payloads are bundled under MIT, with an input manifest and independent hash bindings in the release guard/exporter. Export unconditionally requires the full payload set and rejects manifest-member collisions; common run/cache directories are forbidden. No URL or mutable version reference is required. |
| Vendor docs referenced omitted images/notebooks | Missing A-Mem figures, LightMem logos/architecture images, tutorial notebooks, and absent local document links were removed. A documentation regression rejects missing local resources. |
| Native post-hoc and summary trusted only a preflight hash string | Post-hoc judging and the native summarizer now require explicit `--scaling-preflight` and `--pool-manifest` inputs, read the real frozen preflight file, reverify its qualified pool and complete model/route/strategy/candidate bindings against each run configuration, and reject missing or forged identities before judge creation. |
| Final Scaling trusted a drifted top-level tested-agent model | Final aggregation requires the workspace manifest, preflight, baseline runs, and every Scaling run to agree on the frozen tested-agent and execution model identities; output uses the verified contract value. |
| Frozen preflight path could escape the Scaling workspace | Final aggregation accepts only a non-empty relative path without traversal, resolves and rejects symlink escapes, and rechecks the frozen file hash inside the workspace boundary. |
| Cached post-hoc summary could retain wrong identity or counts | A cache hit rebuilds both `task_results.jsonl` and `posthoc_summary.json` from verified current verdicts, corrects stale/invalid summaries, and reports run identity, counts, unresolved fields, and judge bindings from evidence rather than copying previous metadata. |

## Execution boundaries

The explicit source filter does not permit silent filter changes within an
existing Scaling workspace. An unfiltered source is a different experiment and
uses a new output root. Native formal K=2 requires its preflight; small K=1
smoke runs must not be represented as that formal condition.

Core NaiveRAG and native memory keep their distinct self-memory contracts.
The native 2048+2048 rule is not applied to NaiveRAG, and NaiveRAG's shared
2048 default is not applied to native runners. Peer memory remains 2048 tokens
per selected source user.

Private configuration, provider responses, historical runs, native snapshots,
and caches remain external. The five bundled public inputs are the only data
payloads accepted by the release allowlist. The guard is not a universal PII
proof; new or modified data still needs independent review.

Runtime-readiness and release-check commands are documented in
[VERIFICATION](VERIFICATION.md). The public checkout excludes project tests and CI.
