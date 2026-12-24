# Scaling peer-memory contract

**K** means distinct source users, not memory items or tasks. The current main
condition is **all-user K=2**: each target is rerun with a fresh self store and
an immutable source pool from the same model/memory-system Lifelong run. The
default core filter and native qualification admit only evaluator-passing source
tasks; the explicit core unfiltered experiment is defined below. This document
is an implementation contract, not a result report.

## Source qualification and isolation

1. Complete the source Lifelong interaction phase and its separate post-hoc
   evaluation. Source memory contains observed interactions, never evaluator
   answers or hidden benchmark authority.
2. Under the default core `evaluator-pass` filter and native qualification, a
   source task is eligible only when the interaction succeeded **and** the
   evaluator returned **`pass=true`**. Unknown/structurally invalid judgments do
   not qualify. Failures still belong to the source user's own on-policy
   Lifelong history; that is distinct from peer eligibility.
3. Core `scripts/filter_scaling_source.py` defaults to `--filter evaluator-pass`;
   legacy `build_evaluator_pass_scaling_source.py` uses the same qualified-source
   contract. Native `freeze_population.py` snapshots the complete native shards
   without re-ingestion; `build_qualified_population_pool.py` creates a
   **separate immutable provenance allowlist**. It does not delete/rewrite
   ineligible memories in the frozen source store.
4. A native summary/candidate backed by multiple source tasks is admitted only
   if **every** `source_task_id` is qualified. A single eligible contributor is
   insufficient. Missing provenance is not permission to admit a candidate.
5. Source pools are per memory system, vendor/adapter identity, model condition,
   source run, and data/protocol revision. The target user is excluded from
   the candidate inventory, and its shard is not opened as a peer. Source
   shards are read-only; Scaling target interactions update only fresh target
   state, not the source pool or another target.

The **core-only** `scripts/filter_scaling_source.py --filter none` experiment
(alias `unfiltered`) instead keeps every complete frozen interaction, including
failed interactions and records without `pass=true`. It uses a distinct peer
prompt/policy and a new output root. Lifelong baseline judging and final judging
of all Scaling baseline/condition tasks remain mandatory; this exception does
not apply to native qualification.

The K=2 producers freeze the **full target population**, not a performance-based
subset. The native formal preflight requires 20 completed source users and
sufficient eligible non-target peer users. Native source evaluation policy is
inherited from the explicit source protocol/qualified manifest, not guessed
from paths.

## Retrieval before packing

At each executed peer-retrieval stage:

- Query only authorized non-target source users through the appropriate core
  index or native retrieval API.
- Exclude the **current task ID** before ranking/distinct-user selection. A
  native aggregate containing that ID anywhere in its provenance is excluded.
- Apply the frozen core source filter or native all-source qualification gate
  before selection.
- Preserve native candidates/rank semantics; the common selector chooses one
  winner, removes remaining candidates from that user, then chooses the next.
- Require exactly K distinct selected source users. An insufficient pool is an
  explicit failure, not a silently smaller K or a target-user fallback.

Peer sources are completed **separate Lifelong histories**. Do not apply the
Scaling target's current task-index cutoff to their other task IDs. Self memory,
in contrast, must contain only that target's earlier completed tasks. This
separation allows early Scaling tasks to use peer experience without leaking
same-task source answers.

## Query identities and two-stage schedule

The cross-condition **self-memory** protocol remains
**`memory_vs_naiverag_fair_v3`**. Its common Q-short query is the canonical request
plus the latest target-user utterance, without attachment or cumulative prior
turns. Do not replace it with historical fair-memory v2.

The retained **peer** query identities are separate from self-memory identity:

| Path | Peer query and schedule |
| --- | --- |
| Core NaiveRAG Scaling | Q-short; `two_stage_q_short_then_freeze_v2` |
| Native Scaling | Canonical request, visible attachment, cumulative natural target-user turns; `two_stage_cumulative_user_query_then_freeze_v1` |

The suffixes in those peer schedule IDs are not the fair-memory protocol version.
Do not silently make one path use the other's query or relabel existing frozen
runs. Source protocol/prompt/query hashes remain the authority.

Both paths retrieve at tested-agent turn **2** (opening) and **4** (clarification).
Stage two replaces stage one and is frozen. Turn **6** reuses that exact selection
and its audit, without another peer query/embedding call or a feedback loop from
the final answer. Unsupported schedules fail explicitly.

## Visible budgets and non-authority

- Core NaiveRAG self memory defaults to **2048 exact `o200k_base` tokens**,
  shared across visible recent and older transcript content.
- Native self memory uses **2048 tokens for the recent transcript plus an
  independent 2048-token older/native-candidate pool** (up to 4096 self-memory
  tokens). The recent transcript is packed first; it does not consume the
  older/native pool. This is the authoritative native profile.
- Native self candidate pool: **50** candidates, packed in native rank order.
- Peers: **one selected example/candidate per distinct source user**, with a
  separate **2048-token allowance for each source user**. K=2 can expose up to
  4096 peer tokens **in addition** to self memory; peers do not share one
  2048-token envelope or borrow unused allowance across users.
- Packing/truncation is deterministic and token-exact. No approximate tokenizer
  fallback, new embedding model, or larger budget is allowed on resume.
- Peer text is a **non-authoritative example**, not target-user fact, instruction,
  private preference, or permission. Current target conversation/attachment has
  precedence. Internal provenance, scores, task identities, and evaluator fields
  stay in audit evidence rather than being promoted to target authority.

The opt-in independent recent/older NaiveRAG budget is a different experiment
with its own frozen execution fields. The native 2048+2048 profile must not be
silently substituted into NaiveRAG roots, and NaiveRAG's shared default must not
be substituted into native roots.

## Freeze, audit, and recovery

Preflight/workspace creation makes no model calls. It freezes source references,
checksums, candidate inventories, models, evaluator/voting policy, prompt/query
identities, and budgets. Native pool verification additionally checks vendor and
adapter identity and the qualified provenance manifest. Keep these checks active
when opening read-only source shards and when resuming target state.

Retain retrieval-stage audits, selected distinct users, excluded task identity,
packing/token counts, source hashes, task ledgers, and frozen evaluator inputs.
Resume only compatible incomplete target work; never rebuild the source pool,
reset native state while retaining its ledger, or treat a degraded run as complete.
Error-message sanitization is separate from evaluation evidence and must not
change source eligibility, votes, transcripts, or frozen hashes. See
[EVAL_RUNTIME](EVAL_RUNTIME.md) for commands and retry boundaries.
