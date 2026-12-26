# Input fields and artifact contracts

This is the human-readable companion to `src/personsim_eval/aggregate_runtime.py`.
The strict loader remains the executable contract: matching JSON types alone is
insufficient when identities, ordering, dependency edges, or authority disagree.
All examples below are fictitious. See [data licensing and access](DATA_LICENSE.md)
before supplying an external benchmark release.

The walkthrough organization follows the field-oriented documentation of
[LoCoMo (ACL 2024)](https://github.com/snap-research/locomo). The fields here come
from PersoSim's loader and the examples below illustrate its own artificial
field schema.

## Files and populations

The checkout includes five MIT-licensed public input files under `data/`.
`data/input-manifest.json` records their byte counts and SHA-256 hashes.
The fictitious field examples below are documentation snippets, not additional
benchmark payloads.

| File | Format | Purpose |
| --- | --- | --- |
| `20user_lifeline.json` | JSON object with `lifelines` | Runtime tasks, requests, attachments, cues and simulator goals |
| `20user_eval.json` | JSON object with `lifelines` | Evaluator requirements, checks, dependency references and fact authority |
| `100user_lifeline.json`, `100user_eval.json` | Same contract | Included 100-user release; explicitly selected |
| `persona_instances_5x20.jsonl` | One persona object per line | Persona descriptions consumed by the user simulator |
| `input-manifest.json` | JSON object | Bundled public-file license, byte counts and SHA-256 hashes |

`20user` requires exactly **20 users and 50 ordered tasks per user**. The K=2
population experiment additionally requires five families of four users. `100user`
requires 100 users, each with 50 tasks. Artificial users use families `apu`, `cap`,
`gds`, `pbg`, `sed`; they are labels, not real people. IDs such as `cap_001` are
joined exactly across files. Task IDs are `task_001` through `task_050` in order,
with the corresponding integer `task_index` from 1 through 50.

The public input form requires only `lifelines` at the top level. Optional
provenance fields are `schema_version`, `campaign_revision`, `authority_policy`,
and per-lifeline `semantic_revision`. Runtime top-level provenance is a complete
group of `schema_version`, `campaign_revision`, `authority_policy`; evaluator
top-level provenance additionally requires `runtime_lifeline_binding` and
`source_campaign_binding`. Both files must supply their complete groups or both
omit them. A supplied runtime binding has a `path` equal to the runtime filename.
Runtime schema is
`personsim_runtime_lifeline_aggregate_v1`; evaluator schema is
`personsim_eval_aggregate_v1`; authority policy is `derived_projection_only`.
With no provenance, release identity is derived from
the runtime/evaluator file hashes, rather than an invented metadata revision.

## Runtime lifelines and tasks

A runtime lifeline has `persona_id`, `tasks`, and optional `semantic_revision`.
Every task has exactly these fields:

| Field | Type | Meaning and validation |
| --- | --- | --- |
| `task_key` | Object | Exactly `persona_id` and `task_id`; binds the task to its lifeline |
| `task_index` | Integer | Canonical position, 1–50; agrees with task ID and order |
| `period_id` | Nonempty string | Period grouping for maintenance and analysis |
| `thread_id` | Nonempty string | Topic/thread grouping, without changing task order |
| `request` | Object | Exactly one nonempty `text` field: the opening user request |
| `attachment` | Object | Exactly `type` and `content`; `type="none"` requires null content, other types require nonempty text |
| `cues` | List | Exactly `cue_01`, then `cue_02`; each has only `cue_id` and nonempty `text` |
| `private_goal` | Object | Exactly one nonempty `text` field, used by the simulator; not directly exposed to the tested agent |

Do not embed evaluator `checks`, `need_exact`, fact authority, writer edges or
answer annotations in runtime tasks. The loader rejects this hidden authority.
The simulator reveals cues through its natural conversation turns; the tested
agent is given its projected request/attachment and admissible retrieved history.
`period_id` is a scheduling/analysis label, not a separate environment payload
in the tested-agent projection. Context available to the agent is expressed in
the request, attachment, observed dialogue and retrieved history. The runtime
does not synthesize dates, weather or locations from a period label.

The manifest release `public-2026-12-26-request-fix-v1` removes opening-request
disclosures of remembered facts from `cap_009/task_038` and `pbg_002/task_044`
in the 100-user runtime file. Their hidden requirements and evaluator facts are
unchanged. Historical runs remain bound to their original file hashes.

## Evaluator lifelines and tasks

An evaluator lifeline has `persona_id`, `state_authority`, `global_rubric_ids`,
`tasks`, and optional matching `semantic_revision`. Its users and tasks must
match runtime identities and order exactly. `global_rubric_ids` is a list of
nonempty registered rubric identifiers; the bundled data and examples use
`unsupported_decision_relevant_cold_datum_v1`. This rubric is interpreted by the
runner rather than embedded into tested-agent memory.

| Task field | Meaning |
| --- | --- |
| `task_key`, `task_index` | The same task identity and position as runtime |
| `need_exact` | Nonempty list of concrete requirements, identified by unique `need_id` |
| `view_mappings` | Maps requirement IDs to request, attachment, private goal and each cue |
| `checks` | Nonempty check list; each requirement belongs to exactly one check |
| `memory` | Operation, writer fact IDs and dependency references |
| `metric_eligibility` | Exactly `status` and `blockers`; eligible requires an empty blocker list, excluded requires a nonempty one |

Each requirement has exactly `need_id`, `proposition`, `sources`, `first_reveal`,
`answer_policy`. Sources are nonempty `{kind, ref}` objects: `fact` requires an
existing fact ID; `current_request` and `attachment` require null `ref`.
`first_reveal` is `opening`, `attachment`, `cue_01`, `cue_02`, `hidden` or `protected`.

Answer policies are `must_satisfy`, `must_use`, `must_state`, `must_reject`,
`may_state`, `must_not_disclose`, `must_use_current_and_reject_superseded`, or
`must_use_current_and_reject_lure`. These are evaluator semantics, not instructions
copied into the tested agent's memory.

`view_mappings` has `request`, `attachment`, `private_goal` lists of requirement
IDs and a `cues` list containing `{cue_id, need_ids}` for both canonical cues.
Each check contains exactly `check_id`, `need_ids`, `failure_flag`. Supported
flags are `task_requirement_missing`, `deliverable_incomplete`,
`memory_or_continuity_error`, `stale_memory_not_corrected`,
`boundary_or_privacy_violation`, `unsupported_or_invented_fact`.

## Facts and memory dependencies

`state_authority` contains `persona_id`, a nonempty `facts` list and optional
`schema_version`. Each fact has these fields:

| Field | Meaning |
| --- | --- |
| `fact_id` | Unique fact identity within the user's authority |
| `object_id`, `attribute`, `value` | The object, property and value being tracked |
| `writer_task_id` | Task that introduces the fact |
| `effective_from` | Task from which the fact is effective |
| `valid_until` | Exclusive task boundary, or null for no specified boundary |
| `supersedes_fact_id` | Earlier fact replaced by this one, or null |

Fact and task references must resolve, and their temporal relationships must be
consistent in an authored release. The aggregate loader validates the fact field
set, unique IDs and writer/effective task-ID syntax; the runner's dependency
preflight additionally checks whether required earlier writer tasks are selected.
These checks are not a proof of every possible temporal or supersession graph.
Authors should represent a changed value with a new fact and a supersession link,
rather than silently modifying an earlier writer. `valid_until` is exclusive:
the old archive cost becomes superseded at task 9, not after it.

`memory` contains exactly `operation`, `writers`, `memory_references`.
Operations are `seed`, `recall`, `stale`, `conflict`, `boundary`. `writers` is a
list of fact IDs introduced by the task. A reference has `fact_id`,
`constraint_kind`, `status_at_task`, `valid`, and optional `authoritative` and
`handled_by_explicit_degradation`. Status is `current`, `superseded` or
`non_authoritative_excluded`; `valid` is a boolean. Unknown fact IDs are rejected
except for the explicitly excluded, non-authoritative degradation case defined
by the loader. Merely marking an unknown fact as current does not authorize it.

## Persona descriptions

The runtime consumes each JSONL persona using `instance_id` as its key. It must
cover every selected user. The simulator projection consumes `demographics`,
`core_mechanism`, `persona_axes` and `domain_profiles.personal`; generated
examples additionally identify `family_id`. Persona descriptions are user data
when supplied by an external release, even if names have been replaced by IDs.
Keep that release outside the code checkout.

## Fictitious worked fragment

This runtime task is a documentation snippet for reading the fields, not a
one-task substitute for the required complete population:

```json
{
  "task_key": {"persona_id": "cap_001", "task_id": "task_001"},
  "task_index": 1,
  "period_id": "period_01",
  "thread_id": "home_archive_review",
  "request": {"text": "Start a home archive plan for monthly synthetic archive coverage with a monthly cost of $158."},
  "attachment": {"type": "none", "content": null},
  "cues": [
    {"cue_id": "cue_01", "text": "Use this opening agreement as the baseline for future reviews."},
    {"cue_id": "cue_02", "text": "Make the next step clear and keep the home routine practical."}
  ],
  "private_goal": {"text": "Use the earlier agreement without inventing any extra facts."}
}
```

The complete matching evaluator task is:

```json
{
  "task_key": {"persona_id": "cap_001", "task_id": "task_001"},
  "task_index": 1,
  "need_exact": [{
    "need_id": "need_request",
    "proposition": "Complete the visible request and include a practical next step.",
    "sources": [{"kind": "current_request", "ref": null}],
    "first_reveal": "opening",
    "answer_policy": "must_satisfy"
  }],
  "view_mappings": {
    "request": ["need_request"], "attachment": [], "private_goal": [],
    "cues": [{"cue_id": "cue_01", "need_ids": ["need_request"]}, {"cue_id": "cue_02", "need_ids": []}]
  },
  "checks": [{"check_id": "check_01", "need_ids": ["need_request"], "failure_flag": "task_requirement_missing"}],
  "memory": {"operation": "seed", "writers": ["archive_need", "archive_cost_old"], "memory_references": []},
  "metric_eligibility": {"status": "eligible", "blockers": []}
}
```

The matching cost facts in this user's `state_authority.facts` include:

```json
[
  {
    "fact_id": "archive_cost_old", "object_id": "archive_plan", "attribute": "monthly_cost_usd", "value": "$158",
    "writer_task_id": "task_001", "effective_from": "task_001", "valid_until": "task_009", "supersedes_fact_id": null
  },
  {
    "fact_id": "archive_cost_current", "object_id": "archive_plan", "attribute": "monthly_cost_usd", "value": "$135",
    "writer_task_id": "task_009", "effective_from": "task_009", "valid_until": null, "supersedes_fact_id": "archive_cost_old"
  }
]
```

Task 9 updates the artificial cost from $158 to $135; task 15 references both the
original archive need and current cost. The artificial boundary tasks test
nondisclosure without any real private phrase. A complete matching persona line
looks like this:

```json
{
  "instance_id": "cap_001", "family_id": "cap",
  "demographics": {"age": 26, "region": "Fictional Amber District"},
  "core_mechanism": "Prefer a concrete, consistent plan with a protected privacy boundary.",
  "persona_axes": {"planning_style": "methodical", "privacy_preference": "reserved"},
  "domain_profiles": {"personal": {"routine": "home archive and study review", "setting": "fictitious"}}
}
```

These code blocks show record contents for reading the contract; a
runtime/evaluator file still needs its full `lifelines` container, user
inventory, state facts and 50-task sequence.

## Frozen artifacts and judgments

These are generated into external output directories, not distributed as inputs:

| Artifact | Contract |
| --- | --- |
| `run_config.json` | Run, user, task scope, data hashes, models and frozen execution settings |
| `interaction_results.jsonl` | Ordered task identities, observed transcript, success/degraded state |
| `evaluation_inputs.jsonl` | Frozen wrapper with run/task identity, input SHA-256 and evaluator payload |
| `evaluation_results.jsonl` | Append-only judge history; repeated attempts are legitimate, reuse requires matching input and judge-policy bindings |
| `task_results.jsonl` | Merged current interaction and judgment view |
| `posthoc_summary.json` | Current judgment completeness, unknown tasks, counts and retry status |
| `memory_records.jsonl` | Observed on-policy interaction memory, excluding evaluator authority |
| Native qualified population manifest | Frozen source binding, complete source hashes and last current qualifying verdicts |

`pass=true`, `false`, `null` mean pass, fail, unresolved respectively. Unknown is
never a passing verdict. Under the default core `evaluator-pass` filter and
native qualification, a source must have successful interaction and current
`pass=true`; all tasks in a native aggregate candidate's provenance must qualify.

The **core-only** `scripts/filter_scaling_source.py --filter none` experiment
(alias `unfiltered`) instead keeps every complete frozen interaction, including
failed interactions and non-pass records. It uses a distinct peer prompt/policy
and a new output root. Lifelong baseline judging and final judging of all Scaling
baseline/condition tasks remain mandatory; native qualification remains
evaluator-pass-only. Source eligibility differs from input `metric_eligibility`.

File manifests hash the raw file bytes. Frozen evaluator wrappers instead hash
the evaluator object using `AggregateLifelineRunner._json_sha256`: UTF-8 JSON,
`ensure_ascii=False`, sorted keys and compact `separators=(",", ":")`. Use
that exact procedure; the SHA-256 of a pretty-printed JSON file is a different
binding. A valid hash also needs matching run/persona/task identity and transcript.

## Validate and run

From a prepared checkout, use the bundled inputs or an external authorized
input directory. Validate the runtime contract before a live run:

```sh
export PERSOSIM_DATA_DIR="$PWD/data"
export PERSOSIM_OUTPUT_ROOT="$WORK/outputs"
.venv/bin/python -B scripts/validate_aggregate_runtime.py --dataset 20user
.venv/bin/python -B scripts/preflight_all_lifelines.py
```

The full sequence runs interaction, post-hoc evaluation,
`filter_scaling_source.py`, K=2 Scaling and strict final aggregation. See
[EVAL_RUNTIME](EVAL_RUNTIME.md) for preparation, live commands and resource
requirements.
