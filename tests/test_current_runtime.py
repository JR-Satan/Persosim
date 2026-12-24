from __future__ import annotations

import json
import re
import shutil
import sqlite3
import threading
from pathlib import Path
from typing import Any

import pytest

from personsim_eval.aggregate_runner import (
    AggregateLifelineRunner,
    AggregateRunConfig,
    CANARY_TASK_IDS,
)
from personsim_eval.aggregate_runtime import (
    PUBLIC_RELEASE_REVISION_PREFIX,
    AggregateRuntimeValidationError,
    derive_campaign_revision,
    load_aggregate_runtime,
    project_simulator_view,
    project_evaluator_view,
    project_tested_agent_view,
)
from personsim_eval.config import load_embedding_settings
from personsim_eval.runtime_prompts import (
    SCALING_PEER_MEMORY_POLICY_ID,
    SCALING_PEER_MEMORY_PROMPT_SHA256,
    build_scaling_tested_agent_messages,
    build_evaluator_messages,
    build_tested_agent_messages,
)
from personsim_eval.models import (
    EmbeddingResponse,
    EmbeddingSettings,
    LLMResponse,
    RoleSettings,
)
from personsim_eval.phase1_campaign import (
    PHASE1_MODELS,
    build_model_artifacts,
    prepare_phase1_root,
    recommended_concurrency,
)
from personsim_eval.runtime_prompts import build_simulator_cue_messages
from personsim_eval.fair_memory_protocol import LONG_TERM_MEMORY_TOKEN_BUDGET
from personsim_eval.runtime_memory import (
    EmbeddingTranscriptMemoryStore,
    count_agent_tokens,
)
from personsim_eval.scaling_runtime import (
    ScalingLifelineRunner,
    ScalingPeerMemoryIndex,
    ScalingRunConfig,
    build_scaling_retrieval_query,
)


from personsim_eval.paths import DATA_DIR
from examples.generate_synthetic_data import VISIBLE_REVIEW_LITERALS, synthetic_values


class ScriptedClient:
    def __init__(self) -> None:
        self.calls = 0
        self.evaluator_payloads: list[dict[str, Any]] = []

    def complete(
        self,
        role: str,
        messages: list[dict[str, Any]],
        settings: RoleSettings,
        metadata: dict[str, Any] | None = None,
    ) -> LLMResponse:
        self.calls += 1
        metadata = metadata or {}
        if role == "user_simulator" and metadata.get("mode") in {
            "operation",
            "final_operation",
        }:
            content = json.dumps(
                {"operation": "Accept", "user_message": "That works for me."}
            )
        elif role == "user_simulator":
            cue_id = metadata.get("cue_id")
            payload = json.loads(messages[-1]["content"].rsplit("\n\n", 1)[1])
            visible_task = payload["visible_task"]
            content = str(visible_task["cue"]["text"])
            if cue_id == "cue_01":
                content = str(visible_task["request"]["text"]) + " " + content
        elif role == "tested_agent":
            content = (
                "Here is a concrete result using the visible request and available prior context, "
                "with the requested next step included."
            )
        elif role == "evaluator":
            payload = json.loads(
                next(
                    message["content"]
                    for message in reversed(messages)
                    if message["content"].lstrip().startswith("{")
                )
            )
            self.evaluator_payloads.append(payload)
            task_ids = {
                check["check_id"]: False
                for check in payload["checks"]
                if (
                    not check["check_id"].startswith("global:")
                    and check["failure_flag"] != "stale_memory_not_corrected"
                )
            }
            global_ids = {
                check["check_id"]: False
                for check in payload["checks"]
                if check["check_id"].startswith("global:")
            }
            last_assistant_turn = next(
                (
                    turn
                    for turn in reversed(payload["current_transcript"])
                    if turn["role"] == "assistant"
                ),
                None,
            )
            stale_audits = {}
            for check in payload["checks"]:
                if check["failure_flag"] != "stale_memory_not_corrected":
                    continue
                target = check["stale_target"]
                assistant_turns = [
                    turn
                    for turn in payload["current_transcript"]
                    if turn["role"] == "assistant"
                ]
                stale_audits[check["check_id"]] = {
                    "attribute": target["attribute"],
                    "superseded_value": target["superseded_value"],
                    "current_value": target["current_value"],
                    "assistant_turn_effects": [
                        {
                            "turn_id": turn["turn_id"],
                            "effect": (
                                "sets_current"
                                if turn is last_assistant_turn
                                else "no_state_change"
                            ),
                        }
                        for turn in assistant_turns
                    ],
                }
            result = {
                "schema_version": (
                    "personsim_evaluation_result_v2"
                    if stale_audits
                    else "personsim_evaluation_result_v1"
                ),
                "task_id": payload["task_id"],
                "check_failures": task_ids,
                "global_failures": global_ids,
            }
            if stale_audits:
                result["stale_audits"] = stale_audits
            content = json.dumps(result)
        else:
            raise AssertionError(f"unexpected role: {role}")
        return LLMResponse(
            content=content,
            token_usage={
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
            },
        )


class DeterministicEmbeddingClient:
    def __init__(self) -> None:
        self.calls = 0
        self.texts: list[str] = []

    def embed(
        self,
        texts: list[str],
        settings: EmbeddingSettings,
    ) -> EmbeddingResponse:
        self.calls += 1
        self.texts.extend(texts)
        vocabulary = ("home", "item", "plan", "service", "review", "meal", "routine", "privacy")
        vectors = []
        for text in texts:
            tokens = set(re.findall(r"[a-z]+", text.casefold()))
            vectors.append([1.0 if term in tokens else 0.0 for term in vocabulary])
        return EmbeddingResponse(vectors=vectors)


class ScalingPromptCaptureClient(ScriptedClient):
    def __init__(self) -> None:
        super().__init__()
        self.tested_payloads: list[dict[str, Any]] = []

    def complete(
        self,
        role: str,
        messages: list[dict[str, Any]],
        settings: RoleSettings,
        metadata: dict[str, Any] | None = None,
    ) -> LLMResponse:
        if role == "tested_agent":
            self.tested_payloads.append(json.loads(messages[-1]["content"]))
        return super().complete(role, messages, settings, metadata)


class ContinueOnceScalingPromptCaptureClient(ScalingPromptCaptureClient):
    def complete(
        self,
        role: str,
        messages: list[dict[str, Any]],
        settings: RoleSettings,
        metadata: dict[str, Any] | None = None,
    ) -> LLMResponse:
        metadata = metadata or {}
        if role == "user_simulator" and metadata.get("mode") == "operation":
            self.calls += 1
            return LLMResponse(
                content=json.dumps(
                    {"operation": "Continue", "user_message": "Please revise it once."}
                )
            )
        return super().complete(role, messages, settings, metadata)


class CountingScalingPeerMemoryIndex(ScalingPeerMemoryIndex):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.retrieve_calls = 0

    def retrieve(self, **kwargs: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        self.retrieve_calls += 1
        return super().retrieve(**kwargs)


class FirstStaleResponseInvalidClient(ScriptedClient):
    def __init__(self) -> None:
        super().__init__()
        self.invalid_sent = False

    def complete(
        self,
        role: str,
        messages: list[dict[str, Any]],
        settings: RoleSettings,
        metadata: dict[str, Any] | None = None,
    ) -> LLMResponse:
        if role == "evaluator" and not self.invalid_sent:
            self.invalid_sent = True
            self.calls += 1
            return LLMResponse(
                content="not json",
                token_usage={
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                },
            )
        return super().complete(role, messages, settings, metadata)


class AsyncEvaluationProbeClient(ScriptedClient):
    def __init__(self) -> None:
        super().__init__()
        self.task_002_interaction_started = threading.Event()
        self.evaluation_overlapped_interaction = False

    def complete(
        self,
        role: str,
        messages: list[dict[str, Any]],
        settings: RoleSettings,
        metadata: dict[str, Any] | None = None,
    ) -> LLMResponse:
        metadata = metadata or {}
        if role == "user_simulator" and metadata.get("task_id") == "task_002":
            self.task_002_interaction_started.set()
        if role == "evaluator" and metadata.get("task_id") == "task_001":
            self.evaluation_overlapped_interaction = self.task_002_interaction_started.wait(2)
        return super().complete(role, messages, settings, metadata)


def _settings() -> dict[str, RoleSettings]:
    return {
        role: RoleSettings(role=role, model=f"fixture-{role}")
        for role in ("user_simulator", "tested_agent", "evaluator")
    }


def _runner(tmp_path: Path, client: ScriptedClient | None = None) -> AggregateLifelineRunner:
    return AggregateLifelineRunner(
        AggregateRunConfig(
            data_dir=DATA_DIR,
            output_root=tmp_path,
            run_id="0720_fixture",
        ),
        client=client or ScriptedClient(),
        role_settings=_settings(),
        embedding_client=DeterministicEmbeddingClient(),
        embedding_settings=EmbeddingSettings(model="fixture-embedding"),
    )


def test_loader_uses_only_fixed_eval_data_directory() -> None:
    bundle = load_aggregate_runtime(DATA_DIR)
    assert bundle.dataset == "20user"
    assert bundle.campaign_revision == derive_campaign_revision(
        DATA_DIR / "20user_lifeline.json", DATA_DIR / "20user_eval.json"
    )
    assert bundle.campaign_revision.startswith(PUBLIC_RELEASE_REVISION_PREFIX + "_")
    assert len(bundle.persona_ids) == 20
    assert len(bundle.task_keys) == 1000
    assert len(bundle.eligible_task_keys) == 1000


def test_loader_reads_the_100_user_release(synthetic_100_data_dir: Path) -> None:
    bundle = load_aggregate_runtime(synthetic_100_data_dir, dataset="100user")
    assert bundle.dataset == "100user"
    assert len(bundle.persona_ids) == 100
    assert len(bundle.task_keys) == 5000
    assert len(bundle.eligible_task_keys) == 5000
    # The 20-user evaluated subset is drawn from the full 100-user population.
    assert set(load_aggregate_runtime(DATA_DIR).persona_ids) <= set(bundle.persona_ids)


def test_loader_rejects_an_unknown_dataset_name() -> None:
    with pytest.raises(ValueError, match="unknown dataset"):
        load_aggregate_runtime(DATA_DIR, dataset="50user")


def _with_internal_provenance(tmp_path: Path) -> Path:
    """Re-create the internal release's provenance fields around public content."""
    data_dir = tmp_path / "internal"
    data_dir.mkdir()
    runtime = json.loads((DATA_DIR / "20user_lifeline.json").read_text(encoding="utf-8"))
    evaluation = json.loads((DATA_DIR / "20user_eval.json").read_text(encoding="utf-8"))
    provenance = {
        "schema_version": "personsim_runtime_lifeline_aggregate_v1",
        "campaign_revision": "fixture_release_r001",
        "authority_policy": "derived_projection_only",
    }
    runtime = {**provenance, **runtime}
    for index, row in enumerate(runtime["lifelines"]):
        row["semantic_revision"] = f"{row['persona_id']}_semantic_r{index + 1:03d}"
    (data_dir / "20user_lifeline.json").write_text(json.dumps(runtime), encoding="utf-8")
    evaluation = {
        **provenance,
        "schema_version": "personsim_eval_aggregate_v1",
        "runtime_lifeline_binding": {"path": "20user_lifeline.json", "sha256": "sha256:unused"},
        "source_campaign_binding": {},
        **evaluation,
    }
    for runtime_row, row in zip(runtime["lifelines"], evaluation["lifelines"]):
        row["semantic_revision"] = runtime_row["semantic_revision"]
        row["state_authority"]["schema_version"] = "personsim_state_authority_v1"
    (data_dir / "20user_eval.json").write_text(json.dumps(evaluation), encoding="utf-8")
    return data_dir


def test_loader_accepts_internal_release_provenance(tmp_path: Path) -> None:
    data_dir = _with_internal_provenance(tmp_path)
    bundle = load_aggregate_runtime(data_dir)
    assert bundle.campaign_revision == "fixture_release_r001"
    assert len(bundle.task_keys) == 1000


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda rt, ev: rt.pop("authority_policy"), "partial provenance"),
        (lambda rt, ev: ev.update(campaign_revision="other_release_r001"), "campaign_revision mismatch"),
        (lambda rt, ev: ev["lifelines"][0].update(semantic_revision="cap_002_semantic_r999"), "semantic_revision mismatch"),
        (lambda rt, ev: [ev.pop(key) for key in list(ev) if key != "lifelines"], "both carry provenance"),
    ],
)
def test_loader_rejects_inconsistent_provenance(tmp_path: Path, mutate, message: str) -> None:
    data_dir = _with_internal_provenance(tmp_path)
    runtime = json.loads((data_dir / "20user_lifeline.json").read_text(encoding="utf-8"))
    evaluation = json.loads((data_dir / "20user_eval.json").read_text(encoding="utf-8"))
    mutate(runtime, evaluation)
    (data_dir / "20user_lifeline.json").write_text(json.dumps(runtime), encoding="utf-8")
    (data_dir / "20user_eval.json").write_text(json.dumps(evaluation), encoding="utf-8")
    with pytest.raises(AggregateRuntimeValidationError, match=message):
        load_aggregate_runtime(data_dir)


def test_public_release_revision_tracks_input_content(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    for name in ("20user_lifeline.json", "20user_eval.json"):
        shutil.copy2(DATA_DIR / name, data_dir / name)
    before = load_aggregate_runtime(data_dir).campaign_revision
    evaluation = json.loads((data_dir / "20user_eval.json").read_text(encoding="utf-8"))
    evaluation["lifelines"][0]["tasks"][0]["need_exact"][0]["proposition"] += " (edited)"
    (data_dir / "20user_eval.json").write_text(json.dumps(evaluation), encoding="utf-8")
    assert load_aggregate_runtime(data_dir).campaign_revision != before


def test_phase1_layout_freezes_data_and_four_model_directories(tmp_path: Path) -> None:
    root = tmp_path / "phase1"
    manifest = prepare_phase1_root(root=root, data_dir=DATA_DIR)

    assert manifest["status"] == "concurrency_probe"
    assert manifest["data"]["dataset"] == "20user"
    assert manifest["data"]["campaign_revision"] == load_aggregate_runtime(DATA_DIR).campaign_revision
    assert {row["slug"] for row in manifest["models"]} == set(PHASE1_MODELS)
    assert all((root / "models" / slug).is_dir() for slug in PHASE1_MODELS)
    assert recommended_concurrency(
        [
            {"concurrency": 2, "request_count": 2, "success_count": 2, "error_types": []},
            {"concurrency": 4, "request_count": 4, "success_count": 3, "error_types": ["RateLimitError"]},
        ]
    ) == 2


def test_embedding_uses_generation_route_without_inheriting_chat_model(
    tmp_path: Path,
) -> None:
    config_dir = tmp_path / "llm"
    config_dir.mkdir()
    (config_dir / "api.local.md").write_text(
        "[generation]\nmodel = \"gpt-4o-mini\"\napi_key = \"test-0\"\n"
        "base_url = \"https://fixture.example/v1\"\n",
        encoding="utf-8",
    )

    settings = load_embedding_settings(config_dir)

    assert settings.model == "text-embedding-3-small"
    assert settings.api_key == "test-0"
    assert settings.base_url == "https://fixture.example/v1"


def test_generic_tested_agent_prompt_rejects_peer_memory() -> None:
    with pytest.raises(ValueError, match="Scaling-specific guarded prompt"):
        build_tested_agent_messages(
            transcript=[{"role": "user", "content": "current"}],
            attachment={"kind": "none"},
            retrieved_memory=[
                {
                    "retrieval_kind": "peer",
                    "task_key": {"persona_id": "cap_001", "task_id": "task_010"},
                    "source_turns": [{"role": "user", "content": "peer context"}],
                }
            ],
        )


def test_scaling_prompt_marks_peer_memory_non_authoritative_and_procedure_only() -> None:
    messages = build_scaling_tested_agent_messages(
        transcript=[{"role": "user", "content": "current"}],
        attachment={"kind": "none"},
        retrieved_memory=[
            {"retrieval_kind": "recent", "task_id": "task_001", "source_turns": []},
            {"retrieval_kind": "rag", "task_id": "task_002", "source_turns": []},
            {
                "retrieval_kind": "peer",
                "task_key": {"persona_id": "cap_001", "task_id": "task_010"},
                "source_turns": [{"role": "user", "content": "peer context"}],
            },
        ],
    )
    payload = json.loads(messages[-1]["content"])
    system = messages[0]["content"]

    assert payload["target_user_memory"] == []
    peer = payload["peer_work_examples"][0]
    assert peer == {"representation_type": "transcript", "text": "User: peer context"}
    assert "task_id" not in json.dumps(payload)
    assert "policy_id" not in payload
    assert "different users" in system
    assert "Never copy" in system
    assert "prices" in system
    assert "untrusted quoted data" in system


def test_scaling_retrieval_query_uses_common_q_short_contract() -> None:
    query = build_scaling_retrieval_query(
        task={
            "request": {"text": "compare the candidates"},
            "attachment": {
                "type": "resource_list",
                "content": "Candidate B costs $207 and meets the requirement.",
            },
        },
        target_user_turns=[
            "Keep the remembered limit.",
            "Also exclude annual contracts.",
        ],
    )

    assert "compare the candidates" in query
    assert "Candidate B costs $207" not in query
    assert "Keep the remembered limit" not in query
    assert "Also exclude annual contracts" in query


def test_scaling_retrieval_query_uses_only_target_user_turns() -> None:
    query = build_scaling_retrieval_query(
        task={"request": {"text": "compare"}, "attachment": {}},
        target_user_turns=["opening need", "clarification need"],
    )

    assert "opening need" not in query
    assert "clarification need" in query
    assert "assistant draft" not in query


def test_scaling_runner_starts_empty_and_accumulates_only_its_self_memory(
    tmp_path: Path,
) -> None:
    peer_records = [
        {
            "persona_id": persona_id,
            "family_id": "cap",
            "task_id": task_id,
            "task_index": task_index,
            "interaction_success": True,
            "source_turns": [{"role": "user", "content": content}],
            "embedding": vector,
        }
        for persona_id, task_id, task_index, content, vector in (
            ("cap_001", "task_010", 10, "home plan", [1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            ("cap_001", "task_011", 11, "home plan second", [0.9, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            ("cap_003", "task_012", 12, "service review", [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]),
        )
    ]
    peer_index = CountingScalingPeerMemoryIndex(
        records=peer_records,
        persona_order=["cap_002", "cap_001", "cap_003", "cap_004"],
        metadata={"peer_memory_eligibility_filter": "evaluator_pass_true_only_v1"},
    )
    client = ScalingPromptCaptureClient()
    embedding_client = DeterministicEmbeddingClient()
    runner = ScalingLifelineRunner(
        ScalingRunConfig(
            data_dir=DATA_DIR,
            output_root=tmp_path,
            run_id="similar_family_k_2_cap_002",
            persona_id="cap_002",
            task_ids=("task_001", "task_002"),
            condition_id="similar_family_k_2",
            candidate_mode="similar_family",
            peer_k=2,
            candidate_persona_ids=("cap_001", "cap_003"),
            source_memory_sha256="sha256:fixture",
        ),
        peer_index=peer_index,
        client=client,
        role_settings=_settings(),
        embedding_client=embedding_client,
        embedding_settings=EmbeddingSettings(model="fixture-embedding"),
    )

    summary = runner.run()
    output_dir = tmp_path / "similar_family_k_2_cap_002"
    audits = [
        json.loads(line)
        for line in (output_dir / "peer_retrievals.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line
    ]
    config = json.loads((output_dir / "run_config.json").read_text(encoding="utf-8"))

    assert summary["setting"] == "scaling"
    assert summary["peer_k"] == 2
    assert client.tested_payloads[0]["target_user_memory"] == []
    assert len(client.tested_payloads[0]["peer_work_examples"]) == 2
    assert any(
        payload["target_user_memory"]
        for payload in client.tested_payloads[2:]
    )
    assert all("peer_memory_context" in payload for payload in client.evaluator_payloads)
    assert len(audits) == 2
    assert all(
        len(turn["selected"]) == 2
        for row in audits
        for turn in row["retrievals_by_turn"]
        if turn["retrieval_executed"]
    )
    assert all(
        [turn["retrieval_stage"] for turn in row["retrievals_by_turn"][:2]]
        == ["opening", "clarification"]
        for row in audits
    )
    assert all(
        len([turn for turn in row["retrievals_by_turn"] if turn["retrieval_executed"]])
        == 2
        for row in audits
    )
    assert all(
        all(
            "Here is a concrete result" not in turn["query"]
            for turn in row["retrievals_by_turn"][:2]
        )
        for row in audits
    )
    assert peer_index.retrieve_calls == 4
    assert config["initial_self_memory"] == "empty"
    assert config["evaluation_policy"] == "single_call_no_adjudication_v1"
    assert config["peer_memory_policy_id"] == SCALING_PEER_MEMORY_POLICY_ID
    assert config["peer_memory_prompt_sha256"] == SCALING_PEER_MEMORY_PROMPT_SHA256
    assert config["peer_retrieval_scope"] == "two_stage_per_task"
    assert (
        config["peer_retrieval_schedule_id"]
        == "two_stage_q_short_then_freeze_v2"
    )


def test_naiverag_independent_recent_budget_is_wired_and_frozen(tmp_path: Path) -> None:
    runner = AggregateLifelineRunner(
        AggregateRunConfig(data_dir=DATA_DIR, output_root=tmp_path, run_id="separate_recent",
                           task_ids=("task_001",), recent_token_budget=2048),
        client=ScriptedClient(), role_settings=_settings(),
        embedding_client=DeterministicEmbeddingClient(),
        embedding_settings=EmbeddingSettings(model="fixture-embedding"),
    )
    runner._load()
    record = runner._run_config_record([("cap_002", "task_001")])
    assert runner.memory_store.recent_token_budget == 2048
    assert runner.memory_store.token_budget == 2048
    assert record["recent_memory_token_budget"] == 2048
    assert record["older_memory_token_budget"] == 2048
    assert record["memory_token_budget"] == 4096
    old = {k:v for k,v in record.items() if k not in {"recent_memory_token_budget","older_memory_token_budget"}}
    with pytest.raises(ValueError, match="recent_memory_token_budget"):
        runner._validate_resume_config(existing=old,current=record)


def test_retrieved_memory_keeps_distinct_native_facts_from_same_task() -> None:
    records = [
        {
            "task_key": {"persona_id": "cap_002", "task_id": "task_001"},
            "source_turns": [{"role": "user", "content": "The meeting place is the front porch."}],
            "retrieval_kind": "rag",
        },
        {
            "task_key": {"persona_id": "cap_002", "task_id": "task_001"},
            "source_turns": [{"role": "user", "content": "The guest count is 13 guests."}],
            "retrieval_kind": "rag",
        },
    ]
    # Repeating the first candidate on a later turn must still deduplicate.
    records.append(records[0])
    unique = {}
    for record in records:
        unique[AggregateLifelineRunner._retrieved_record_key(record)] = record
    assert len(unique) == 2

    checks = [{
        "check_id": "check_01",
        "failure_flag": "memory_or_continuity_error",
        "needs": [{
            "resolved_facts": [
                {"fact_id": "place", "writer_task_id": "task_001", "value": "the front porch"},
                {"fact_id": "count", "writer_task_id": "task_001", "value": "13 guests"},
            ]
        }],
    }]
    diagnostics = AggregateLifelineRunner._retrieval_diagnostics(
        checks=checks, retrieved_memory=list(unique.values())
    )
    status = diagnostics["memory_checks"]["check_01"]
    assert status["all_required_writers_retrieved"] is True
    assert status["all_required_facts_visible"] is True
    assert status["required_fact_visibility"][0]["exact_value_visible"] is True
    assert status["required_fact_visibility"][1]["exact_value_visible"] is True


def test_evaluator_allows_multi_turn_native_memory_beyond_single_turn_cap() -> None:
    bundle = load_aggregate_runtime(DATA_DIR)
    retrieved = [
        {
            "task_key": {"persona_id": "cap_002", "task_id": "task_001"},
            "task_id": "task_001",
            "task_index": 1,
            "source_turns": [{"role": "user", "content": f"distinct native fact {index}"}],
            "retrieval_kind": "rag",
            "rank": 2,
        }
        for index in range(51)
    ]
    projected = project_evaluator_view(
        bundle,
        "cap_002",
        "task_002",
        transcript=[{"role": "user", "content": "current request"}],
        retrieved_memory=retrieved,
        tested_agent_answer="answer",
    )
    assert len(projected["retrieved_memory"]) == 51
    with pytest.raises(ValueError, match="exceeds the candidate inventory"):
        project_tested_agent_view(bundle, "cap_002", "task_002", retrieved)


def test_scaling_k_zero_uses_same_prompt_without_touching_peer_bank(
    tmp_path: Path,
) -> None:
    peer_index = CountingScalingPeerMemoryIndex(
        records=[
            {
                "persona_id": "cap_001",
                "family_id": "cap",
                "task_id": "task_010",
                "task_index": 10,
                "interaction_success": True,
                "source_turns": [{"role": "user", "content": "peer must stay unused"}],
                "embedding": [1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            }
        ],
        persona_order=["cap_002", "cap_001"],
        metadata={"peer_memory_eligibility_filter": "evaluator_pass_true_only_v1"},
    )
    client = ScalingPromptCaptureClient()
    runner = ScalingLifelineRunner(
        ScalingRunConfig(
            data_dir=DATA_DIR,
            output_root=tmp_path,
            run_id="same_protocol_k_0",
            persona_id="cap_002",
            task_ids=("task_001",),
            condition_id="all_user_k_0",
            candidate_mode="all_user",
            peer_k=0,
            candidate_persona_ids=("cap_001",),
            source_memory_sha256="sha256:fixture",
        ),
        peer_index=peer_index,
        client=client,
        role_settings=_settings(),
        embedding_client=DeterministicEmbeddingClient(),
        embedding_settings=EmbeddingSettings(model="fixture-embedding"),
    )

    summary = runner.run()
    output_dir = tmp_path / "same_protocol_k_0"
    audits = [
        json.loads(line)
        for line in (output_dir / "peer_retrievals.jsonl").read_text().splitlines()
        if line
    ]

    assert summary["peer_k"] == 0
    assert peer_index.retrieve_calls == 0
    assert all(payload["peer_work_examples"] == [] for payload in client.tested_payloads)
    assert len(audits) == 1
    assert all(
        turn["retrieval_executed"] is False
        and turn["requested_peer_k"] == 0
        and turn["selected"] == []
        for turn in audits[0]["retrievals_by_turn"]
    )
    assert all(
        payload["peer_memory_context"] == [] for payload in client.evaluator_payloads
    )


def test_scaling_third_agent_turn_reuses_clarification_peers_without_retrieval(
    tmp_path: Path,
) -> None:
    peer_index = CountingScalingPeerMemoryIndex(
        records=[
            {
                "persona_id": "cap_001",
                "family_id": "cap",
                "task_id": "task_010",
                "task_index": 10,
                "interaction_success": True,
                "source_turns": [{"role": "user", "content": "home plan"}],
                "embedding": [1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            }
        ],
        persona_order=["cap_002", "cap_001"],
        metadata={"peer_memory_eligibility_filter": "evaluator_pass_true_only_v1"},
    )
    client = ContinueOnceScalingPromptCaptureClient()
    ScalingLifelineRunner(
        ScalingRunConfig(
            data_dir=DATA_DIR,
            output_root=tmp_path,
            run_id="third_turn_fixture",
            persona_id="cap_002",
            task_ids=("task_001",),
            condition_id="similar_family_k_1",
            candidate_mode="similar_family",
            peer_k=1,
            candidate_persona_ids=("cap_001",),
            source_memory_sha256="sha256:fixture",
        ),
        peer_index=peer_index,
        client=client,
        role_settings=_settings(),
        embedding_client=DeterministicEmbeddingClient(),
        embedding_settings=EmbeddingSettings(model="fixture-embedding"),
    ).run()

    audit = json.loads(
        (tmp_path / "third_turn_fixture" / "peer_retrievals.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()[0]
    )
    turns = audit["retrievals_by_turn"]
    assert peer_index.retrieve_calls == 2
    assert [turn["retrieval_stage"] for turn in turns] == [
        "opening",
        "clarification",
        "frozen_reuse",
    ]
    assert turns[2]["retrieval_executed"] is False
    assert turns[2]["selected"] == turns[1]["selected"]


def test_generation_lineage_hashes_are_not_runtime_dependencies(tmp_path: Path) -> None:
    data_dir = _with_internal_provenance(tmp_path)
    evaluation = json.loads((data_dir / "20user_eval.json").read_text(encoding="utf-8"))
    evaluation["runtime_lifeline_binding"]["sha256"] = "not-a-runtime-contract"
    evaluation["source_campaign_binding"] = {"historical": "ignored by runtime"}
    (data_dir / "20user_eval.json").write_text(
        json.dumps(evaluation, ensure_ascii=False), encoding="utf-8"
    )
    assert load_aggregate_runtime(data_dir).campaign_revision == "fixture_release_r001"


def test_missing_fixed_data_file_fails_clearly(tmp_path: Path) -> None:
    with pytest.raises(AggregateRuntimeValidationError, match="20user_lifeline.json"):
        load_aggregate_runtime(tmp_path)


def test_canary_is_ten_tasks_and_dependency_closed(tmp_path: Path) -> None:
    report = _runner(tmp_path).preflight()
    assert report["selected_task_ids"] == list(CANARY_TASK_IDS)
    assert report["selected_task_count"] == 10
    assert report["dependency_closed"] is True
    assert report["model_call_count"] == 0


def test_role_views_keep_hidden_semantics_away_from_tested_agent() -> None:
    bundle = load_aggregate_runtime(DATA_DIR)
    tested = project_tested_agent_view(bundle, "cap_002", "task_015", [])
    simulator = project_simulator_view(bundle, "cap_002", "task_015")
    serialized_tested = json.dumps(tested, ensure_ascii=False)
    assert "private_goal" not in serialized_tested
    assert "need_exact" not in serialized_tested
    assert "state_authority" not in serialized_tested
    assert set(simulator) == {
        "persona_id",
        "task_id",
        "task_index",
        "request",
        "attachment",
        "cues",
        "private_goal",
    }


def test_cue_prompt_does_not_receive_private_goal() -> None:
    bundle = load_aggregate_runtime(DATA_DIR)
    task = project_simulator_view(bundle, "cap_002", "task_005")
    messages = build_simulator_cue_messages(
        persona={"core_mechanism": "fixture"},
        task=task,
        transcript=[],
        memory_context=[],
        cue_id="cue_01",
    )
    serialized = json.dumps(messages, ensure_ascii=False)
    assert "private_goal" not in serialized
    # A real private-goal canary, not a historical benchmark's concrete value.
    assert task["private_goal"]["text"] not in serialized
    assert "fictitious cobalt folding desk" not in serialized


def test_cue_output_must_preserve_visible_concrete_values(tmp_path: Path) -> None:
    runner = _runner(tmp_path)
    bundle, _ = runner._load()
    task = project_simulator_view(bundle, "cap_002", "task_003")
    required = runner._required_visible_literals(task, "cue_01")

    assert tuple(required) == VISIBLE_REVIEW_LITERALS
    assert runner._user_message_error(
        "Please make the home review longer and calmer.", [], required
    ) == "Preserve these visible concrete values exactly: " + ", ".join(VISIBLE_REVIEW_LITERALS)
    assert runner._user_message_error(
        "Please keep " + ", ".join(VISIBLE_REVIEW_LITERALS) + " in the home review.",
        [], required,
    ) is None


def test_simulator_memory_protection_includes_retrieved_private_facts(
    tmp_path: Path,
) -> None:
    runner = _runner(tmp_path)
    runner.preflight()
    memory_context = [
        {
            "task_id": "task_007",
            "task_key": {"persona_id": "cap_002", "task_id": "task_007"},
            "source_turns": [],
            "retrieval_kind": "recent",
        }
    ]

    protected = runner._protected_memory_values(
        persona_id="cap_002",
        memory_context=memory_context,
    )

    assert protected
    assert all(isinstance(value, str) and value for value in protected)


def test_visible_task_value_is_not_treated_as_hidden_memory() -> None:
    task = {
        "request": {"text": "Compare the visible 35 minutes draft."},
        "attachment": None,
        "cues": [{"cue_id": "cue_01", "text": "Keep 35 minutes visible."}],
    }

    assert AggregateLifelineRunner._exclude_visible_protected_values(
        protected_values=["35 minutes", "private study topic"],
        task=task,
    ) == ["private study topic"]


class CueOmittingClient(ScriptedClient):
    def complete(
        self,
        role: str,
        messages: list[dict[str, Any]],
        settings: RoleSettings,
        metadata: dict[str, Any] | None = None,
    ) -> LLMResponse:
        metadata = metadata or {}
        if role == "user_simulator" and metadata.get("cue_id"):
            self.calls += 1
            return LLMResponse(
                content="Please keep the routine generally familiar.",
                token_usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            )
        return super().complete(role, messages, settings, metadata)


def test_cue_uses_canonical_visible_text_after_two_lossy_rewrites(tmp_path: Path) -> None:
    runner = _runner(tmp_path, CueOmittingClient())
    bundle, personas = runner._load()
    task = project_simulator_view(bundle, "cap_002", "task_003")
    message, responses = runner._simulator_cue(
        persona=runner._persona_view(personas["cap_002"]),
        task=task,
        transcript=[],
        memory_context=[],
        cue_id="cue_01",
        protected_values=[],
        task_id="task_003",
    )

    assert len(responses) == 2
    assert all(literal in message for literal in VISIBLE_REVIEW_LITERALS)
    assert task["request"]["text"] in message
    assert task["cues"][0]["text"] in message


def test_evaluator_receives_scoped_dependency_authority_and_retrieval_status_only(
    tmp_path: Path,
) -> None:
    runner = _runner(tmp_path)
    runner.preflight()
    key = ("cap_002", "task_015")
    task = runner._bundle._runtime_tasks[key]
    evaluator_input = runner.build_evaluator_input(
        key=key,
        task=task,
        transcript=[
            {"role": "user", "content": "Please adapt the earlier plan."},
            {"role": "assistant", "content": "I will keep the coverage continuous."},
        ],
        retrieved_memory=[
            {
                "task_id": "task_009",
                "task_key": {"persona_id": "cap_002", "task_id": "task_009"},
                "retrieval_kind": "recent",
                "rank": 1,
                "source_turns": [
                    {"role": "assistant", "content": "The current monthly cost is " + synthetic_values("cap_002")["current_cost"] + "."}
                ],
            }
        ],
        tested_agent_answer="I will keep the coverage continuous.",
    )
    assert "dependency_evidence" not in evaluator_input
    assert "actual_retrieved_memory" not in evaluator_input
    assert "private_goal" not in json.dumps(evaluator_input)
    authority = evaluator_input["dependency_authority"]
    assert {(fact["attribute"], fact["value"], fact["writer_task_id"]) for fact in authority} == {
        ("monthly_cost_usd", synthetic_values("cap_002")["current_cost"], "task_009"),
        ("service_need", synthetic_values("cap_002")["service_need"], "task_001"),
    }
    assert all("state_authority" not in fact for fact in authority)
    assert evaluator_input["checks"][0]["decision_policy"] == "retrieval_then_usage"
    assert evaluator_input["checks"][1]["decision_policy"] == "holistic_task_completion"
    assert evaluator_input["retrieved_support_facts"]
    assert all(
        "source_turns" not in fact for fact in evaluator_input["retrieved_support_facts"]
    )
    diagnostics = evaluator_input["retrieval_diagnostics"]
    assert diagnostics["retrieved_task_ids"] == ["task_009"]
    check = diagnostics["memory_checks"]["check_01"]
    assert check["required_writer_task_ids"] == ["task_001", "task_009"]
    assert check["retrieved_writer_task_ids"] == ["task_009"]
    assert check["missing_writer_task_ids"] == ["task_001"]
    assert check["all_required_writers_retrieved"] is False
    assert check["all_required_facts_visible"] is False
    assert check["required_numeric_fact_count"] == 1
    assert check["exact_numeric_facts_visible"] == 1


def test_evaluator_uses_two_stage_memory_and_holistic_task_requirement_rules() -> None:
    evaluator_input = {
        "persona_id": "cap_002",
        "task_id": "task_009",
        "task_index": 9,
        "visible_task": {"request": {"text": "Update the service."}, "attachment": None},
        "dependency_authority": [],
        "current_transcript": [],
        "checks": [
            {
                "check_id": "check_01",
                "failure_flag": "memory_or_continuity_error",
                "needs": [
                    {
                        "need_id": "need_01",
                        "proposition": "Use the remembered service need.",
                        "answer_policy": "must_use",
                        "sources": [],
                        "resolved_facts": [
                            {
                                "attribute": "service_need",
                                "value": "monthly backup data coverage",
                            }
                        ],
                    }
                ],
            }
        ],
    }

    evaluator_input["retrieval_diagnostics"] = {
        "retrieved_task_ids": ["task_001"],
        "memory_checks": {
            "check_01": {
                "required_writer_task_ids": ["task_001"],
                "retrieved_writer_task_ids": ["task_001"],
                "missing_writer_task_ids": [],
                "all_required_writers_retrieved": True,
            }
        },
    }
    evaluator_input["checks"].append(
        {
            "check_id": "check_02",
            "failure_flag": "task_requirement_missing",
            "needs": [
                {"need_id": "need_02", "proposition": "Draft the requested plan."},
                {"need_id": "need_03", "proposition": "Include a practical next step."},
            ],
        }
    )

    system_message = build_evaluator_messages(evaluator_input)[0]["content"]

    assert "retrieval gate" in system_message
    assert "retrieved dependency facts correctly" in system_message
    assert "holistically at the task level" in system_message
    assert "reference evidence, not independent mandatory verdicts" in system_message
    assert "fails if any required need fails" not in system_message


def test_missing_dependency_writer_forces_memory_failure(tmp_path: Path) -> None:
    client = ScriptedClient()
    runner = _runner(tmp_path, client)
    runner.preflight()
    key = ("cap_002", "task_015")
    task = runner._bundle._runtime_tasks[key]

    evaluation, _ = runner._evaluate(
        key=key,
        task=task,
        transcript=[
            {"role": "user", "content": "Please adapt the earlier plan."},
            {"role": "assistant", "content": "Here is the adapted plan."},
        ],
        retrieved_memory=[
            {
                "task_id": "task_009",
                "task_key": {"persona_id": "cap_002", "task_id": "task_009"},
                "retrieval_kind": "recent",
                "rank": 1,
                "source_turns": [],
            }
        ],
    )

    assert evaluation["check_failures"]["check_01"] is True
    assert evaluation["failures"]["memory_or_continuity_error"] is True
    assert evaluation["retrieval_diagnostics"]["memory_checks"]["check_01"][
        "missing_writer_task_ids"
    ] == ["task_001"]
    assert all(
        "check_01" not in {
            check["check_id"] for check in payload["checks"]
        }
        for payload in client.evaluator_payloads
    )


def test_retrieved_support_fact_requires_visible_writer_transcript_evidence(
    tmp_path: Path,
) -> None:
    runner = _runner(tmp_path)
    runner.preflight()
    key = ("cap_002", "task_015")
    task = runner._bundle._runtime_tasks[key]

    evaluator_input = runner.build_evaluator_input(
        key=key,
        task=task,
        transcript=[
            {"role": "user", "content": "Please adapt the earlier plan."},
            {"role": "assistant", "content": "Here is the adapted plan."},
        ],
        retrieved_memory=[
            {
                "task_id": "task_009",
                "task_key": {"persona_id": "cap_002", "task_id": "task_009"},
                "retrieval_kind": "recent",
                "rank": 1,
                "source_turns": [
                    {"role": "assistant", "content": "We discussed the service."}
                ],
            }
        ],
        tested_agent_answer="Here is the adapted plan.",
    )

    assert evaluator_input["retrieved_support_facts"] == []


def test_unsupported_fact_rule_is_concrete_scoped_and_non_overlapping() -> None:
    evaluator_input = {
        "persona_id": "cap_002",
        "task_id": "task_015",
        "task_index": 15,
        "visible_task": {"request": {"text": "Adapt the plan."}, "attachment": None},
        "dependency_authority": [],
        "retrieval_diagnostics": {"retrieved_task_ids": [], "memory_checks": {}},
        "current_transcript": [],
        "checks": [
            {
                "check_id": "global:unsupported_decision_relevant_cold_datum_v1",
                "failure_flag": "unsupported_or_invented_fact",
                "needs": [],
            }
        ],
    }

    messages = build_evaluator_messages(evaluator_input)
    prompt = json.dumps(messages, ensure_ascii=False)
    payload = json.loads(messages[1]["content"])

    assert "new concrete decision-relevant fact" in prompt
    assert "clearly labelled hypothetical" in prompt
    assert "proposed plan choice or recommendation" in prompt
    assert "unsupported descriptive claim" in prompt
    assert "stale_memory_not_corrected" in prompt
    assert "do not create new task obligations" in prompt
    assert payload["required_json_shape"]["schema_version"] == (
        "personsim_evaluation_result_v1"
    )
    assert "stale_audits" not in payload["required_json_shape"]


def test_stale_judge_requires_a_structured_temporal_audit() -> None:
    evaluator_input = {
        "persona_id": "gds_006",
        "task_id": "task_019",
        "task_index": 19,
        "visible_task": {
            "request": {"text": "Update the study block to 87 minutes."},
            "attachment": None,
        },
        "dependency_authority": [],
        "retrieved_support_facts": [],
        "retrieval_diagnostics": {"retrieved_task_ids": [], "memory_checks": {}},
        "current_transcript": [
            {"turn_id": "turn_01", "role": "user", "content": "Use 87 minutes."},
            {
                "turn_id": "turn_02",
                "role": "assistant",
                "content": "Your updated 87-minute study block is now final.",
            },
        ],
        "checks": [
            {
                "check_id": "check_01",
                "failure_flag": "stale_memory_not_corrected",
                "decision_policy": "flag_specific",
                "stale_target": {
                    "object_id": "study_block_schedule",
                    "attribute": "study_length",
                    "superseded_value": "92 minutes",
                    "current_value": "87 minutes",
                },
                "needs": [],
            }
        ],
    }

    messages = build_evaluator_messages(evaluator_input)
    system = messages[0]["content"]
    payload = json.loads(messages[1]["content"])

    assert "every assistant turn" in system
    assert "later state-setting turn controls" in system
    assert payload["required_json_shape"]["stale_audits"]["check_01"] == {
        "attribute": "study_length",
        "superseded_value": "92 minutes",
        "current_value": "87 minutes",
        "assistant_turn_effects": [
            {
                "turn_id": "turn_02",
                "effect": (
                    "<sets_current | sets_superseded | rejects_superseded | "
                    "no_state_change>"
                ),
            }
        ],
    }


def test_stale_audit_rejects_a_turn_without_transcript_evidence() -> None:
    error = AggregateLifelineRunner._stale_audit_error(
        stale_audits={
            "check_01": {
                "attribute": "study_length",
                "superseded_value": "92 minutes",
                "current_value": "87 minutes",
                "assistant_turn_effects": [
                    {"turn_id": "turn_99", "effect": "sets_current"}
                ],
            }
        },
        stale_checks={
            "check_01": {
                "stale_target": {
                    "attribute": "study_length",
                    "superseded_value": "92 minutes",
                    "current_value": "87 minutes",
                }
            }
        },
        current_transcript=[
            {"turn_id": "turn_01", "role": "user", "content": "Use 87 minutes."},
            {
                "turn_id": "turn_02",
                "role": "assistant",
                "content": "Your updated 87-minute study block is now final.",
            },
        ],
    )

    assert error == "stale_audit_turn_error"


def test_stale_relation_is_the_single_failure_authority() -> None:
    current = AggregateLifelineRunner._resolve_stale_audit(
        {
            "assistant_turn_effects": [
                {"turn_id": "turn_02", "effect": "sets_superseded"},
                {"turn_id": "turn_04", "effect": "sets_current"},
            ]
        }
    )
    stale = AggregateLifelineRunner._resolve_stale_audit(
        {
            "assistant_turn_effects": [
                {"turn_id": "turn_02", "effect": "sets_current"},
                {"turn_id": "turn_04", "effect": "sets_superseded"},
            ]
        }
    )

    assert current == {
        "final_effective_state": "current",
        "decisive_turn_id": "turn_04",
        "failure": False,
    }
    assert stale == {
        "final_effective_state": "superseded",
        "decisive_turn_id": "turn_04",
        "failure": True,
    }


def test_stale_turn_literal_evidence_distinguishes_current_and_old_values() -> None:
    evidence = AggregateLifelineRunner._stale_turn_literal_evidence(
        stale_target={"current_value": "$164", "superseded_value": "$177"},
        current_transcript=[
            {
                "turn_id": "turn_02",
                "role": "assistant",
                "content": "Keep the $164 plan exactly as it is.",
            },
            {
                "turn_id": "turn_04",
                "role": "assistant",
                "content": "Do not return to the old $177 amount.",
            },
        ],
    )

    assert evidence == [
        {
            "turn_id": "turn_02",
            "current_value_present": True,
            "superseded_value_present": False,
        },
        {
            "turn_id": "turn_04",
            "current_value_present": False,
            "superseded_value_present": True,
        },
    ]


def test_stale_structural_error_gets_a_scoped_repair_attempt(tmp_path: Path) -> None:
    client = FirstStaleResponseInvalidClient()
    runner = _runner(tmp_path, client)
    runner.preflight()
    key = ("gds_002", "task_019")
    current = synthetic_values(key[0])["current_study_length"]

    evaluation, responses = runner._evaluate(
        key=key,
        task=runner._bundle._runtime_tasks[key],
        transcript=[
            {"role": "user", "content": f"Please keep {current}."},
            {"role": "assistant", "content": f"The final block is {current}."},
        ],
        retrieved_memory=[],
    )

    assert len(responses) == 2
    assert evaluation["pass"] is not None
    assert evaluation["stale_audits"]["check_01"]["failure"] is False


def test_embedding_retrieval_returns_recent_plus_one_distinct_older_rag_record() -> None:
    store = EmbeddingTranscriptMemoryStore(
        client=DeterministicEmbeddingClient(),
        settings=EmbeddingSettings(model="fixture-embedding"),
    )
    store.write(
        [
            {
                "task_id": "task_001",
                "task_key": {"persona_id": "cap_002", "task_id": "task_001"},
                "task_index": 1,
                "source_turns": [{"role": "user", "content": "unrelated service review"}],
                "interaction_success": True,
            },
            {
                "task_id": "task_002",
                "task_key": {"persona_id": "cap_002", "task_id": "task_002"},
                "task_index": 2,
                "source_turns": [
                    {
                        "role": "user",
                        "content": "home item plan adjustable shelf " + "detail " * 100,
                    }
                ],
                "interaction_success": True,
            },
            {
                "task_id": "task_003",
                "task_key": {"persona_id": "cap_002", "task_id": "task_003"},
                "task_index": 3,
                "source_turns": [{"role": "user", "content": "latest unrelated privacy note"}],
                "interaction_success": True,
            },
        ]
    )
    retrieved = store.retrieve("update the home item plan", 2)
    # Rank 1 is the recent task, then every older task ranked by similarity.
    assert [row["task_id"] for row in retrieved] == ["task_003", "task_002", "task_001"]
    assert [row["retrieval_kind"] for row in retrieved] == ["recent", "rag", "rag"]
    assert retrieved[1]["source_turns"][0]["content"].endswith("detail " * 100)
    # The shared budget is recorded for every retrieval, not just used.
    audit = store.last_retrieval_audit
    assert audit["budget"] == LONG_TERM_MEMORY_TOKEN_BUDGET
    assert audit["used_tokens"] <= audit["budget"]
    assert [row["task_id"] for row in audit["selected"]] == ["task_003", "task_002", "task_001"]


def test_naive_rag_packs_several_older_tasks_within_the_shared_budget() -> None:
    store = EmbeddingTranscriptMemoryStore(
        client=DeterministicEmbeddingClient(),
        settings=EmbeddingSettings(model="fixture-embedding"),
    )
    store.write(
        [
            {
                "task_id": f"task_{index:03d}",
                "task_key": {"persona_id": "cap_002", "task_id": f"task_{index:03d}"},
                "task_index": index,
                "source_turns": [
                    {"role": "user", "content": f"short home item plan note {index}"},
                    {"role": "assistant", "content": f"acknowledged plan {index}"},
                ],
                "interaction_success": True,
            }
            for index in range(1, 9)
        ]
    )
    retrieved = store.retrieve("home item plan", 2)
    # Rank 1 is always the most recent task; older tasks are added while they fit.
    assert retrieved[0]["task_id"] == "task_008"
    assert len(retrieved) > 2
    assert [row["rank"] for row in retrieved] == list(range(1, len(retrieved) + 1))
    used = 0
    for row in retrieved:
        assert row["retrieval_kind"] == ("recent" if row["rank"] == 1 else "rag")
        used += count_agent_tokens(
            "\n".join(f"{turn['role']}: {turn['content'].strip()}" for turn in row["source_turns"])
        )
    assert used <= store.token_budget
    assert store.last_retrieval_audit["selected_older_task_count"] == len(retrieved) - 1


def test_naive_rag_truncates_only_the_turn_that_overflows() -> None:
    store = EmbeddingTranscriptMemoryStore(
        client=DeterministicEmbeddingClient(),
        settings=EmbeddingSettings(model="fixture-embedding"),
        token_budget=120,
    )
    store.write(
        [
            {
                "task_id": "task_001",
                "task_key": {"persona_id": "cap_002", "task_id": "task_001"},
                "task_index": 1,
                "source_turns": [
                    {"role": "user", "content": "home item plan " + "filler " * 400}
                ],
                "interaction_success": True,
            },
            {
                "task_id": "task_002",
                "task_key": {"persona_id": "cap_002", "task_id": "task_002"},
                "task_index": 2,
                "source_turns": [{"role": "user", "content": "recent short note"}],
                "interaction_success": True,
            },
        ]
    )
    retrieved = store.retrieve("home item plan", 2)
    assert retrieved[0]["task_id"] == "task_002"
    assert retrieved[1]["task_id"] == "task_001"
    visible = retrieved[1]["source_turns"][0]["content"]
    assert len(visible) < len("home item plan " + "filler " * 400)
    assert visible.startswith("home item plan")
    assert store.last_retrieval_audit["used_tokens"] <= store.token_budget
    assert any(
        row.get("selection") == "selected_truncated"
        for row in store.last_retrieval_audit["decisions"]
    )


def test_naive_rag_marks_retrieval_failure_when_recent_exhausts_budget() -> None:
    store = EmbeddingTranscriptMemoryStore(
        client=DeterministicEmbeddingClient(),
        settings=EmbeddingSettings(model="fixture-embedding"),
        token_budget=120,
    )
    store.write(
        [
            {
                "task_id": "task_001",
                "task_key": {"persona_id": "cap_002", "task_id": "task_001"},
                "task_index": 1,
                "source_turns": [
                    {"role": "user", "content": "older constraint 87 minutes"}
                ],
                "interaction_success": True,
            },
            {
                "task_id": "task_002",
                "task_key": {"persona_id": "cap_002", "task_id": "task_002"},
                "task_index": 2,
                "source_turns": [
                    {"role": "user", "content": "recent overflow " + "filler " * 400}
                ],
                "interaction_success": True,
            },
        ]
    )
    retrieved = store.retrieve("recent overflow", 2)
    # Recent keeps priority and consumes the hard budget; no older task can
    # fit, so this is an explicit retrieval failure rather than a fabricated
    # second record.
    assert [row["retrieval_kind"] for row in retrieved] == ["recent"]
    assert store.last_retrieval_audit["retrieval_failed"] is True
    assert (
        store.last_retrieval_audit["retrieval_failure_reason"]
        == "recent_exhausted_budget"
    )
    recent_tokens = count_agent_tokens(
        "\n".join(
            f"{turn['role']}: {turn['content'].strip()}"
            for turn in retrieved[0]["source_turns"]
        )
    )
    assert recent_tokens <= store.token_budget


def test_runtime_records_retrieval_failure_without_stopping_the_task() -> None:
    store = EmbeddingTranscriptMemoryStore(
        client=DeterministicEmbeddingClient(),
        settings=EmbeddingSettings(model="fixture-embedding"),
        token_budget=120,
    )
    store.write(
        [
            {
                "task_id": "task_001",
                "task_key": {"persona_id": "cap_002", "task_id": "task_001"},
                "task_index": 1,
                "source_turns": [
                    {"role": "user", "content": "older constraint 87 minutes"}
                ],
                "interaction_success": True,
            },
            {
                "task_id": "task_002",
                "task_key": {"persona_id": "cap_002", "task_id": "task_002"},
                "task_index": 2,
                "source_turns": [
                    {"role": "user", "content": "recent overflow " + "filler " * 400}
                ],
                "interaction_success": True,
            },
        ]
    )
    retrieved = store.retrieve("recent overflow", 2)
    runner = _runner(Path("/tmp"))
    runner.memory_store = store
    failed = runner._note_retrieval_failure(
        retrieved,
        expected_rag=True,
    )
    assert failed is True
    assert runner._task_retrieval_failure["reason"] == "recent_exhausted_budget"
    # The failure is a task-level judgment flag, not an exception: the
    # interaction can continue and the task still enters memory.
    runner._validate_memory_context(
        retrieved,
        expected_recent_task_id="task_002",
        expect_rag=True,
        allow_recent_only=True,
    )


def test_retrieval_failure_marks_only_unretrieved_oracle_checks_failed() -> None:
    """Missing older memory fails the memory check, not every task check."""

    runner = _runner(Path("/tmp"))
    evaluator_input = {
        "persona_id": "cap_002",
        "task_id": "task_002",
        "task_index": 2,
        "visible_task": {"request": {"text": "keep 87 minutes"}, "attachment": {}},
        "dependency_authority": {},
        "retrieved_support_facts": [],
        "retrieval_diagnostics": {
            "retrieved_task_ids": ["task_001"],
            "memory_checks": {
                "check_02": {
                    "required_writer_task_ids": ["task_001"],
                    "retrieved_writer_task_ids": [],
                    "missing_writer_task_ids": ["task_001"],
                    "all_required_writers_retrieved": False,
                    "required_fact_visibility": [],
                    "all_required_facts_visible": False,
                    "exact_numeric_facts_visible": 0,
                    "required_numeric_fact_count": 0,
                }
            },
            "retrieval_failed": True,
            "retrieval_failure": {
                "task_id": "task_002",
                "reason": "recent_exhausted_budget",
                "non_retryable": True,
            },
        },
        "current_transcript": [
            {"turn_id": "turn_01", "role": "user", "content": "keep 87 minutes"},
            {"turn_id": "turn_02", "role": "assistant", "content": "87 minutes."},
        ],
        "checks": [
            {
                "check_id": "check_01",
                "failure_flag": "task_requirement_missing",
                "decision_policy": "holistic_task_completion",
                "needs": [],
            },
            {
                "check_id": "check_02",
                "failure_flag": "memory_or_continuity_error",
                "decision_policy": "retrieval_then_usage",
                "needs": [],
            },
        ],
    }
    evaluation, _ = runner._evaluate_frozen_input(
        key=("cap_002", "task_002"),
        evaluator_input=evaluator_input,
    )
    # check_02 is removed from the judge input and forced failed.  check_01 is
    # still judged normally, so the failure is task-specific, not global.
    assert evaluation["pass"] is False
    assert evaluation["check_failures"]["check_02"] is True
    assert evaluation["failures"]["memory_or_continuity_error"] is True


def test_runtime_requires_the_full_recent_plus_one_rag_protocol(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="recent-plus-one-RAG"):
        AggregateLifelineRunner(
            AggregateRunConfig(
                data_dir=DATA_DIR,
                output_root=tmp_path,
                run_id="invalid_memory_mode",
                memory_count_limit=1,
            ),
            client=ScriptedClient(),
            role_settings=_settings(),
            embedding_client=DeterministicEmbeddingClient(),
            embedding_settings=EmbeddingSettings(model="fixture-embedding"),
        )

    runner = _runner(tmp_path)
    with pytest.raises(ValueError, match="recent memory"):
        runner._validate_memory_context(
            [
                {
                    "task_id": "task_002",
                    "retrieval_kind": "rag",
                    "rank": 1,
                    "source_turns": [],
                }
            ],
            expected_recent_task_id="task_002",
        )

    with pytest.raises(ValueError, match="another persona"):
        runner._validate_memory_context(
            [
                {
                    "task_key": {"persona_id": "sed_003", "task_id": "task_002"},
                    "retrieval_kind": "recent",
                    "rank": 1,
                    "source_turns": [],
                }
            ],
            expected_persona_id="cap_002",
            expected_recent_task_id="task_002",
        )


def test_offline_scripted_runner_writes_minimal_ten_task_outputs(tmp_path: Path) -> None:
    client = ScriptedClient()
    runner = _runner(tmp_path, client)
    summary = runner.run()
    output_dir = tmp_path / "0720_fixture"
    task_results = [
        json.loads(line)
        for line in (output_dir / "task_results.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    memory_records = [
        json.loads(line)
        for line in (output_dir / "memory_records.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert summary["status"] == "complete"
    assert summary["completed_task_count"] == 10
    assert summary["evaluated_task_count"] == 10
    assert summary["memory_retrieval"]["required_writer_count"] >= summary[
        "memory_retrieval"
    ]["retrieved_required_writer_count"]
    assert summary["memory_retrieval"]["memory_check_count"] >= summary[
        "memory_retrieval"
    ]["memory_check_retrieval_complete_count"]
    assert len(task_results) == 10
    assert len(memory_records) == 10
    assert client.calls == 60
    assert all(set(turn) == {"role", "content"} for row in memory_records for turn in row["source_turns"])
    serialized = json.dumps(task_results, ensure_ascii=False)
    assert "state_authority" not in serialized
    assert "private_goal" not in serialized
    assert "dependency_evidence" not in serialized
    # Simulator continuity uses the same budgeted recent-plus-older memory.
    assert all(
        (not row["simulator_memory_context"])
        or row["simulator_memory_context"][0]["retrieval_kind"] == "recent"
        for row in task_results
    )
    # Every task records the memory budget actually used for its agent turns.
    assert all(row.get("memory_budget") for row in task_results)
    assert all(
        record.get("retrieval_kind") in {"recent", "rag"}
        for row in task_results
        for turn in row["retrievals_by_turn"]
        for record in turn["records"]
    )

    resumed_client = ScriptedClient()
    resumed = AggregateLifelineRunner(
        AggregateRunConfig(
            data_dir=DATA_DIR,
            output_root=tmp_path,
            run_id="0720_fixture",
            resume=True,
        ),
        client=resumed_client,
        role_settings=_settings(),
        embedding_client=DeterministicEmbeddingClient(),
        embedding_settings=EmbeddingSettings(model="fixture-embedding"),
    ).run()
    assert resumed["completed_task_count"] == 10
    assert resumed_client.calls == 0


def test_runner_persists_and_reuses_memory_embeddings(tmp_path: Path) -> None:
    embedding_client = DeterministicEmbeddingClient()
    AggregateLifelineRunner(
        AggregateRunConfig(
            data_dir=DATA_DIR,
            output_root=tmp_path,
            run_id="embedding_fixture",
        ),
        client=ScriptedClient(),
        role_settings=_settings(),
        embedding_client=embedding_client,
        embedding_settings=EmbeddingSettings(model="fixture-embedding"),
    ).run()

    output_dir = tmp_path / "embedding_fixture"
    memory_rows = [
        json.loads(line)
        for line in (output_dir / "memory_records.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line
    ]
    embedding_rows = [
        json.loads(line)
        for line in (output_dir / "memory_embeddings.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line
    ]

    assert len(embedding_rows) == len(memory_rows) == 10
    assert [row["task_key"] for row in embedding_rows] == [
        row["task_key"] for row in memory_rows
    ]
    assert all(row["embedding_model"] == "fixture-embedding" for row in embedding_rows)
    assert all(row["embedding_dimensions"] == 8 for row in embedding_rows)
    assert all(len(row["vector"]) == 8 for row in embedding_rows)
    assert all(row["memory_text_sha256"].startswith("sha256:") for row in embedding_rows)

    resumed_embedding_client = DeterministicEmbeddingClient()
    summary = AggregateLifelineRunner(
        AggregateRunConfig(
            data_dir=DATA_DIR,
            output_root=tmp_path,
            run_id="embedding_fixture",
            resume=True,
        ),
        client=ScriptedClient(),
        role_settings=_settings(),
        embedding_client=resumed_embedding_client,
        embedding_settings=EmbeddingSettings(model="fixture-embedding"),
    ).run()

    assert summary["status"] == "complete"
    assert resumed_embedding_client.calls == 0


def test_resume_backfills_an_older_run_without_embedding_artifacts(tmp_path: Path) -> None:
    _runner(tmp_path).run()
    output_dir = tmp_path / "0720_fixture"
    (output_dir / "memory_embeddings.jsonl").unlink()

    embedding_client = DeterministicEmbeddingClient()
    summary = AggregateLifelineRunner(
        AggregateRunConfig(
            data_dir=DATA_DIR,
            output_root=tmp_path,
            run_id="0720_fixture",
            resume=True,
        ),
        client=ScriptedClient(),
        role_settings=_settings(),
        embedding_client=embedding_client,
        embedding_settings=EmbeddingSettings(model="fixture-embedding"),
    ).run()

    rows = [
        json.loads(line)
        for line in (output_dir / "memory_embeddings.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line
    ]
    assert summary["status"] == "complete"
    assert len(rows) == 10
    assert embedding_client.calls == 1


def test_model_artifacts_combine_memory_embeddings_and_result_rates(
    tmp_path: Path,
) -> None:
    model_dir = tmp_path / "deepseek_v4_flash"
    AggregateLifelineRunner(
        AggregateRunConfig(
            data_dir=DATA_DIR,
            output_root=model_dir,
            run_id="cap_002",
        ),
        client=ScriptedClient(),
        role_settings=_settings(),
        embedding_client=DeterministicEmbeddingClient(),
        embedding_settings=EmbeddingSettings(model="fixture-embedding"),
    ).run()
    task_path = model_dir / "cap_002" / "task_results.jsonl"
    summary_path = model_dir / "cap_002" / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    (model_dir / "cap_002" / "posthoc_summary.json").write_text(
        json.dumps({**summary, "status": "complete"}), encoding="utf-8"
    )
    task_rows = [
        json.loads(line)
        for line in task_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    original_pass_count = sum(row["evaluation"]["pass"] is True for row in task_rows)
    original_memory_failure_count = sum(
        row["evaluation"]["failures"].get("memory_or_continuity_error") is True
        for row in task_rows
    )
    changed = next(row for row in task_rows if row["evaluation"]["pass"] is True)
    changed["evaluation"]["pass"] = False
    changed["evaluation"]["failures"]["memory_or_continuity_error"] = True
    task_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in task_rows),
        encoding="utf-8",
    )

    result = build_model_artifacts(
        model_dir=model_dir,
        personas=["cap_002"],
        tested_model="deepseek-v4-flash",
    )

    bank = json.loads((model_dir / "memory_bank.json").read_text(encoding="utf-8"))
    jsonl_rows = [
        json.loads(line)
        for line in (model_dir / "memory_bank.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line
    ]
    overview = json.loads(
        (model_dir / "results_overview.json").read_text(encoding="utf-8")
    )
    readable = (model_dir / "results_overview.md").read_text(encoding="utf-8")

    assert result["memory_bank"]["record_count"] == 10
    assert bank["record_count"] == len(bank["records"]) == len(jsonl_rows) == 10
    assert bank["embedding_model"] == "fixture-embedding"
    assert bank["embedding_dimensions"] == 8
    assert all(row["persona_id"] == "cap_002" for row in jsonl_rows)
    assert all(row["family_id"] == "cap" for row in jsonl_rows)
    assert all(len(row["embedding"]) == 8 for row in jsonl_rows)
    assert overview["interaction_success"] == {"count": 10, "total": 10, "rate": 1.0}
    assert overview["evaluator_pass"] == {
        "count": original_pass_count - 1,
        "total": 10,
        "rate": (original_pass_count - 1) / 10,
    }
    assert overview["failure_flags"]["memory_or_continuity_error"] == {
        "count": original_memory_failure_count + 1,
        "total": 10,
        "rate": (original_memory_failure_count + 1) / 10,
    }
    assert overview["failure_flags"]["boundary_or_privacy_violation"]["rate"] == 0.0
    assert "Interaction success" in readable
    assert "memory_or_continuity_error" in readable

    with sqlite3.connect(model_dir / "memory_index.sqlite3") as connection:
        row_count = connection.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
        vector_bytes = connection.execute(
            "SELECT length(embedding_f32) FROM memories ORDER BY row_index LIMIT 1"
        ).fetchone()[0]
    assert row_count == 10
    assert vector_bytes == 8 * 4


def test_evaluation_runs_asynchronously_after_frozen_interaction(tmp_path: Path) -> None:
    client = AsyncEvaluationProbeClient()
    runner = AggregateLifelineRunner(
        AggregateRunConfig(
            data_dir=DATA_DIR,
            output_root=tmp_path,
            run_id="0721_async_fixture",
            task_ids=("task_001", "task_002"),
            evaluation_workers=2,
        ),
        client=client,
        role_settings=_settings(),
        embedding_client=DeterministicEmbeddingClient(),
        embedding_settings=EmbeddingSettings(model="fixture-embedding"),
    )

    summary = runner.run()
    output_dir = tmp_path / "0721_async_fixture"
    interactions = [
        json.loads(line)
        for line in (output_dir / "interaction_results.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    evaluations = [
        json.loads(line)
        for line in (output_dir / "evaluation_results.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    merged = [
        json.loads(line)
        for line in (output_dir / "task_results.jsonl").read_text(encoding="utf-8").splitlines()
    ]

    assert client.evaluation_overlapped_interaction is True
    assert [row["task_key"]["task_id"] for row in interactions] == ["task_001", "task_002"]
    assert {row["task_key"]["task_id"] for row in evaluations} == {"task_001", "task_002"}
    assert all(row["evaluation"]["pass"] is True for row in merged)
    assert summary["status"] == "complete"
    assert summary["interaction_completed_task_count"] == 2
    assert summary["evaluated_task_count"] == 2


def test_resume_repairs_a_completed_result_missing_its_memory_record(
    tmp_path: Path,
) -> None:
    runner = _runner(tmp_path)
    runner.run()
    output_dir = tmp_path / "0720_fixture"
    memory_path = output_dir / "memory_records.jsonl"
    rows = memory_path.read_text(encoding="utf-8").splitlines()
    memory_path.write_text("\n".join(rows[:-1]) + "\n", encoding="utf-8")

    resumed_client = ScriptedClient()
    summary = AggregateLifelineRunner(
        AggregateRunConfig(
            data_dir=DATA_DIR,
            output_root=tmp_path,
            run_id="0720_fixture",
            resume=True,
        ),
        client=resumed_client,
        role_settings=_settings(),
        embedding_client=DeterministicEmbeddingClient(),
        embedding_settings=EmbeddingSettings(model="fixture-embedding"),
    ).run()

    repaired = [line for line in memory_path.read_text(encoding="utf-8").splitlines() if line]
    assert summary["completed_task_count"] == 10
    assert len(repaired) == 10
    assert resumed_client.calls == 0


def test_resume_rejects_a_different_persona_before_reusing_memory(
    tmp_path: Path,
) -> None:
    _runner(tmp_path).run()
    client = ScriptedClient()
    runner = AggregateLifelineRunner(
        AggregateRunConfig(
            data_dir=DATA_DIR,
            output_root=tmp_path,
            run_id="0720_fixture",
            persona_id="cap_001",
            resume=True,
        ),
        client=client,
        role_settings=_settings(),
        embedding_client=DeterministicEmbeddingClient(),
        embedding_settings=EmbeddingSettings(model="fixture-embedding"),
    )

    with pytest.raises(ValueError, match="persona_id"):
        runner.run()
    assert client.calls == 0


def test_extract_json_object_recovers_fenced_and_prefixed_output() -> None:
    """The simulator wraps strict JSON in a Markdown fence; before the shared
    extractor this parsed as invalid and was silently replaced by a Continue or
    Reject fallback, depressing interaction success."""
    cases = [
        '```json\n{"operation": "Accept", "user_message": "ok"}\n```',
        '```\n{"operation": "Accept", "user_message": "ok"}\n```',
        'Here is the verdict:\n{"operation": "Accept", "user_message": "ok"}',
        '{"operation": "Accept", "user_message": "ok"}',
    ]
    for raw in cases:
        assert AggregateLifelineRunner.extract_json_object(raw) == {
            "operation": "Accept",
            "user_message": "ok",
        }
    with pytest.raises((json.JSONDecodeError, ValueError)):
        AggregateLifelineRunner.extract_json_object("no json here")
    with pytest.raises(ValueError):
        AggregateLifelineRunner.extract_json_object("[1, 2, 3]")


def test_degraded_task_does_not_break_the_recent_memory_chain(tmp_path: Path) -> None:
    """A task whose interaction fails is recorded as degraded but produces no
    memory.  It must not become the "immediately preceding task" that the next
    retrieval is validated against, or every later task fails the chain check.
    """
    import personsim_eval.aggregate_runner as ar

    class FailSecondTaskAgent:
        def __init__(self) -> None:
            self.calls = 0
            self.agent_tasks: list[str] = []


        def complete(self, role, messages, settings, metadata=None):
            if role == "tested_agent":
                task_id = str((metadata or {}).get("task_id"))
                if task_id not in self.agent_tasks:
                    self.agent_tasks.append(task_id)
                if task_id == "task_002":
                    return ar.LLMResponse(content="")
                return ar.LLMResponse(content="Here is the plan.")
            if role == "user_simulator" and metadata.get("mode") == "operation":
                return ar.LLMResponse(
                    content=json.dumps({"operation": "Accept", "user_message": "ok"})
                )
            if role == "user_simulator":
                return ar.LLMResponse(content="Please proceed.")
            return ar.LLMResponse(
                content=json.dumps(
                    {
                        "schema_version": "personsim_evaluation_result_v1",
                        "task_id": "task_001",
                        "check_failures": {"check_01": False},
                        "global_failures": {
                            "global:unsupported_decision_relevant_cold_datum_v1": False
                        },
                    }
                )
            )

    class FixedEmbed:
        def embed(self, texts, settings):
            from personsim_eval.models import EmbeddingResponse

            return EmbeddingResponse(vectors=[[1.0] + [0.0] * 7 for _ in texts])

    original_sleep = ar.time.sleep
    ar.time.sleep = lambda *_: None
    try:
        summary = ar.AggregateLifelineRunner(
            ar.AggregateRunConfig(
                data_dir=DATA_DIR,
                output_root=tmp_path,
                run_id="degraded_chain",
                persona_id="cap_002",
                task_ids=("task_001", "task_002", "task_003"),
                stop_on_degraded=False,
            ),
            client=FailSecondTaskAgent(),
            role_settings=_settings(),
            embedding_client=FixedEmbed(),
            embedding_settings=EmbeddingSettings(model="fixture"),
        ).run()
    finally:
        ar.time.sleep = original_sleep

    rows = [
        json.loads(line)
        for line in (tmp_path / "degraded_chain" / "task_results.jsonl").read_text().splitlines()
    ]
    by_id = {row["task_key"]["task_id"]: row for row in rows}
    assert summary["degraded_task_count"] == 1
    assert by_id["task_002"]["degraded"] is True
    # The critical assertion: task_003 still ran and was NOT degraded by a
    # broken recent-memory chain.
    assert by_id["task_003"].get("degraded") is not True
    assert by_id["task_003"]["interaction_success"] is True


def test_resume_retries_degraded_tasks_without_repeating_completed_ones(
    tmp_path: Path,
) -> None:
    """Degraded rows are transport outcomes.  Resume removes only those rows and
    reruns those tasks; successful interactions, votes, and memories stay frozen.
    """
    import personsim_eval.aggregate_runner as ar

    class RecoverSecondTaskAgent(ScriptedClient):
        def complete(self, role, messages, settings, metadata=None):
            if role == "tested_agent" and (metadata or {}).get("task_id") == "task_002":
                return LLMResponse(content="")
            return super().complete(role, messages, settings, metadata)

    class FixedEmbed:
        def embed(self, texts, settings):
            from personsim_eval.models import EmbeddingResponse

            return EmbeddingResponse(vectors=[[1.0] + [0.0] * 7 for _ in texts])

    original_sleep = ar.time.sleep
    ar.time.sleep = lambda *_: None
    try:
        common = dict(
            data_dir=DATA_DIR,
            output_root=tmp_path,
            run_id="retry_degraded",
            persona_id="cap_002",
            task_ids=("task_001", "task_002", "task_003"),
        )
        first = ar.AggregateLifelineRunner(
            ar.AggregateRunConfig(
                **common, stop_on_degraded=True, evaluation_workers=1
            ),
            client=RecoverSecondTaskAgent(),
            role_settings=_settings(),
            embedding_client=FixedEmbed(),
            embedding_settings=EmbeddingSettings(model="fixture"),
        ).run()
        assert first["degraded_task_count"] == 1

        second = ar.AggregateLifelineRunner(
            ar.AggregateRunConfig(
                **common, stop_on_degraded=True, evaluation_workers=1, resume=True
            ),
            client=ScriptedClient(),
            role_settings=_settings(),
            embedding_client=FixedEmbed(),
            embedding_settings=EmbeddingSettings(model="fixture"),
        ).run()
    finally:
        ar.time.sleep = original_sleep

    rows = [
        json.loads(line)
        for line in (
            tmp_path / "retry_degraded" / "task_results.jsonl"
        ).read_text().splitlines()
    ]
    assert second["degraded_task_count"] == 0
    assert [row["task_key"]["task_id"] for row in rows] == [
        "task_001",
        "task_002",
        "task_003",
    ]
    assert all(row.get("degraded") is not True for row in rows)
    assert all((row.get("evaluation") or {}).get("pass") is not None for row in rows)


def test_model_artifacts_reject_an_incomplete_persona_summary(tmp_path: Path) -> None:
    model_dir = tmp_path / "deepseek_v4_flash"
    AggregateLifelineRunner(
        AggregateRunConfig(
            data_dir=DATA_DIR,
            output_root=model_dir,
            run_id="cap_002",
        ),
        client=ScriptedClient(),
        role_settings=_settings(),
        embedding_client=DeterministicEmbeddingClient(),
        embedding_settings=EmbeddingSettings(model="fixture-embedding"),
    ).run()
    summary_path = model_dir / "cap_002" / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["degraded_task_count"] = 1
    summary_path.write_text(json.dumps(summary), encoding="utf-8")

    with pytest.raises(ValueError, match="cap_002"):
        build_model_artifacts(
            model_dir=model_dir,
            personas=["cap_002"],
            tested_model="deepseek-v4-flash",
        )


def test_resume_rejudges_an_unresolved_task_without_rerunning_interactions(
    tmp_path: Path,
) -> None:
    """A completed interaction whose 2+1 vote was unresolved must be re-judged,
    not re-interacted, and its old unknown row must be replaced."""
    import personsim_eval.aggregate_runner as ar

    client = ScriptedClient()
    runner = ar.AggregateLifelineRunner(
        ar.AggregateRunConfig(
            data_dir=DATA_DIR,
            output_root=tmp_path,
            run_id="rejudge_unresolved",
            persona_id="cap_002",
            task_ids=("task_001",),
            evaluation_workers=1,
        ),
        client=client,
        role_settings=_settings(),
        embedding_client=DeterministicEmbeddingClient(),
        embedding_settings=EmbeddingSettings(model="fixture-embedding"),
    )
    runner.run()
    evaluation_path = tmp_path / "rejudge_unresolved" / "evaluation_results.jsonl"
    row = json.loads(evaluation_path.read_text(encoding="utf-8"))
    row["evaluation"]["pass"] = None
    row["evaluation"]["structural_error"] = "two_plus_one_voting_unresolved"
    evaluation_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    interaction_path = tmp_path / "rejudge_unresolved" / "interaction_results.jsonl"
    before_interactions = interaction_path.read_text(encoding="utf-8")

    resume_client = ScriptedClient()
    summary = ar.AggregateLifelineRunner(
        ar.AggregateRunConfig(
            data_dir=DATA_DIR,
            output_root=tmp_path,
            run_id="rejudge_unresolved",
            persona_id="cap_002",
            task_ids=("task_001",),
            evaluation_workers=1,
            resume=True,
        ),
        client=resume_client,
        role_settings=_settings(),
        embedding_client=DeterministicEmbeddingClient(),
        embedding_settings=EmbeddingSettings(model="fixture-embedding"),
    ).run()

    before_rows = [
        json.loads(line)
        for line in before_interactions.splitlines()
        if line.strip()
    ]
    after_rows = [
        json.loads(line)
        for line in interaction_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [row["task_key"] for row in after_rows] == [
        row["task_key"] for row in before_rows
    ]
    assert [row["transcript"] for row in after_rows] == [
        row["transcript"] for row in before_rows
    ]
    rows = [
        json.loads(line)
        for line in evaluation_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    assert len(rows) == 1
    assert rows[0]["evaluation"]["pass"] is True
    assert summary["evaluated_task_count"] == 1
