from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from personsim_eval.models import RoleSettings


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_lifelong_phase1_campaign.py"


def _runner_module():
    spec = importlib.util.spec_from_file_location("lifelong_phase1_campaign", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_role_semaphore_only_wraps_deepseek_pro() -> None:
    module = _runner_module()
    semaphore = module.threading.BoundedSemaphore(1)
    client = module.RoleSemaphoreClient(seed=1, pro_semaphore=semaphore)
    calls: list[str] = []

    class FakeClient:
        calls = 0

        def complete(self, role, messages, settings, metadata):
            calls.append(settings.model)
            return "ok"

    client._client = FakeClient()
    gpt_settings = RoleSettings(role="user_simulator", model="gpt-4o-mini")
    pro_settings = RoleSettings(role="evaluator", model="deepseek-v4-pro")

    assert client.complete("user_simulator", [], gpt_settings) == "ok"
    assert client.complete("evaluator", [], pro_settings) == "ok"
    assert calls == ["gpt-4o-mini", "deepseek-v4-pro"]


def test_new_campaign_freezes_gpt_simulator_without_existing_root(
    tmp_path: Path, monkeypatch
) -> None:
    module = _runner_module()
    config_path = tmp_path / "api.local.md"
    config_path.write_text(
        "\n".join(
            (
                "[deepseek]",
                'api_key = "test-1"',
                'base_url = "https://deepseek.invalid/v1"',
                "[chatanywhere_pool]",
                'base_url = "https://relay.invalid/v1"',
                *[f'key_{index:02d} = "relay-{index}"' for index in range(1, 6)],
            )
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        module,
        "_run_models_jointly",
        lambda **kwargs: [
            {
                "slug": spec["slug"],
                "status": "run_complete",
                "tested_agent_model": spec["tested_model"],
                "blocking_personas": [],
            }
            for spec in kwargs["model_specs"]
        ],
    )
    root = tmp_path / "campaign"

    assert module.main(
        [
            "--phase-root",
            str(root),
            "--api-config",
            str(config_path),
            "--model",
            "deepseek_v4_flash",
            "--parallel-models",
            "1",
            "--pro-concurrency",
            "20",
            "--user-simulator-model",
            "gpt-4o-mini",
        ]
    ) == 0

    protocol = json.loads((root / "formal_protocol.json").read_text(encoding="utf-8"))
    schedule = json.loads((root / "execution_schedule_v3.json").read_text(encoding="utf-8"))
    assert protocol["user_simulator_model"] == "gpt-4o-mini"
    assert protocol["evaluator_model"] == "dashscope.deepseek-v4.1-flash-1017"
    assert protocol["evaluation_strategy"] == "2plus1"
    assert protocol["secondary_evaluator_model"] == "dashscope.kimi-k3.1-pro"
    assert protocol["temperature"] == 0.0
    assert schedule["global_deepseek_pro_concurrency"] == 20


def test_campaign_freezes_model_specific_persona_exclusions(
    tmp_path: Path, monkeypatch
) -> None:
    module = _runner_module()
    config_path = tmp_path / "api.local.md"
    config_path.write_text(
        "\n".join(
            (
                "[deepseek]",
                'api_key = "test-1"',
                'base_url = "https://deepseek.invalid/v1"',
                "[chatanywhere_pool]",
                'base_url = "https://relay.invalid/v1"',
                *[f'key_{index:02d} = "relay-{index}"' for index in range(1, 6)],
            )
        )
        + "\n",
        encoding="utf-8",
    )
    captured: dict[str, list[str]] = {}

    def fake_joint(**kwargs):
        results = []
        for spec in kwargs["model_specs"]:
            captured[spec["slug"]] = list(spec["personas"])
            results.append(
                {
                    "slug": spec["slug"],
                    "status": "run_complete",
                    "tested_agent_model": spec["tested_model"],
                    "blocking_personas": [],
                }
            )
        return results

    monkeypatch.setattr(module, "_run_models_jointly", fake_joint)
    root = tmp_path / "campaign"
    assert module.main(
        [
            "--phase-root",
            str(root),
            "--api-config",
            str(config_path),
            "--parallel-models",
            "4",
            "--exclude-persona",
            "deepseek_v4_flash:cap_004",
        ]
    ) == 0

    protocol = json.loads((root / "formal_protocol.json").read_text(encoding="utf-8"))
    assert protocol["excluded_personas_by_model"]["deepseek_v4_flash"] == ["cap_004"]
    assert len(captured["deepseek_v4_flash"]) == 19
    assert "cap_004" not in captured["deepseek_v4_flash"]
    assert all(len(personas) == 20 for slug, personas in captured.items() if slug != "deepseek_v4_flash")


def test_persona_success_requires_a_complete_summary() -> None:
    from personsim_eval.phase1_campaign import persona_run_complete

    assert persona_run_complete(
        {
            "status": "run_complete",
            "selected_task_count": 50,
            "completed_task_count": 50,
            "degraded_task_count": 0,
        }
    )
    for override in (
        {"status": "degraded"},
        {"completed_task_count": 26},
        {"degraded_task_count": 1},
    ):
        assert not persona_run_complete(
            {
                "status": "run_complete",
                "selected_task_count": 50,
                "completed_task_count": 50,
                "degraded_task_count": 0,
                **override,
            }
        )


def test_fair_scheduler_keeps_five_slots_and_retries_only_failed_personas(
    tmp_path: Path, monkeypatch
) -> None:
    module = _runner_module()
    personas = [f"p{index}" for index in range(6)]
    attempts = {persona: 0 for persona in personas}
    active = 0
    peak = 0
    lock = module.threading.Lock()
    first_wave = module.threading.Barrier(5)

    def fake_run_persona(**kwargs):
        nonlocal active, peak
        persona = kwargs["persona_id"]
        with lock:
            active += 1
            peak = max(peak, active)
            attempts[persona] += 1
            attempt = attempts[persona]
        if attempt == 1 and persona != "p5":
            first_wave.wait(timeout=30)
        with lock:
            active -= 1
        return {
            "persona_id": persona,
            "success": not (persona in {"p0", "p1"} and attempt == 1),
            "elapsed_seconds": 0.02,
        }

    monkeypatch.setattr(module, "_run_persona", fake_run_persona)
    manifest = {
        "personas": {
            persona: {"status": "pending", "attempt_count": 0}
            for persona in personas
        }
    }
    rows = module._run_fair_level(
        concurrency=5,
        pending=personas,
        personas=personas,
        model_dir=tmp_path,
        tested_model="fixture",
        user_simulator_model="fixture",
        pool_keys=["k"],
        pool_url="https://fixture.invalid",
        deepseek_key="k",
        deepseek_url="https://fixture.invalid",
        runtime_hash="x",
        eval_hash="y",
        model_manifest=manifest,
        event_path=tmp_path / "campaign_events.jsonl",
        event_lock=module.threading.Lock(),
        pro_semaphore=module.threading.BoundedSemaphore(10),
        evaluator_model="fixture",
        evaluation_strategy="2plus1",
        secondary_evaluator_model="fixture2",
        simulator_semaphore=None,
        max_attempts=3,
    )

    assert peak == 5
    assert all(row["success"] for row in rows)
    assert attempts["p0"] == attempts["p1"] == 2
    assert all(
        manifest["personas"][persona]["status"] == "complete"
        for persona in personas
    )


def test_fair_scheduler_blocks_a_persona_at_its_own_attempt_cap(
    tmp_path: Path, monkeypatch
) -> None:
    module = _runner_module()
    personas = ["bad", "good"]
    attempts = {"bad": 0, "good": 1}

    def fake_run_persona(**kwargs):
        persona = kwargs["persona_id"]
        attempts[persona] += 1
        return {
            "persona_id": persona,
            "success": persona != "bad",
            "elapsed_seconds": 0.0,
        }

    monkeypatch.setattr(module, "_run_persona", fake_run_persona)
    manifest = {
        "personas": {
            persona: {"status": "pending", "attempt_count": attempts[persona]}
            for persona in personas
        }
    }
    rows = module._run_fair_level(
        concurrency=5,
        pending=personas,
        personas=personas,
        model_dir=tmp_path,
        tested_model="fixture",
        user_simulator_model="fixture",
        pool_keys=["k"],
        pool_url="https://fixture.invalid",
        deepseek_key="k",
        deepseek_url="https://fixture.invalid",
        runtime_hash="x",
        eval_hash="y",
        model_manifest=manifest,
        event_path=tmp_path / "campaign_events.jsonl",
        event_lock=module.threading.Lock(),
        pro_semaphore=module.threading.BoundedSemaphore(10),
        evaluator_model="fixture",
        evaluation_strategy="2plus1",
        secondary_evaluator_model="fixture2",
        simulator_semaphore=None,
        max_attempts=2,
    )

    assert manifest["personas"]["good"]["status"] == "complete"
    assert manifest["personas"]["bad"]["status"] == "blocked"
    assert any(row.get("blocked_at_attempt") == 2 for row in rows)


def test_joint_scheduler_fills_slots_from_next_model(
    tmp_path: Path, monkeypatch
) -> None:
    module = _runner_module()
    events: list[tuple[str, str, int]] = []
    active = 0
    peak = 0
    lock = module.threading.Lock()
    first_wave = module.threading.Barrier(4)

    def fake_run_persona(**kwargs):
        nonlocal active, peak
        model = kwargs["tested_model"]
        persona = kwargs["persona_id"]
        with lock:
            active += 1
            peak = max(peak, active)
            events.append((model, persona, active))
        first_wave.wait(timeout=30)
        with lock:
            active -= 1
        return {
            "persona_id": persona,
            "success": True,
            "elapsed_seconds": 0.05,
        }

    monkeypatch.setattr(module, "_run_persona", fake_run_persona)
    specs = [
        {
            "slug": "model_a",
            "tested_model": "model-a",
            "model_dir": str(tmp_path / "models" / "model_a"),
            "personas": ["a1", "a2"],
            "persona_index": {"a1": 0, "a2": 1},
            "pool_keys": ["ka"],
            "pool_url": "https://a.invalid",
            "embedding_settings": None,
            "deepseek_key": "ka",
            "deepseek_url": "https://a.invalid",
        },
        {
            "slug": "model_b",
            "tested_model": "model-b",
            "model_dir": str(tmp_path / "models" / "model_b"),
            "personas": ["b1", "b2"],
            "persona_index": {"b1": 0, "b2": 1},
            "pool_keys": ["kb"],
            "pool_url": "https://b.invalid",
            "embedding_settings": None,
            "deepseek_key": "kb",
            "deepseek_url": "https://b.invalid",
        },
    ]
    results = module._run_models_jointly(
        concurrency=4,
        model_specs=specs,
        phase_root=tmp_path,
        user_simulator_model="sim",
        protocol_sha256="p",
        pool_keys=["fallback"],
        pool_urls={},
        deepseek_key="d",
        deepseek_url="https://d.invalid",
        runtime_hash="r",
        eval_hash="e",
        pro_semaphore=module.threading.BoundedSemaphore(10),
        evaluator_model="judge",
        evaluation_strategy="2plus1",
        secondary_evaluator_model="judge2",
        simulator_semaphore=None,
        run_only=True,
        max_attempts=2,
        reset_persona_attempts=False,
    )

    assert peak == 4
    assert {model for model, _, _ in events} == {"model-a", "model-b"}
    assert all(row["status"] == "run_complete" for row in results)
    # model_b starts while model_a still has work, not after a model barrier
    first_a = min(index for index, row in enumerate(events) if row[0] == "model-a")
    first_b = min(index for index, row in enumerate(events) if row[0] == "model-b")
    assert first_b in {2, 3}


def test_joint_scheduler_uses_each_models_own_credentials(
    tmp_path: Path, monkeypatch
) -> None:
    module = _runner_module()
    used: list[tuple[str, str]] = []

    def fake_run_persona(**kwargs):
        used.append((kwargs["tested_model"], kwargs["pool_key"]))
        return {
            "persona_id": kwargs["persona_id"],
            "success": True,
            "elapsed_seconds": 0.0,
        }

    monkeypatch.setattr(module, "_run_persona", fake_run_persona)
    specs = [
        {
            "slug": "ds",
            "tested_model": "DS",
            "model_dir": str(tmp_path / "ds"),
            "personas": ["a"],
            "persona_index": {"a": 0},
            "pool_keys": ["ds-key"],
            "pool_url": "https://evamux.invalid",
            "embedding_settings": None,
            "deepseek_key": "ds-key",
            "deepseek_url": "https://evamux.invalid",
        },
        {
            "slug": "gpt",
            "tested_model": "GPT",
            "model_dir": str(tmp_path / "gpt"),
            "personas": ["b"],
            "persona_index": {"b": 0},
            "pool_keys": ["chatanywhere-key"],
            "pool_url": "https://chatanywhere.invalid",
            "embedding_settings": None,
            "deepseek_key": "ds-key",
            "deepseek_url": "https://evamux.invalid",
        },
    ]
    module._run_models_jointly(
        concurrency=2,
        model_specs=specs,
        phase_root=tmp_path,
        user_simulator_model="sim",
        protocol_sha256="p",
        pool_keys=["fallback-key"],
        pool_urls={},
        deepseek_key="fallback-key",
        deepseek_url="https://fallback.invalid",
        runtime_hash="r",
        eval_hash="e",
        pro_semaphore=module.threading.BoundedSemaphore(10),
        evaluator_model="judge",
        evaluation_strategy="2plus1",
        secondary_evaluator_model="judge2",
        simulator_semaphore=None,
        run_only=True,
        max_attempts=2,
        reset_persona_attempts=False,
    )
    assert ("DS", "ds-key") in used
    assert ("GPT", "chatanywhere-key") in used
    assert ("GPT", "fallback-key") not in used


def test_joint_scheduler_retries_failed_persona_in_shared_queue(
    tmp_path: Path, monkeypatch
) -> None:
    module = _runner_module()
    attempts = {"a0": 0}

    def fake_run_persona(**kwargs):
        persona = kwargs["persona_id"]
        attempts[persona] += 1
        return {
            "persona_id": persona,
            "success": attempts[persona] > 1,
            "elapsed_seconds": 0.0,
        }

    monkeypatch.setattr(module, "_run_persona", fake_run_persona)
    spec = {
        "slug": "a",
        "tested_model": "A",
        "model_dir": str(tmp_path / "a"),
        "personas": ["a0"],
        "persona_index": {"a0": 0},
        "pool_keys": ["k"],
        "pool_url": "https://a.invalid",
        "embedding_settings": None,
        "deepseek_key": "k",
        "deepseek_url": "https://a.invalid",
    }
    results = module._run_models_jointly(
        concurrency=5,
        model_specs=[spec],
        phase_root=tmp_path,
        user_simulator_model="sim",
        protocol_sha256="p",
        pool_keys=["fallback"],
        pool_urls={},
        deepseek_key="d",
        deepseek_url="https://d.invalid",
        runtime_hash="r",
        eval_hash="e",
        pro_semaphore=module.threading.BoundedSemaphore(10),
        evaluator_model="judge",
        evaluation_strategy="2plus1",
        secondary_evaluator_model="judge2",
        simulator_semaphore=None,
        run_only=True,
        max_attempts=3,
        reset_persona_attempts=False,
    )
    assert results[0]["status"] == "run_complete"
    assert attempts["a0"] == 2
