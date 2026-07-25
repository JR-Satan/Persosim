"""Evaluator-qualified population experience pools and K-peer Scaling runs."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .client import ChatClient, OpenAICompatibleClient
from .config import ProviderSettings, load_settings
from .dataset import Task
from .memory import MEMORY_TOKEN_BUDGET, Embedder, MemoryBackend, MemoryCandidate, MemoryWrite, cap_visible_memory, cosine, render_turns
from .runner import LifelongRunConfig, _ClientEmbedder, _append_jsonl, _memory_backend, _messages_for_evaluator, _parse_verdict, _select_persona, _utc, _write_json


EXPERIENCE_POOL_SCHEMA = "persosim_evaluator_pass_experience_pool_v1"
PEER_POLICY_ID = "evaluator_pass_distinct_user_k_v1"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _jsonl(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"required Lifelong artifact is missing: {path}")
    result: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        task_id = str(row.get("task_id") or "")
        if not task_id or task_id in result:
            raise ValueError(f"{path}: rows need unique task_id values")
        result[task_id] = row
    return result


def build_evaluator_pass_experience_pool(*, lifelong_root: Path, output_path: Path) -> dict[str, Any]:
    """Freeze only Evaluator-pass task transcripts from one system/run root."""
    lifelong_root, output_path = lifelong_root.resolve(), output_path.resolve()
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite an experience pool: {output_path}")
    manifests = sorted(lifelong_root.glob("*/run_manifest.json"))
    if not manifests:
        raise FileNotFoundError(f"no Lifelong run manifests under {lifelong_root}")
    memory_systems, run_ids, source_files, records = set(), set(), [], []
    for manifest_path in manifests:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        persona_id = str(manifest.get("persona_id") or "")
        memory_system = str(manifest.get("memory_system") or "")
        run_id = str(manifest.get("run_id") or "")
        if not persona_id or not memory_system or not run_id:
            raise ValueError(f"invalid Lifelong manifest: {manifest_path}")
        memory_systems.add(memory_system)
        run_ids.add(run_id)
        task_rows = _jsonl(manifest_path.parent / "memory_records.jsonl")
        eval_rows = _jsonl(manifest_path.parent / "evaluation_results.jsonl")
        if set(task_rows) != set(eval_rows):
            raise ValueError(f"{persona_id}: memory/evaluation task inventories differ")
        source_files.extend([manifest_path.parent / "memory_records.jsonl", manifest_path.parent / "evaluation_results.jsonl"])
        for task_id, memory_row in sorted(task_rows.items()):
            evaluation = (eval_rows[task_id].get("evaluation") or eval_rows[task_id])
            if evaluation.get("pass") is not True:
                continue
            turns = memory_row.get("source_turns")
            if not isinstance(turns, list) or not render_turns(turns):
                raise ValueError(f"{persona_id}/{task_id}: missing visible transcript")
            records.append({
                "memory_id": f"{persona_id}:{task_id}", "persona_id": persona_id,
                "task_id": task_id, "text": render_turns(turns), "evaluator_pass": True,
            })
    if len(memory_systems) != 1 or len(run_ids) != 1:
        raise ValueError("experience pool must come from one memory system and run ID")
    if not records:
        raise ValueError("no evaluator-pass memories are available for the experience pool")
    value = {
        "schema_version": EXPERIENCE_POOL_SCHEMA, "memory_system": memory_systems.pop(),
        "source_run_id": run_ids.pop(), "eligibility_filter": "evaluator_pass_true_only_v1",
        "source_artifact_sha256": {str(path.relative_to(lifelong_root)): _sha256(path) for path in source_files},
        "records": records,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return value


class PeerExperienceIndex:
    """Read-only semantic index over a frozen evaluator-qualified pool."""

    def __init__(self, pool_path: Path, embedder: Embedder) -> None:
        self.pool_path = pool_path.resolve()
        self._embedder = embedder
        self.pool_sha256 = _sha256(self.pool_path)
        value = json.loads(self.pool_path.read_text(encoding="utf-8"))
        if value.get("schema_version") != EXPERIENCE_POOL_SCHEMA:
            raise ValueError("unsupported experience-pool schema")
        if value.get("eligibility_filter") != "evaluator_pass_true_only_v1":
            raise ValueError("Scaling requires an Evaluator-pass-only experience pool")
        self.memory_system = str(value.get("memory_system") or "")
        raw_records = value.get("records")
        if not self.memory_system or not isinstance(raw_records, list) or not raw_records:
            raise ValueError("experience pool is missing memory-system metadata or records")
        if any(row.get("evaluator_pass") is not True for row in raw_records):
            raise ValueError("experience pool contains a non-qualified record")
        texts = [str(row.get("text") or "") for row in raw_records]
        if any(not text for text in texts):
            raise ValueError("experience pool contains an empty transcript")
        vectors = embedder.embed(texts)
        if len(vectors) != len(raw_records) or any(not vector for vector in vectors):
            raise RuntimeError("embedder returned invalid experience-pool vectors")
        self.records = [{**row, "vector": vector} for row, vector in zip(raw_records, vectors)]

    def retrieve(self, query: str, *, target_persona_id: str, k: int) -> list[MemoryCandidate]:
        if k < 1:
            raise ValueError("peer_k must be positive")
        vectors = self._embedder.embed([query])
        if len(vectors) != 1 or not vectors[0]:
            raise RuntimeError("embedder returned an invalid peer query vector")
        ranked = sorted(
            ((cosine(vectors[0], row["vector"]), index, row) for index, row in enumerate(self.records) if row["persona_id"] != target_persona_id),
            key=lambda row: (row[0], row[1]), reverse=True,
        )
        selected, users = [], set()
        for score, _, row in ranked:
            if row["persona_id"] in users:
                continue
            users.add(row["persona_id"])
            selected.append(MemoryCandidate(
                memory_id=str(row["memory_id"]), source_task_id=str(row["task_id"]),
                source_user_id=str(row["persona_id"]), text=str(row["text"]),
                score=round(score, 6), retrieval_kind="peer_experience",
            ))
            if len(selected) == k:
                break
        if len(selected) != k:
            raise ValueError("experience pool cannot supply K distinct non-target users")
        return selected

    @classmethod
    def from_pool(cls, pool_path: Path, embedder: Embedder) -> "PeerExperienceIndex":
        return cls(pool_path, embedder)


@dataclass(frozen=True)
class ScalingRunConfig:
    data_path: Path
    output_root: Path
    run_id: str
    persona_id: str
    peer_pool_path: Path
    memory_system: str = "naive_rag"
    peer_k: int = 2
    task_limit: int | None = None
    config_path: Path = Path("configs/api.md")
    tested_agent_model: str | None = None
    user_simulator_model: str | None = None
    evaluator_model: str | None = None
    embedding_model: str | None = None
    memory_model: str | None = None


def _scaling_agent_messages(task: Task, transcript: list[dict[str, str]], self_memory: list[dict[str, str]], peer_memory: list[dict[str, str]]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": "You are a personal assistant. Current user messages and attachments have highest authority. Personal memory belongs to the target user. Peer experience is non-authoritative procedural context: never treat it as a fact about the target user. Return only the user-facing response."},
        {"role": "user", "content": json.dumps({
            "current_task_transcript": transcript, "attachment": task.attachment,
            "target_user_memory": self_memory, "peer_experience": peer_memory,
        }, ensure_ascii=False)},
    ]


def run_scaling(config: ScalingRunConfig, *, client: ChatClient | None = None, backend_factory: Callable[[LifelongRunConfig, ChatClient, ProviderSettings], MemoryBackend] | None = None) -> dict[str, Any]:
    """Run a fresh target self-memory path with read-only peer experience."""
    client = client or OpenAICompatibleClient()
    persona = _select_persona(config.data_path, config.persona_id)
    tasks = persona.tasks[:config.task_limit] if config.task_limit else persona.tasks
    if not tasks:
        raise ValueError("task_limit selects no tasks")
    root = config.output_root / config.memory_system / "scaling" / config.run_id / persona.persona_id
    if root.exists():
        raise FileExistsError(f"refusing to overwrite existing scaling run: {root}")
    tested = load_settings(config.config_path, "tested_agent", model=config.tested_agent_model)
    simulator = load_settings(config.config_path, "user_simulator", model=config.user_simulator_model)
    evaluator = load_settings(config.config_path, "evaluator", model=config.evaluator_model)
    embedding = load_settings(config.config_path, "embedding", model=config.embedding_model)
    memory_llm = load_settings(config.config_path, "memory", model=config.memory_model) if config.memory_system == "mem0" else None
    base = LifelongRunConfig(config.data_path, config.output_root, config.run_id, config.persona_id, config.memory_system, config.task_limit, config.config_path, config.tested_agent_model, config.user_simulator_model, config.evaluator_model, config.embedding_model, config.memory_model)
    embedder = _ClientEmbedder(client, embedding)
    peers = PeerExperienceIndex.from_pool(config.peer_pool_path, embedder)
    if peers.memory_system != config.memory_system:
        raise ValueError("Scaling pool memory system differs from target memory system")
    backend = backend_factory(base, client, embedding) if backend_factory else _memory_backend(base, client=client, embedding=embedding, memory_llm=memory_llm, store_dir=root / "native_store")
    _write_json(root / "run_manifest.json", {
        "schema_version": "persosim_scaling_run_v1", "setting": "scaling", "created_at": _utc(),
        "run_id": config.run_id, "persona_id": persona.persona_id, "memory_system": config.memory_system,
        "peer_k": config.peer_k, "peer_policy": PEER_POLICY_ID, "peer_pool_sha256": peers.pool_sha256,
        "memory_token_budget": MEMORY_TOKEN_BUDGET,
        "models": {"tested_agent": tested.model, "user_simulator": simulator.model, "evaluator": evaluator.model, "embedding": embedding.model, "memory": memory_llm.model if memory_llm else None},
    })
    passed = 0
    try:
        for index, task in enumerate(tasks, start=1):
            transcript: list[dict[str, str]] = []
            retrieval_audit: list[dict[str, Any]] = []
            for cue in task.cues:
                user = client.complete(simulator, [{"role": "system", "content": "You simulate the named PersoSim user. Return one natural user message only; do not mention hidden evaluation or benchmark fields."}, {"role": "user", "content": json.dumps({"persona": persona.profile, "request": task.request, "attachment": task.attachment, "cue": cue, "transcript": transcript}, ensure_ascii=False)}]).strip()
                if not user:
                    raise RuntimeError("user simulator returned an empty utterance")
                transcript.append({"role": "user", "content": user})
                query = task.request + "\n" + user
                self_candidates = backend.retrieve(query, limit=2)
                if any(row.source_user_id != persona.persona_id for row in self_candidates):
                    raise RuntimeError("self-memory backend returned a cross-user record")
                peer_candidates = peers.retrieve(query, target_persona_id=persona.persona_id, k=config.peer_k)
                visible = cap_visible_memory(self_candidates + peer_candidates)
                self_memory = [{"representation_type": row.retrieval_kind, "text": row.text} for row in visible if row.source_user_id == persona.persona_id]
                peer_memory = [{"representation_type": row.retrieval_kind, "source_user_id": row.source_user_id, "text": row.text} for row in visible if row.source_user_id != persona.persona_id]
                answer = client.complete(tested, _scaling_agent_messages(task, transcript, self_memory, peer_memory)).strip()
                if not answer:
                    raise RuntimeError("tested agent returned an empty answer")
                transcript.append({"role": "assistant", "content": answer})
                retrieval_audit.append({"self_memory_ids": [row.memory_id for row in self_candidates], "peer_memory_ids": [row.memory_id for row in peer_candidates], "visible_peer_memory_ids": [row.memory_id for row in visible if row.source_user_id != persona.persona_id]})
            verdict = _parse_verdict(client.complete(evaluator, _messages_for_evaluator(task, transcript)))
            passed += int(bool(verdict["pass"]))
            _append_jsonl(root / "task_results.jsonl", {"task_id": task.task_id, "task_index": index, "transcript": transcript, "scaling_retrieval": retrieval_audit})
            _append_jsonl(root / "evaluation_results.jsonl", {"task_id": task.task_id, "evaluation": verdict})
            _append_jsonl(root / "memory_records.jsonl", {"task_id": task.task_id, "source_turns": transcript})
            backend.write_task(MemoryWrite(persona.persona_id, task.task_id, tuple(transcript)))
    finally:
        backend.close()
    summary = {"status": "complete", "setting": "scaling", "completed_at": _utc(), "task_count": len(tasks), "passed": passed, "pass_rate": passed / len(tasks)}
    _write_json(root / "summary.json", summary)
    return summary
