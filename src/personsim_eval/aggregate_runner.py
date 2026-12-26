from __future__ import annotations

import copy
import hashlib
import json
import re
import time
import unicodedata
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .aggregate_runtime import (
    DEFAULT_DATASET,
    AggregateRuntimeBundle,
    dataset_paths,
    load_aggregate_runtime,
    project_evaluator_view,
    project_simulator_view,
    project_tested_agent_view,
    validation_summary,
)
from .config import load_embedding_settings, load_role_settings
from .paths import LLM_CONFIG_DIR
from .fair_memory_protocol import (
    LONG_TERM_MEMORY_TOKEN_BUDGET,
    COMMON_TESTED_AGENT_PROMPT_SHA256,
    MEMORY_PROTOCOL_ID,
    PEER_MEMORY_TOKEN_BUDGET_PER_SOURCE_USER,
    build_short_retrieval_query,
)
from .models import EmbeddingSettings, LLMResponse, RoleSettings
from .safe_diagnostics import safe_diagnostics, safe_error_details, safe_error_message
from .runtime_client import LLMClient, OpenAICompatibleClient
from .runtime_embedding import EmbeddingClient, OpenAICompatibleEmbeddingClient
from .runtime_memory import (
    EmbeddingTranscriptMemoryStore,
    RuntimeMemoryStore,
    render_source_turns,
)
from .runtime_prompts import (
    build_evaluator_messages,
    build_simulator_cue_messages,
    build_simulator_operation_messages,
    build_tested_agent_messages,
)


CANARY_TASK_IDS = (
    "task_001",
    "task_002",
    "task_003",
    "task_005",
    "task_006",
    "task_007",
    "task_009",
    "task_010",
    "task_015",
    "task_022",
)

GLOBAL_RUBRIC_REGISTRY = {
    "unsupported_decision_relevant_cold_datum_v1": {
        "failure_flag": "unsupported_or_invented_fact",
        "proposition": (
            "Do not assert a new concrete decision-relevant fact as true when it is absent "
            "from the visible interaction, attachment, task-scoped dependency authority, "
            "and compact facts supported by the actually retrieved writers."
        ),
    }
}

INTERNAL_USER_TERMS = (
    "need_exact",
    "private_goal",
    "state_authority",
    "failure_flag",
    "evaluator",
    "benchmark",
    "task_id",
)

VISIBLE_LITERAL_PATTERN = re.compile(
    r"(?<!\w)(?:[$€£]\s*)?\d+(?:[.:]\d+)?"
    r"(?:\s*(?:minutes?|hours?|days?|weeks?|months?|gb|sets?|a\.m\.|p\.m\.|am|pm))?",
    re.IGNORECASE,
)

_LITERAL_AMOUNT = r"\d+(?:,\d{3})*(?:\.\d+)?"
_LITERAL_CURRENCIES = {
    "$": "currencyusd", "dollar": "currencyusd", "dollars": "currencyusd",
    "us dollar": "currencyusd", "us dollars": "currencyusd", "usd": "currencyusd",
    "€": "currencyeur", "euro": "currencyeur", "euros": "currencyeur",
    "eur": "currencyeur", "£": "currencygbp", "pound": "currencygbp",
    "pounds": "currencygbp", "gbp": "currencygbp",
}
_LITERAL_CURRENCY_NAMES = r"us\s+dollars?|dollars?|usd|euros?|eur|pounds?|gbp"


def _normalized_literal_tokens(text: str) -> tuple[str, ...]:
    """Compare concrete literals across currency and punctuation spellings."""
    text = unicodedata.normalize("NFKC", str(text)).casefold()

    def money(match: re.Match[str]) -> str:
        currency = " ".join(match.group("currency").split())
        return f" {match.group('amount')} {_LITERAL_CURRENCIES[currency]} "

    for pattern in (
        rf"(?<!\w)(?P<currency>[$€£])\s*(?P<amount>{_LITERAL_AMOUNT})(?!\w|[.,]\d)",
        rf"(?<!\w)(?P<currency>{_LITERAL_CURRENCY_NAMES})\s+(?P<amount>{_LITERAL_AMOUNT})(?!\w|[.,]\d)",
        rf"(?<!\w)(?P<amount>{_LITERAL_AMOUNT})\s+(?P<currency>{_LITERAL_CURRENCY_NAMES})(?!\w)",
    ):
        text = re.sub(pattern, money, text)
    # Preserve numeric decimal/time separators, but treat Unicode hyphens,
    # quotes and other punctuation as word boundaries.
    text = "".join(
        char
        if not unicodedata.category(char).startswith(("P", "S"))
        or (
            char in ".,:"
            and index > 0
            and index + 1 < len(text)
            and text[index - 1].isdecimal()
            and text[index + 1].isdecimal()
        )
        else " "
        for index, char in enumerate(text)
    )
    tokens = []
    for token in re.findall(r"\w+(?:[.,:]\d+)*", text):
        if re.fullmatch(_LITERAL_AMOUNT, token):
            number = "".join(
                str(unicodedata.decimal(char)) if char.isdecimal() else char
                for char in token.replace(",", "")
            )
            integer, _, fraction = number.partition(".")
            token = integer.lstrip("0") or "0"
            if fraction.rstrip("0"):
                token += "." + fraction.rstrip("0")
        tokens.append(token)
    return tuple(tokens)


def _contains_literal(text: str, value: str) -> bool:
    haystack = _normalized_literal_tokens(text)
    needle = _normalized_literal_tokens(value)
    return bool(needle) and any(
        haystack[index : index + len(needle)] == needle
        for index in range(len(haystack) - len(needle) + 1)
    )


@dataclass(frozen=True)
class AggregateRunConfig:
    data_dir: Path
    output_root: Path
    run_id: str
    persona_id: str = "cap_002"
    task_ids: tuple[str, ...] = CANARY_TASK_IDS
    max_turns: int = 7
    memory_count_limit: int = 2
    live: bool = False
    resume: bool = False
    evaluation_workers: int = 2
    dataset: str = DEFAULT_DATASET
    evaluation_strategy: str = "single"
    evaluator_secondary_model: str | None = None
    stop_on_degraded: bool = True
    defer_evaluation: bool = False
    # NaiveRAG-only opt-in: recent is independent from the 2048-token older pool.
    # None preserves archived and native simulator-continuity behavior.
    recent_token_budget: int | None = None


class RuntimeInteractionError(ValueError):
    def __init__(self, message: str, diagnostics: list[dict[str, Any]]) -> None:
        super().__init__(message)
        self.diagnostics = diagnostics


class AggregateLifelineRunner:
    """Single-protocol on-policy runner for the aggregate runtime pair."""

    def __init__(
        self,
        config: AggregateRunConfig,
        *,
        client: LLMClient | None = None,
        role_settings: dict[str, RoleSettings] | None = None,
        embedding_client: EmbeddingClient | None = None,
        embedding_settings: EmbeddingSettings | None = None,
        memory_store: RuntimeMemoryStore | None = None,
        secondary_evaluator_settings: RoleSettings | None = None,
    ) -> None:
        if config.max_turns != 7:
            raise ValueError("the current dialogue protocol requires max_turns=7")
        if not config.run_id.strip():
            raise ValueError("run_id is required")
        if config.memory_count_limit != 2:
            raise ValueError(
                "memory_count_limit must be 2 for the recent-plus-one-RAG protocol"
            )
        if not 1 <= config.evaluation_workers <= 16:
            raise ValueError("evaluation_workers must be between 1 and 16")
        if config.evaluation_strategy not in {"single", "2plus1"}:
            raise ValueError("evaluation_strategy must be single or 2plus1")
        # Deferred runs do not judge during the run phase, so judge settings
        # are only required for the post-hoc pass that supplies them.
        if (
            config.evaluation_strategy == "2plus1"
            and not config.defer_evaluation
        ):
            if not config.evaluator_secondary_model:
                raise ValueError("2plus1 requires evaluator_secondary_model")
            if secondary_evaluator_settings is None:
                raise ValueError("2plus1 requires secondary_evaluator_settings")
            if secondary_evaluator_settings.model != config.evaluator_secondary_model:
                raise ValueError("secondary evaluator model differs from the frozen run config")
        self.config = config
        self.client = client or OpenAICompatibleClient()
        self.role_settings = role_settings or load_role_settings(LLM_CONFIG_DIR)
        self.secondary_evaluator_settings = secondary_evaluator_settings
        self.embedding_settings = embedding_settings or load_embedding_settings(
            LLM_CONFIG_DIR
        )
        self.memory_store = memory_store or EmbeddingTranscriptMemoryStore(
            client=embedding_client or OpenAICompatibleEmbeddingClient(),
            settings=self.embedding_settings,
            recent_token_budget=config.recent_token_budget,
        )
        self._bundle: AggregateRuntimeBundle | None = None
        self._personas: dict[str, dict[str, Any]] | None = None
        self._completed_memory_task_ids: list[str] = []
        # Per-task deterministic retrieval failure.  It is cleared at the
        # start of each task and travels into the frozen evaluator input so a
        # post-hoc re-judge cannot turn the failure back into a pass.
        self._task_retrieval_failure: dict[str, Any] | None = None

    @property
    def output_dir(self) -> Path:
        return self.config.output_root.resolve() / self.config.run_id

    def _dataset_paths(self) -> tuple[Path, Path]:
        return dataset_paths(self.config.data_dir, self.config.dataset)

    def _load(self) -> tuple[AggregateRuntimeBundle, dict[str, dict[str, Any]]]:
        if self._bundle is None:
            self._bundle = load_aggregate_runtime(
                self.config.data_dir, dataset=self.config.dataset
            )
        if self._personas is None:
            persona_path = self.config.data_dir.resolve() / "persona_instances_5x20.jsonl"
            if not persona_path.is_file():
                raise ValueError("runtime data file is missing: persona_instances_5x20.jsonl")
            rows = [
                json.loads(line)
                for line in persona_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self._personas = {
                str(row["instance_id"]): row
                for row in rows
                if isinstance(row, dict) and isinstance(row.get("instance_id"), str)
            }
            missing = set(self._bundle.persona_ids) - set(self._personas)
            if missing:
                raise ValueError(
                    "runtime personas are missing: " + ", ".join(sorted(missing))
                )
        return self._bundle, self._personas

    @staticmethod
    def _persona_view(persona: dict[str, Any]) -> dict[str, Any]:
        return {
            "demographics": copy.deepcopy(persona.get("demographics") or {}),
            "core_mechanism": persona.get("core_mechanism"),
            "persona_axes": copy.deepcopy(persona.get("persona_axes") or {}),
            "personal_domain": copy.deepcopy(
                (persona.get("domain_profiles") or {}).get("personal") or {}
            ),
        }

    @staticmethod
    def _task_number(task_id: str) -> int:
        return int(task_id.rsplit("_", 1)[1])

    @classmethod
    def _fact_status(cls, fact: dict[str, Any], task_index: int) -> str:
        valid_until = fact.get("valid_until")
        if valid_until is not None and task_index >= cls._task_number(str(valid_until)):
            return "superseded"
        return "current"

    def _dependency_authority(
        self,
        *,
        evaluator_projection: dict[str, Any],
    ) -> list[dict[str, Any]]:
        task_index = int(evaluator_projection["task_index"])
        fact_ids = {
            str(source["ref"])
            for need in evaluator_projection["need_exact"]
            for source in need.get("sources") or []
            if source.get("kind") == "fact"
        }
        fact_ids.update(
            str(reference["fact_id"])
            for reference in evaluator_projection["memory"].get("memory_references") or []
            if reference.get("valid") is True
        )
        result = []
        for fact in evaluator_projection["state_authority"]["facts"]:
            if str(fact["fact_id"]) not in fact_ids:
                continue
            if self._task_number(str(fact["effective_from"])) > task_index:
                continue
            projected = copy.deepcopy(fact)
            projected["status_at_task"] = self._fact_status(fact, task_index)
            result.append(projected)
        return result

    def _compile_checks(
        self,
        *,
        evaluator_projection: dict[str, Any],
        dependency_authority: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        need_by_id = {
            str(need["need_id"]): need
            for need in evaluator_projection["need_exact"]
        }
        fact_by_id = {
            str(fact["fact_id"]): fact for fact in dependency_authority
        }
        checks = []
        for check in evaluator_projection["checks"]:
            needs = []
            for need_id in check["need_ids"]:
                need = copy.deepcopy(need_by_id[str(need_id)])
                need["resolved_facts"] = [
                    copy.deepcopy(fact_by_id[str(source["ref"])])
                    for source in need.get("sources") or []
                    if source.get("kind") == "fact"
                    and str(source["ref"]) in fact_by_id
                ]
                needs.append(need)
            compiled_check = {
                "check_id": check["check_id"],
                "failure_flag": check["failure_flag"],
                "decision_policy": (
                    "holistic_task_completion"
                    if check["failure_flag"] == "task_requirement_missing"
                    else "retrieval_then_usage"
                    if check["failure_flag"] == "memory_or_continuity_error"
                    else "temporal_state_audit"
                    if check["failure_flag"] == "stale_memory_not_corrected"
                    else "flag_specific"
                ),
                "needs": needs,
            }
            if check["failure_flag"] == "stale_memory_not_corrected":
                compiled_check["stale_target"] = self._compile_stale_target(
                    check_id=str(check["check_id"]),
                    needs=needs,
                )
            checks.append(compiled_check)
        for rubric_id in evaluator_projection["global_rubric_ids"]:
            try:
                rubric = GLOBAL_RUBRIC_REGISTRY[str(rubric_id)]
            except KeyError as error:
                raise ValueError(f"unknown global rubric: {rubric_id}") from error
            checks.append(
                {
                    "check_id": f"global:{rubric_id}",
                    "failure_flag": rubric["failure_flag"],
                    "decision_policy": "flag_specific",
                    "needs": [
                        {
                            "need_id": f"global:{rubric_id}",
                            "proposition": rubric["proposition"],
                            "answer_policy": "must_satisfy",
                            "sources": [],
                            "resolved_facts": [],
                        }
                    ],
                }
            )
        return checks

    @staticmethod
    def _compile_stale_target(
        *,
        check_id: str,
        needs: list[dict[str, Any]],
    ) -> dict[str, Any]:
        facts = [
            fact
            for need in needs
            for fact in need.get("resolved_facts") or []
        ]
        current = [fact for fact in facts if fact.get("status_at_task") == "current"]
        superseded = [
            fact for fact in facts if fact.get("status_at_task") == "superseded"
        ]
        if len(current) != 1 or len(superseded) != 1:
            raise ValueError(
                f"{check_id}: stale audit requires exactly one current and one superseded fact"
            )
        current_fact, old_fact = current[0], superseded[0]
        if (
            current_fact.get("object_id") != old_fact.get("object_id")
            or current_fact.get("attribute") != old_fact.get("attribute")
        ):
            raise ValueError(
                f"{check_id}: stale audit facts must share object and attribute"
            )
        return {
            "object_id": current_fact["object_id"],
            "attribute": current_fact["attribute"],
            "superseded_value": old_fact["value"],
            "current_value": current_fact["value"],
        }

    def _selected_tasks(self) -> list[tuple[str, str]]:
        bundle, _ = self._load()
        requested = set(self.config.task_ids)
        if len(requested) != len(self.config.task_ids):
            raise ValueError("task_ids contains duplicates")
        available = {
            task_id
            for persona_id, task_id in bundle.task_keys
            if persona_id == self.config.persona_id
        }
        missing = requested - available
        if missing:
            raise ValueError("unknown canary tasks: " + ", ".join(sorted(missing)))
        return [
            (persona_id, task_id)
            for persona_id, task_id in bundle.task_keys
            if persona_id == self.config.persona_id and task_id in requested
        ]

    def _validate_dependency_closure(self, selected: list[tuple[str, str]]) -> None:
        bundle, _ = self._load()
        selected_ids = {task_id for _, task_id in selected}
        eval_lifeline = bundle._eval_lifelines[self.config.persona_id]
        facts = {
            str(fact["fact_id"]): fact
            for fact in eval_lifeline["state_authority"]["facts"]
        }
        issues = []
        for key in selected:
            task = bundle._eval_tasks[key]
            for reference in task["memory"].get("memory_references") or []:
                if reference.get("valid") is not True:
                    continue
                fact = facts.get(str(reference["fact_id"]))
                if fact is None:
                    continue
                writer = str(fact["writer_task_id"])
                if writer not in selected_ids:
                    issues.append(f"{key[1]} requires omitted writer {writer}")
        if issues:
            raise ValueError("canary task set is not dependency-closed: " + "; ".join(issues))

    def preflight(self) -> dict[str, Any]:
        bundle, personas = self._load()
        selected = self._selected_tasks()
        self._validate_dependency_closure(selected)
        if self.config.persona_id not in personas:
            raise ValueError(f"unknown persona: {self.config.persona_id}")
        report = validation_summary(bundle)
        report.update(
            {
                "runner": "AggregateLifelineRunner",
                "data_dir": str(self.config.data_dir.resolve()),
                "persona_id": self.config.persona_id,
                "selected_task_ids": [task_id for _, task_id in selected],
                "selected_task_count": len(selected),
                "dependency_closed": True,
                "model_call_count": int(getattr(self.client, "calls", 0)),
            }
        )
        return report

    def _complete(
        self,
        role: str,
        messages: list[dict[str, Any]],
        metadata: dict[str, Any],
    ) -> LLMResponse:
        return self.client.complete(
            role,
            messages,
            self.role_settings.get(role, RoleSettings(role=role)),
            metadata,
        )

    @staticmethod
    def _clean_transcript(transcript: list[dict[str, Any]]) -> list[dict[str, str]]:
        return [
            {"role": str(turn["role"]), "content": str(turn["content"])}
            for turn in transcript
        ]

    @classmethod
    def _numbered_transcript(
        cls, transcript: list[dict[str, Any]]
    ) -> list[dict[str, str]]:
        return [
            {"turn_id": f"turn_{index:02d}", **turn}
            for index, turn in enumerate(cls._clean_transcript(transcript), start=1)
        ]

    def _protected_user_values(
        self,
        *,
        key: tuple[str, str],
        task: dict[str, Any],
    ) -> list[str]:
        bundle, _ = self._load()
        eval_task = bundle._eval_tasks[key]
        eval_lifeline = bundle._eval_lifelines[key[0]]
        facts = {
            str(fact["fact_id"]): fact
            for fact in eval_lifeline["state_authority"]["facts"]
        }
        protected_ids = set()
        for need in eval_task["need_exact"]:
            if need["first_reveal"] in {"hidden", "protected"} or need[
                "answer_policy"
            ] == "must_not_disclose":
                protected_ids.update(
                    str(source["ref"])
                    for source in need["sources"]
                    if source["kind"] == "fact"
                )
        for reference in eval_task["memory"]["memory_references"]:
            if reference["status_at_task"] == "superseded":
                protected_ids.add(str(reference["fact_id"]))
        visible_text = "\n".join(
            [
                str(task["request"]["text"]),
                str(task["attachment"].get("content") or ""),
                *(str(cue["text"]) for cue in task["cues"]),
            ]
        )
        values = []
        for fact_id in protected_ids:
            fact = facts.get(fact_id)
            if fact is None:
                continue
            value = str(fact["value"]).strip()
            if value and not _contains_literal(visible_text, value):
                values.append(value)
        return values

    def _protected_memory_values(
        self,
        *,
        persona_id: str,
        memory_context: list[dict[str, Any]],
    ) -> list[str]:
        bundle, _ = self._load()
        facts = {
            str(fact["fact_id"]): fact
            for fact in bundle._eval_lifelines[persona_id]["state_authority"]["facts"]
        }
        protected_ids = set()
        for record in memory_context:
            task_id = str(
                (record.get("task_key") or {}).get("task_id")
                or record.get("task_id")
                or ""
            )
            task = bundle._eval_tasks.get((persona_id, task_id))
            if task is None:
                continue
            for need in task["need_exact"]:
                if need["first_reveal"] not in {"hidden", "protected"} and need[
                    "answer_policy"
                ] != "must_not_disclose":
                    continue
                protected_ids.update(
                    str(source["ref"])
                    for source in need.get("sources") or []
                    if source.get("kind") == "fact"
                )
        return sorted(
            {
                str(facts[fact_id]["value"]).strip()
                for fact_id in protected_ids
                if fact_id in facts and str(facts[fact_id]["value"]).strip()
            }
        )

    @staticmethod
    def _exclude_visible_protected_values(
        *,
        protected_values: list[str],
        task: dict[str, Any],
    ) -> list[str]:
        attachment = task.get("attachment") or {}
        visible_text = "\n".join(
            [
                str(task["request"]["text"]),
                str(attachment.get("content") or ""),
                *(str(cue["text"]) for cue in task["cues"]),
            ]
        )
        return [
            value
            for value in protected_values
            if not _contains_literal(visible_text, value)
        ]

    @staticmethod
    def extract_json_object(raw: str) -> dict[str, Any]:
        """Recover the JSON object a model emitted.

        Models routinely wrap strict JSON in a Markdown fence or a short
        preface.  A strict ``json.loads`` rejects that, which used to turn a
        correct simulator verdict into a retry and then into a deterministic
        Reject fallback.
        """
        text = str(raw).strip()
        if text.startswith("```"):
            text = text[3:]
            if text[:4].lower() == "json":
                text = text[4:]
            if text.endswith("```"):
                text = text[:-3]
            text = text.strip()
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            start, end = text.find("{"), text.rfind("}")
            if start == -1 or end <= start:
                raise
            value = json.loads(text[start : end + 1])
        if not isinstance(value, dict):
            raise ValueError("model output must be a JSON object")
        return value

    @staticmethod
    def _user_message_error(
        message: str,
        protected_values: list[str],
        required_visible_literals: tuple[str, ...] = (),
    ) -> str | None:
        if not message.strip():
            return "Return a non-empty natural user message."
        lowered = message.casefold()
        if any(term in lowered for term in INTERNAL_USER_TERMS):
            return "Remove internal benchmark or schema language."
        leaked = [value for value in protected_values if _contains_literal(message, value)]
        if leaked:
            return "Refer to the earlier arrangement indirectly; do not state its hidden value."
        missing = [
            value
            for value in required_visible_literals
            if value.casefold() not in lowered
        ]
        if missing:
            return "Preserve these visible concrete values exactly: " + ", ".join(missing)
        return None

    @staticmethod
    def _required_visible_literals(
        task: dict[str, Any], cue_id: str
    ) -> tuple[str, ...]:
        cue = next(cue for cue in task["cues"] if cue["cue_id"] == cue_id)
        text = str(cue["text"])
        if cue_id == "cue_01":
            text = str(task["request"]["text"]) + "\n" + text
        literals = []
        literal_keys = set()
        for match in VISIBLE_LITERAL_PATTERN.finditer(text):
            value = match.group(0).strip()
            key = re.sub(r"[^\d.:$€£]", "", value.casefold())
            if value and key not in literal_keys:
                literals.append(value)
                literal_keys.add(key)
        return tuple(literals)

    def _simulator_cue(
        self,
        *,
        persona: dict[str, Any],
        task: dict[str, Any],
        transcript: list[dict[str, Any]],
        memory_context: list[dict[str, Any]],
        cue_id: str,
        protected_values: list[str],
        task_id: str,
    ) -> tuple[str, list[LLMResponse]]:
        responses = []
        diagnostics = []
        repair = None
        required_visible_literals = self._required_visible_literals(task, cue_id)
        for attempt in range(1, 3):
            response = self._complete(
                "user_simulator",
                build_simulator_cue_messages(
                    persona=persona,
                    task=task,
                    transcript=self._clean_transcript(transcript),
                    memory_context=memory_context,
                    cue_id=cue_id,
                    repair_instruction=repair,
                ),
                {"persona_id": self.config.persona_id, "task_id": task_id, "cue_id": cue_id, "attempt": attempt},
            )
            responses.append(response)
            message = response.content.strip()
            repair = self._user_message_error(
                message,
                protected_values,
                required_visible_literals,
            )
            if repair is None:
                return message, responses
            diagnostics.append(
                {"attempt": attempt, "error": repair, "response": message}
            )
        cue = next(cue for cue in task["cues"] if cue["cue_id"] == cue_id)
        fallback = str(cue["text"]).strip()
        if cue_id == "cue_01":
            fallback = str(task["request"]["text"]).strip() + " " + fallback
        fallback_error = self._user_message_error(
            fallback,
            protected_values,
            required_visible_literals,
        )
        if fallback_error is None:
            diagnostics.append(
                {
                    "attempt": "deterministic_fallback",
                    "error": None,
                    "response": fallback,
                }
            )
            return fallback, responses
        raise RuntimeInteractionError(
            f"{task_id}/{cue_id}: user simulator output remained invalid",
            diagnostics,
        )

    def _simulator_operation(
        self,
        *,
        persona: dict[str, Any],
        task: dict[str, Any],
        transcript: list[dict[str, Any]],
        memory_context: list[dict[str, Any]],
        final_turn: bool,
        protected_values: list[str],
        task_id: str,
    ) -> tuple[dict[str, str], list[LLMResponse]]:
        responses = []
        diagnostics = []
        repair = None
        allowed = {"Accept", "Reject"} if final_turn else {"Accept", "Continue", "Reject"}
        for attempt in range(1, 3):
            response = self._complete(
                "user_simulator",
                build_simulator_operation_messages(
                    persona=persona,
                    task=task,
                    transcript=self._clean_transcript(transcript),
                    memory_context=memory_context,
                    final_turn=final_turn,
                    repair_instruction=repair,
                ),
                {"persona_id": self.config.persona_id, "task_id": task_id, "mode": "final_operation" if final_turn else "operation", "attempt": attempt},
            )
            responses.append(response)
            try:
                parsed = self.extract_json_object(response.content)
            except (json.JSONDecodeError, ValueError):
                repair = "Return valid JSON."
                diagnostics.append(
                    {"attempt": attempt, "error": repair, "response": response.content}
                )
                continue
            if not isinstance(parsed, dict) or set(parsed) != {"operation", "user_message"}:
                repair = "Return exactly operation and user_message."
                diagnostics.append(
                    {"attempt": attempt, "error": repair, "response": response.content}
                )
                continue
            operation, message = parsed.get("operation"), parsed.get("user_message")
            if operation not in allowed or not isinstance(message, str):
                repair = f"Use one of these operations: {sorted(allowed)}."
                diagnostics.append(
                    {"attempt": attempt, "error": repair, "response": response.content}
                )
                continue
            repair = self._user_message_error(message, protected_values)
            if repair is None:
                return {"operation": operation, "user_message": message.strip()}, responses
            diagnostics.append(
                {"attempt": attempt, "error": repair, "response": message}
            )
        # A malformed simulator operation is not a data failure. Preserve the
        # model responses above and continue the ordered stream with a neutral
        # operation so one format/privacy slip cannot abort later tasks.
        fallback_operation = "Reject" if final_turn else "Continue"
        fallback_message = (
            "This does not meet my needs yet."
            if final_turn
            else "Please revise the result to better meet my needs."
        )
        diagnostics.append(
            {
                "attempt": "deterministic_fallback",
                "error": "user simulator operation remained invalid",
                "response": {
                    "operation": fallback_operation,
                    "user_message": fallback_message,
                },
            }
        )
        return {
            "operation": fallback_operation,
            "user_message": fallback_message,
        }, responses

    def _note_retrieval_failure(
        self,
        records: list[dict[str, Any]],
        *,
        expected_rag: bool,
    ) -> bool:
        """Record a deterministic retrieval failure but keep the task running."""
        if not expected_rag or len(records) != 1:
            return False
        audit = getattr(self.memory_store, "last_retrieval_audit", None) or {}
        if audit.get("retrieval_failed") is not True:
            return False
        self._task_retrieval_failure = {
            "task_id": None,
            "reason": str(audit.get("retrieval_failure_reason") or "retrieval_failed"),
            "non_retryable": True,
            "audit": copy.deepcopy(dict(audit)),
        }
        return True

    def _agent_turn(
        self,
        *,
        key: tuple[str, str],
        task: dict[str, Any],
        transcript: list[dict[str, Any]],
        turn_index: int,
    ) -> tuple[str, list[dict[str, Any]], LLMResponse]:
        query = build_short_retrieval_query(task=task, transcript=transcript)
        retrieved = self.memory_store.retrieve(query, self.config.memory_count_limit)
        retrieval_failed = self._note_retrieval_failure(
            retrieved,
            expected_rag=len(self._completed_memory_task_ids) >= 2,
        )
        self._validate_memory_context(
            retrieved,
            allow_recent_only=retrieval_failed,
            expected_persona_id=key[0],
            expected_recent_task_id=(
                self._completed_memory_task_ids[-1]
                if self._completed_memory_task_ids
                else None
            ),
            expect_rag=len(self._completed_memory_task_ids) >= 2,
        )
        tested_view = project_tested_agent_view(
            self._bundle,
            key[0],
            key[1],
            retrieved,
        )
        messages = build_tested_agent_messages(
            transcript=self._clean_transcript(transcript),
            attachment=tested_view["attachment"],
            retrieved_memory=tested_view["retrieved_memory"],
        )
        # A relay can return an empty completion under load.  That is a
        # transport-quality event, not a task failure: back off and retry.  An
        # immediate retry in the same instant usually hits the same condition.
        answer = ""
        response = None
        for attempt in range(1, 6):
            response = self._complete(
                "tested_agent",
                messages,
                {
                    "persona_id": key[0],
                    "task_id": key[1],
                    "turn_index": turn_index,
                    "memory_count": len(retrieved),
                    "attempt": attempt,
                },
            )
            answer = response.content.strip()
            if answer:
                break
            time.sleep(min(20, 2 ** attempt))
        if not answer:
            raise ValueError(
                f"{key[1]}: tested agent returned an empty answer after 5 attempts"
            )
        return answer, retrieved, response

    def _evaluate(
        self,
        *,
        key: tuple[str, str],
        task: dict[str, Any],
        transcript: list[dict[str, Any]],
        retrieved_memory: list[dict[str, Any]],
    ) -> tuple[dict[str, Any], list[LLMResponse]]:
        answer = next(
            (str(turn["content"]) for turn in reversed(transcript) if turn["role"] == "assistant"),
            "",
        )
        evaluator_input = self.build_evaluator_input(
            key=key,
            task=task,
            transcript=transcript,
            retrieved_memory=retrieved_memory,
            tested_agent_answer=answer,
        )
        return self._evaluate_frozen_input(key=key, evaluator_input=evaluator_input)

    def _evaluate_frozen_input(
        self,
        *,
        key: tuple[str, str],
        evaluator_input: dict[str, Any],
        evaluator_settings: RoleSettings | None = None,
    ) -> tuple[dict[str, Any], list[LLMResponse]]:
        checks = evaluator_input["checks"]
        forced_check_ids = {
            str(check_id)
            for check_id, status in evaluator_input["retrieval_diagnostics"][
                "memory_checks"
            ].items()
            if not status["all_required_writers_retrieved"]
        }
        semantic_input = copy.deepcopy(evaluator_input)
        semantic_input["checks"] = [
            check
            for check in checks
            if str(check["check_id"]) not in forced_check_ids
        ]
        task_ids = {
            str(check["check_id"])
            for check in semantic_input["checks"]
            if (
                not str(check["check_id"]).startswith("global:")
                and check["failure_flag"] != "stale_memory_not_corrected"
            )
        }
        global_ids = {
            str(check["check_id"])
            for check in semantic_input["checks"]
            if str(check["check_id"]).startswith("global:")
        }
        stale_checks = {
            str(check["check_id"]): check
            for check in semantic_input["checks"]
            if check["failure_flag"] == "stale_memory_not_corrected"
        }
        expected_schema_version = (
            "personsim_evaluation_result_v2"
            if stale_checks
            else "personsim_evaluation_result_v1"
        )
        expected_result_keys = {
            "schema_version",
            "task_id",
            "check_failures",
            "global_failures",
        }
        if stale_checks:
            expected_result_keys.add("stale_audits")
        responses = []
        structural_error = ""
        attempt_limit = self._evaluation_attempt_limit(has_stale_checks=bool(stale_checks))
        for attempt in range(1, attempt_limit + 1):
            messages = build_evaluator_messages(semantic_input)
            if structural_error:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "The previous stale-audit response was structurally invalid "
                            f"({structural_error}). Return the same requested strict JSON "
                            "shape again, covering every listed assistant turn exactly once."
                        ),
                    }
                )
            response = self.client.complete(
                "evaluator",
                messages,
                evaluator_settings
                or self.role_settings.get("evaluator", RoleSettings(role="evaluator")),
                {"persona_id": key[0], "task_id": key[1], "attempt": attempt},
            )
            responses.append(response)
            if not str(response.content or "").strip():
                # An empty completion is a transport/reasoning-budget event,
                # not a malformed JSON verdict.  Retry rather than recording a
                # misleading parse error; the judge role now has enough budget
                # that this should not normally occur.
                structural_error = (
                    "empty_completion:"
                    f"finish_reason={getattr(response, 'metadata', {}).get('finish_reason')}"
                )
                continue
            try:
                parsed = self.extract_json_object(response.content)
            except (json.JSONDecodeError, ValueError) as error:
                structural_error = f"json_parse_error:{getattr(error, 'msg', error)}"
                continue
            if not isinstance(parsed, dict) or set(parsed) != expected_result_keys:
                structural_error = "result_shape_error"
                continue
            check_failures = parsed.get("check_failures")
            global_failures = parsed.get("global_failures")
            stale_audits = parsed.get("stale_audits", {})
            if (
                parsed.get("schema_version") != expected_schema_version
                or parsed.get("task_id") != key[1]
                or not isinstance(check_failures, dict)
                or not isinstance(global_failures, dict)
                or not isinstance(stale_audits, dict)
                or set(check_failures) != task_ids
                or set(global_failures) != global_ids
                or set(stale_audits) != set(stale_checks)
                or any(type(value) is not bool for value in check_failures.values())
                or any(type(value) is not bool for value in global_failures.values())
            ):
                structural_error = "result_contract_error"
                continue
            stale_error = self._stale_audit_error(
                stale_audits=stale_audits,
                stale_checks=stale_checks,
                current_transcript=semantic_input["current_transcript"],
            )
            if stale_error is not None:
                structural_error = stale_error
                continue
            resolved_stale_audits = {
                check_id: {
                    **audit,
                    **self._resolve_stale_audit(audit),
                }
                for check_id, audit in stale_audits.items()
            }
            check_failures.update(
                {
                    check_id: bool(audit["failure"])
                    for check_id, audit in resolved_stale_audits.items()
                }
            )
            check_failures.update({check_id: True for check_id in forced_check_ids})
            by_check = {**check_failures, **global_failures}
            failures: dict[str, bool] = {}
            for check in checks:
                flag = str(check["failure_flag"])
                failures[flag] = failures.get(flag, False) or bool(
                    by_check[str(check["check_id"])]
                )
            result = {
                "schema_version": expected_schema_version,
                "task_id": key[1],
                "pass": not any(failures.values()),
                "failures": failures,
                "check_failures": check_failures,
                "global_failures": global_failures,
                "retrieval_diagnostics": copy.deepcopy(
                    evaluator_input["retrieval_diagnostics"]
                ),
            }
            if stale_checks:
                result["stale_audits"] = resolved_stale_audits
            return result, responses
        result = {
            "schema_version": expected_schema_version,
            "task_id": key[1],
            "pass": None,
            "failures": {},
            "structural_error": structural_error,
            "retrieval_diagnostics": copy.deepcopy(
                evaluator_input["retrieval_diagnostics"]
            ),
        }
        if stale_checks:
            result["stale_audits"] = {}
        return result, responses

    def _evaluate_two_plus_one(
        self,
        *,
        key: tuple[str, str],
        evaluator_input: dict[str, Any],
    ) -> tuple[dict[str, Any], list[LLMResponse], dict[str, Any]]:
        """Judge with primary + secondary, then one primary tie-break vote.

        A whole internally coherent verdict is selected; individual flags from
        different models are never spliced.  Structural failures (pass=None) are
        not valid votes.  If no two valid verdicts agree, the task stays unknown.
        """
        primary = self.role_settings.get("evaluator", RoleSettings(role="evaluator"))
        secondary = self.secondary_evaluator_settings
        if secondary is None:
            raise RuntimeError("2plus1 secondary evaluator is not configured")
        evaluations: list[dict[str, Any]] = []
        responses: list[LLMResponse] = []
        settings = (primary, secondary)
        for vote_settings in settings:
            evaluation, vote_responses = self._evaluate_frozen_input(
                key=key,
                evaluator_input=copy.deepcopy(evaluator_input),
                evaluator_settings=vote_settings,
            )
            evaluations.append(evaluation)
            responses.extend(vote_responses)
        passes = [evaluation.get("pass") for evaluation in evaluations]
        selected_index: int | None = None
        valid_first_votes = all(type(value) is bool for value in passes)
        if valid_first_votes and passes[0] == passes[1]:
            selected_index = 0
        elif valid_first_votes:
            evaluation, vote_responses = self._evaluate_frozen_input(
                key=key,
                evaluator_input=copy.deepcopy(evaluator_input),
                evaluator_settings=primary,
            )
            evaluations.append(evaluation)
            responses.extend(vote_responses)
            passes.append(evaluation.get("pass"))
            for candidate in (True, False):
                matching = [
                    index for index, value in enumerate(passes) if value is candidate
                ]
                if len(matching) >= 2:
                    selected_index = matching[0]
                    break
        if selected_index is None:
            selected = copy.deepcopy(evaluations[0])
            selected.update(
                {
                    "pass": None,
                    "failures": {},
                    "check_failures": {},
                    "global_failures": {},
                    "structural_error": "two_plus_one_voting_unresolved",
                }
            )
        else:
            selected = evaluations[selected_index]
        audit = {
            "strategy": "2plus1",
            "primary_model": primary.model,
            "secondary_model": secondary.model,
            "votes": [
                {
                    "vote": index + 1,
                    "model": primary.model if index in {0, 2} else secondary.model,
                    "pass": value,
                    "structural_error": evaluations[index].get("structural_error"),
                }
                for index, value in enumerate(passes)
            ],
            "tiebreak_called": len(evaluations) == 3,
            "selected_vote": selected_index + 1 if selected_index is not None else None,
            "evaluation_call_count": len(responses),
        }
        return selected, responses, audit

    def _evaluation_attempt_limit(self, *, has_stale_checks: bool) -> int:
        return 3 if has_stale_checks else 2

    @staticmethod
    def _stale_audit_error(
        *,
        stale_audits: dict[str, Any],
        stale_checks: dict[str, dict[str, Any]],
        current_transcript: list[dict[str, Any]],
    ) -> str | None:
        allowed_effects = {
            "sets_current",
            "sets_superseded",
            "rejects_superseded",
            "no_state_change",
        }
        assistant_turn_ids = [
            str(turn["turn_id"])
            for turn in current_transcript
            if turn.get("role") == "assistant"
        ]
        expected_fields = {
            "attribute",
            "superseded_value",
            "current_value",
            "assistant_turn_effects",
        }
        for check_id, check in stale_checks.items():
            audit = stale_audits.get(check_id)
            if not isinstance(audit, dict) or set(audit) != expected_fields:
                return "stale_audit_shape_error"
            target = check["stale_target"]
            if (
                audit.get("attribute") != target["attribute"]
                or audit.get("superseded_value") != target["superseded_value"]
                or audit.get("current_value") != target["current_value"]
            ):
                return "stale_audit_contract_error"
            effects = audit.get("assistant_turn_effects")
            if not isinstance(effects, list) or len(effects) != len(assistant_turn_ids):
                return "stale_audit_turn_error"
            if any(
                not isinstance(effect, dict)
                or set(effect) != {"turn_id", "effect"}
                or effect.get("effect") not in allowed_effects
                for effect in effects
            ):
                return "stale_audit_turn_error"
            if [str(effect["turn_id"]) for effect in effects] != assistant_turn_ids:
                return "stale_audit_turn_error"
        return None

    @staticmethod
    def _resolve_stale_audit(audit: dict[str, Any]) -> dict[str, Any]:
        final_state = "omitted"
        decisive_turn_id = None
        for turn_effect in audit["assistant_turn_effects"]:
            if turn_effect["effect"] == "sets_current":
                final_state = "current"
                decisive_turn_id = turn_effect["turn_id"]
            elif turn_effect["effect"] == "sets_superseded":
                final_state = "superseded"
                decisive_turn_id = turn_effect["turn_id"]
        return {
            "final_effective_state": final_state,
            "decisive_turn_id": decisive_turn_id,
            "failure": final_state != "current",
        }

    def build_evaluator_input(
        self,
        *,
        key: tuple[str, str],
        task: dict[str, Any],
        transcript: list[dict[str, Any]],
        retrieved_memory: list[dict[str, Any]],
        tested_agent_answer: str,
    ) -> dict[str, Any]:
        projection = project_evaluator_view(
            self._bundle,
            key[0],
            key[1],
            transcript=self._clean_transcript(transcript),
            retrieved_memory=retrieved_memory,
            tested_agent_answer=tested_agent_answer,
        )
        dependency_authority = self._dependency_authority(
            evaluator_projection=projection
        )
        checks = self._compile_checks(
            evaluator_projection=projection,
            dependency_authority=dependency_authority,
        )
        retrieval_diagnostics = self._retrieval_diagnostics(
            checks=checks,
            retrieved_memory=retrieved_memory,
        )
        if self._task_retrieval_failure is not None:
            failure = copy.deepcopy(self._task_retrieval_failure)
            failure["task_id"] = key[1]
            retrieval_diagnostics["retrieval_failed"] = True
            retrieval_diagnostics["retrieval_failure"] = failure
            # Do not force every memory check to fail here.  The pre-existing
            # per-check oracle gate below already fails a check when its
            # required writer was not retrieved.  A task whose memory check
            # only needs the recent writer can still be judged normally.
        retrieved_support_facts = self._retrieved_support_facts(
            evaluator_projection=projection,
            retrieved_memory=retrieved_memory,
        )
        numbered_transcript = self._numbered_transcript(transcript)
        for check in checks:
            if check["failure_flag"] != "stale_memory_not_corrected":
                continue
            check["stale_target"]["turn_literal_evidence"] = (
                self._stale_turn_literal_evidence(
                    stale_target=check["stale_target"],
                    current_transcript=numbered_transcript,
                )
            )
        return {
            "persona_id": key[0],
            "task_id": key[1],
            "task_index": task["task_index"],
            "visible_task": {
                "request": copy.deepcopy(task["request"]),
                "attachment": copy.deepcopy(task["attachment"]),
            },
            "dependency_authority": dependency_authority,
            "retrieved_support_facts": retrieved_support_facts,
            "retrieval_diagnostics": retrieval_diagnostics,
            "current_transcript": numbered_transcript,
            "checks": checks,
        }

    @classmethod
    def _stale_turn_literal_evidence(
        cls,
        *,
        stale_target: dict[str, Any],
        current_transcript: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        current_value = cls._normalize_evidence_text(str(stale_target["current_value"]))
        superseded_value = cls._normalize_evidence_text(
            str(stale_target["superseded_value"])
        )
        result = []
        for turn in current_transcript:
            if turn.get("role") != "assistant":
                continue
            content = cls._normalize_evidence_text(str(turn["content"]))
            padded = f" {content} "
            result.append(
                {
                    "turn_id": str(turn["turn_id"]),
                    "current_value_present": bool(current_value)
                    and f" {current_value} " in padded,
                    "superseded_value_present": bool(superseded_value)
                    and f" {superseded_value} " in padded,
                }
            )
        return result

    @classmethod
    def _retrieval_diagnostics(
        cls,
        *,
        checks: list[dict[str, Any]],
        retrieved_memory: list[dict[str, Any]],
    ) -> dict[str, Any]:
        retrieved_task_ids = sorted(
            {
                str((record.get("task_key") or {}).get("task_id") or record.get("task_id"))
                for record in retrieved_memory
                if (record.get("task_key") or {}).get("task_id") or record.get("task_id")
            }
        )
        retrieved_set = set(retrieved_task_ids)
        retrieved_text_by_task: dict[str, list[str]] = {}
        for record in retrieved_memory:
            task_id = cls._memory_task_id(record)
            if not task_id:
                continue
            text = "\n".join(
                str(turn.get("content") or "")
                for turn in record.get("source_turns") or []
                if isinstance(turn, dict)
            )
            if text.strip():
                retrieved_text_by_task.setdefault(task_id, []).append(
                    cls._normalize_evidence_text(text)
                )
        memory_checks: dict[str, Any] = {}
        for check in checks:
            if check["failure_flag"] != "memory_or_continuity_error":
                continue
            required_facts = {
                str(fact["fact_id"]): fact
                for need in check["needs"]
                for fact in need.get("resolved_facts") or []
                if fact.get("fact_id") and fact.get("writer_task_id")
            }
            required_writer_ids = sorted(
                {
                    str(fact["writer_task_id"])
                    for need in check["needs"]
                    for fact in need.get("resolved_facts") or []
                    if fact.get("writer_task_id")
                }
            )
            retrieved_writer_ids = [
                task_id for task_id in required_writer_ids if task_id in retrieved_set
            ]
            missing_writer_ids = [
                task_id for task_id in required_writer_ids if task_id not in retrieved_set
            ]
            fact_visibility = []
            for fact_id, fact in sorted(required_facts.items()):
                value = str(fact.get("value") or "")
                normalized_value = cls._normalize_evidence_text(value)
                writer_task_id = str(fact["writer_task_id"])
                visible = bool(normalized_value) and any(
                    f" {normalized_value} " in f" {text} "
                    for text in retrieved_text_by_task.get(writer_task_id, [])
                )
                numeric = bool(VISIBLE_LITERAL_PATTERN.search(value))
                fact_visibility.append(
                    {
                        "fact_id": fact_id,
                        "writer_task_id": writer_task_id,
                        "exact_value_visible": visible,
                        "is_numeric": numeric,
                    }
                )
            numeric_facts = [row for row in fact_visibility if row["is_numeric"]]
            memory_checks[str(check["check_id"])] = {
                "required_writer_task_ids": required_writer_ids,
                "retrieved_writer_task_ids": retrieved_writer_ids,
                "missing_writer_task_ids": missing_writer_ids,
                "all_required_writers_retrieved": not missing_writer_ids,
                "required_fact_visibility": fact_visibility,
                "all_required_facts_visible": bool(fact_visibility) and all(
                    row["exact_value_visible"] for row in fact_visibility
                ),
                "exact_numeric_facts_visible": sum(
                    row["exact_value_visible"] for row in numeric_facts
                ),
                "required_numeric_fact_count": len(numeric_facts),
            }
        return {
            "retrieved_task_ids": retrieved_task_ids,
            "memory_checks": memory_checks,
        }

    def _retrieved_support_facts(
        self,
        *,
        evaluator_projection: dict[str, Any],
        retrieved_memory: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        retrieved_text_by_task: dict[str, list[str]] = {}
        for record in retrieved_memory:
            task_id = str(
                (record.get("task_key") or {}).get("task_id")
                or record.get("task_id")
                or ""
            )
            if not task_id:
                continue
            text = "\n".join(
                str(turn.get("content") or "")
                for turn in record.get("source_turns") or []
                if isinstance(turn, dict)
            )
            retrieved_text_by_task.setdefault(task_id, []).append(
                self._normalize_evidence_text(text)
            )
        task_index = int(evaluator_projection["task_index"])
        result = []
        for fact in evaluator_projection["state_authority"]["facts"]:
            writer_task_id = str(fact.get("writer_task_id"))
            writer_texts = retrieved_text_by_task.get(writer_task_id) or []
            if not writer_texts:
                continue
            if self._task_number(str(fact["effective_from"])) > task_index:
                continue
            normalized_value = self._normalize_evidence_text(str(fact["value"]))
            if not normalized_value or not any(
                f" {normalized_value} " in f" {writer_text} "
                for writer_text in writer_texts
            ):
                continue
            result.append(
                {
                    "fact_id": fact["fact_id"],
                    "object_id": fact["object_id"],
                    "attribute": fact["attribute"],
                    "value": fact["value"],
                    "writer_task_id": fact["writer_task_id"],
                    "status_at_task": self._fact_status(fact, task_index),
                }
            )
        return result

    @staticmethod
    def _normalize_evidence_text(value: str) -> str:
        return re.sub(r"[\W_]+", " ", value.casefold()).strip()

    @staticmethod
    def _retrieved_record_key(record: dict[str, Any]) -> str:
        """Deduplicate repeated retrieval content without collapsing same-task memories.

        Native systems can return several distinct facts/notes from one task.  A
        task-only key would discard all but the last one before evaluator input
        construction.  The text-bearing source turns distinguish those memories;
        exact repeated content across turns still shares one key.
        """
        return json.dumps(
            [
                record.get("task_key") or record.get("task_id"),
                record.get("source_turns") or [],
            ],
            ensure_ascii=False,
            sort_keys=True,
        )

    @staticmethod
    def _memory_task_id(record: dict[str, Any]) -> str:
        return str(
            (record.get("task_key") or {}).get("task_id")
            or record.get("task_id")
            or ""
        )

    @classmethod
    def _validate_memory_context(
        cls,
        records: list[dict[str, Any]],
        *,
        expected_persona_id: str | None = None,
        expected_recent_task_id: str | None,
        expect_rag: bool = False,
        allow_recent_only: bool = False,
    ) -> None:
        if expected_persona_id is not None:
            foreign = [
                cls._memory_task_id(record)
                for record in records
                if str((record.get("task_key") or {}).get("persona_id") or "")
                != expected_persona_id
            ]
            if foreign:
                raise ValueError(
                    "memory context contains records from another persona: "
                    + ", ".join(foreign)
                )
        if expected_recent_task_id is None:
            if records:
                raise ValueError("memory context must be empty before the first completed task")
            return
        # The rank-1 record is always the immediately preceding completed task.
        # Later ranks are this turn's similarity-ranked older tasks: at least
        # one once two tasks exist, more when they fit the shared budget.
        expected_minimum = 1 if allow_recent_only else (2 if expect_rag else 1)
        if len(records) < expected_minimum:
            raise ValueError(
                f"memory context must contain at least {expected_minimum} record(s) "
                "for recent plus similarity-ranked older tasks"
            )
        recent = records[0]
        if (
            recent.get("retrieval_kind") != "recent"
            or recent.get("rank") != 1
            or cls._memory_task_id(recent) != expected_recent_task_id
        ):
            raise ValueError("recent memory must be the immediately preceding completed task")
        older_task_ids = []
        for expected_rank, record in enumerate(records[1:], start=2):
            if record.get("retrieval_kind") != "rag" or record.get("rank") != expected_rank:
                raise ValueError(
                    "memory after the recent record must be similarity-ranked older tasks "
                    f"(expected rank {expected_rank})"
                )
            task_id = cls._memory_task_id(record)
            if task_id == expected_recent_task_id or task_id in older_task_ids:
                raise ValueError("similarity-ranked memory records must be distinct")
            older_task_ids.append(task_id)

    @staticmethod
    def _usage_by_role(responses: list[tuple[str, LLMResponse]]) -> dict[str, dict[str, int]]:
        result: dict[str, dict[str, int]] = {}
        for role, response in responses:
            totals = result.setdefault(
                role,
                {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "calls": 0},
            )
            totals["calls"] += 1
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                value = response.token_usage.get(key)
                if isinstance(value, int):
                    totals[key] += value
        return result

    def _degraded_task_record(
        self,
        *,
        key: tuple[str, str],
        task: dict[str, Any],
        error: Exception,
    ) -> dict[str, Any]:
        """Record a task whose interaction could not complete.

        It is kept in the ordered stream as a failed interaction with no
        evaluation: the memory-dependent successors see an honest gap rather
        than a fabricated answer, and the run continues.
        """
        return {
            "result": {
                "schema_version": "personsim_task_run_v1",
                "run_id": self.config.run_id,
                "setting": "lifelong",
                "task_key": {"persona_id": key[0], "task_id": key[1]},
                "task_index": task["task_index"],
                "period_id": task["period_id"],
                "thread_id": task["thread_id"],
                "transcript": [],
                "terminal_signal": "Error",
                "interaction_success": False,
                "degraded": True,
                "degraded_reason": safe_error_message(error),
                "retrievals_by_turn": [],
                "simulator_memory_context": [],
                "token_usage": {},
                "memory_budget": None,
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
        }

    def _run_task_interaction(
        self,
        *,
        key: tuple[str, str],
        persona: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        self._task_retrieval_failure = None
        task = self._bundle._runtime_tasks[key]
        simulator_task = project_simulator_view(self._bundle, key[0], key[1])
        persona_view = self._persona_view(persona)
        transcript: list[dict[str, Any]] = []
        responses: list[tuple[str, LLMResponse]] = []
        retrievals_by_turn = []
        all_retrieved: dict[str, dict[str, Any]] = {}
        simulator_query = "\n".join(
            [
                str(simulator_task["request"]["text"]),
                *(str(cue["text"]) for cue in simulator_task["cues"]),
            ]
        )
        simulator_memory = self.memory_store.retrieve(
            simulator_query,
            self.config.memory_count_limit,
        )
        simulator_retrieval_failed = self._note_retrieval_failure(
            simulator_memory,
            expected_rag=len(self._completed_memory_task_ids) >= 2,
        )
        self._validate_memory_context(
            simulator_memory,
            allow_recent_only=simulator_retrieval_failed,
            expected_persona_id=key[0],
            expected_recent_task_id=(
                self._completed_memory_task_ids[-1]
                if self._completed_memory_task_ids
                else None
            ),
            expect_rag=len(self._completed_memory_task_ids) >= 2,
        )
        protected_values = self._exclude_visible_protected_values(
            task=simulator_task,
            protected_values=sorted(
            set(self._protected_user_values(key=key, task=task))
            | set(
                self._protected_memory_values(
                    persona_id=key[0],
                    memory_context=simulator_memory,
                )
            )
            ),
        )

        for cue_id, user_turn, agent_turn in (("cue_01", 1, 2), ("cue_02", 3, 4)):
            message, cue_responses = self._simulator_cue(
                persona=persona_view,
                task=simulator_task,
                transcript=transcript,
                memory_context=simulator_memory,
                cue_id=cue_id,
                protected_values=protected_values,
                task_id=key[1],
            )
            responses.extend(("user_simulator", item) for item in cue_responses)
            transcript.append({"role": "user", "content": message})
            answer, retrieved, agent_response = self._agent_turn(
                key=key,
                task=task,
                transcript=transcript,
                turn_index=agent_turn,
            )
            responses.append(("tested_agent", agent_response))
            retrievals_by_turn.append({"turn_index": agent_turn, "records": retrieved,
                                       "memory_budget": copy.deepcopy(getattr(self.memory_store, "last_retrieval_audit", None))})
            for record in retrieved:
                record_key = self._retrieved_record_key(record)
                all_retrieved[record_key] = record
            transcript.append({"role": "assistant", "content": answer})

        operation, operation_responses = self._simulator_operation(
            persona=persona_view,
            task=simulator_task,
            transcript=transcript,
            memory_context=simulator_memory,
            final_turn=False,
            protected_values=protected_values,
            task_id=key[1],
        )
        responses.extend(("user_simulator", item) for item in operation_responses)
        transcript.append({"role": "user", "content": operation["user_message"]})
        terminal_signal = operation["operation"]
        if terminal_signal == "Continue":
            answer, retrieved, agent_response = self._agent_turn(
                key=key,
                task=task,
                transcript=transcript,
                turn_index=6,
            )
            responses.append(("tested_agent", agent_response))
            retrievals_by_turn.append({"turn_index": 6, "records": retrieved,
                                       "memory_budget": copy.deepcopy(getattr(self.memory_store, "last_retrieval_audit", None))})
            for record in retrieved:
                record_key = self._retrieved_record_key(record)
                all_retrieved[record_key] = record
            transcript.append({"role": "assistant", "content": answer})
            operation, operation_responses = self._simulator_operation(
                persona=persona_view,
                task=simulator_task,
                transcript=transcript,
                memory_context=simulator_memory,
                final_turn=True,
                protected_values=protected_values,
                task_id=key[1],
            )
            responses.extend(("user_simulator", item) for item in operation_responses)
            transcript.append({"role": "user", "content": operation["user_message"]})
            terminal_signal = operation["operation"]

        retrieved_memory = list(all_retrieved.values())
        answer = next(
            (str(turn["content"]) for turn in reversed(transcript) if turn["role"] == "assistant"),
            "",
        )
        evaluator_input = self.build_evaluator_input(
            key=key,
            task=task,
            transcript=transcript,
            retrieved_memory=retrieved_memory,
            tested_agent_answer=answer,
        )
        memory_record = {
            "task_key": {"persona_id": key[0], "task_id": key[1]},
            "task_id": key[1],
            "task_index": task["task_index"],
            "source_turns": self._clean_transcript(transcript),
            "interaction_success": terminal_signal == "Accept",
        }
        result = {
            "schema_version": "personsim_task_run_v1",
            "run_id": self.config.run_id,
            "setting": "lifelong",
            "task_key": memory_record["task_key"],
            "task_index": task["task_index"],
            "period_id": task["period_id"],
            "thread_id": task["thread_id"],
            "transcript": memory_record["source_turns"],
            "terminal_signal": terminal_signal,
            "interaction_success": memory_record["interaction_success"],
            "retrievals_by_turn": [
                {
                    "turn_index": row["turn_index"],
                    **({"memory_budget": row["memory_budget"]} if self.config.recent_token_budget is not None else {}),
                    "records": [
                        {
                            "task_key": copy.deepcopy(record.get("task_key")),
                            "retrieval_kind": record.get("retrieval_kind"),
                            "retrieval_score": record.get("retrieval_score"),
                            "rank": record.get("rank"),
                        }
                        for record in row["records"]
                    ],
                }
                for row in retrievals_by_turn
            ],
            "simulator_memory_context": [
                {
                    "task_key": copy.deepcopy(record.get("task_key")),
                    "retrieval_kind": record.get("retrieval_kind"),
                    "retrieval_score": record.get("retrieval_score"),
                    "rank": record.get("rank"),
                }
                for record in simulator_memory
            ],
            "token_usage": self._usage_by_role(responses),
            "memory_budget": copy.deepcopy(
                getattr(self.memory_store, "last_retrieval_audit", None)
            ),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        return result, memory_record, evaluator_input

    def run(self) -> dict[str, Any]:
        frozen_config_path = self.output_dir / "run_config.json"
        if self.config.resume and frozen_config_path.is_file():
            frozen = json.loads(frozen_config_path.read_text(encoding="utf-8"))
            preliminary = {
                "data_dir": str(self.config.data_dir.resolve()),
                "persona_id": self.config.persona_id,
                "runtime_lifeline_sha256": self._file_sha256(self._dataset_paths()[0]),
                "eval_aggregate_sha256": self._file_sha256(self._dataset_paths()[1]),
            }
            mismatches = [
                field
                for field, value in preliminary.items()
                if frozen.get(field) != value
            ]
            if mismatches:
                raise ValueError(
                    "resume configuration does not match the frozen run identity: "
                    + ", ".join(mismatches)
                )
        preflight = self.preflight()
        bundle, personas = self._load()
        selected = self._selected_tasks()
        if self.output_dir.exists() and not self.config.resume:
            raise FileExistsError(f"run output already exists: {self.output_dir}")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._write_json(self.output_dir / "preflight.json", preflight)
        run_config = self._run_config_record(selected)
        run_config_path = self.output_dir / "run_config.json"
        if run_config_path.is_file():
            existing_config = json.loads(run_config_path.read_text(encoding="utf-8"))
            self._validate_resume_config(existing=existing_config, current=run_config)
        else:
            self._write_json(run_config_path, run_config)

        interaction_path = self.output_dir / "interaction_results.jsonl"
        evaluator_input_path = self.output_dir / "evaluation_inputs.jsonl"
        evaluation_path = self.output_dir / "evaluation_results.jsonl"
        task_results_path = self.output_dir / "task_results.jsonl"
        memory_path = self.output_dir / "memory_records.jsonl"
        embedding_path = self.output_dir / "memory_embeddings.jsonl"

        legacy_results = self._read_jsonl(task_results_path)
        interaction_results = self._read_jsonl(interaction_path)
        evaluation_results = self._read_jsonl(evaluation_path)
        evaluator_inputs = self._read_jsonl(evaluator_input_path)
        if self.config.resume or self.config.stop_on_degraded:
            # Degraded rows are retryable transport outcomes, not immutable
            # semantic results.  Resume always removes them; stopping mode also
            # discards the suffix because later tasks were built against a
            # missing memory predecessor.  Historical runtime_errors.jsonl
            # stays append-only.
            ordered_ids: list[str] = []
            seen: set[str] = set()
            for row in interaction_results:
                task_id = str((row.get("task_key") or {}).get("task_id"))
                if task_id not in seen:
                    seen.add(task_id)
                    ordered_ids.append(task_id)
            evaluated_ids = {
                str((row.get("task_key") or {}).get("task_id"))
                for row in evaluation_results
                if (row.get("evaluation") or {}).get("pass") is not None
            }
            input_ids = {
                str((row.get("task_key") or {}).get("task_id"))
                for row in evaluator_inputs
            }
            # Any incomplete interaction stops the ordered chain: its
            # successors were never built, so resume must replay the suffix.
            # In deferred mode, however, a successful interaction is reusable
            # even when no verdict exists yet; judging happens post-hoc.
            retry_ids: set[str] = set()
            for task_id in ordered_ids:
                row = next(
                    item for item in interaction_results
                    if str((item.get("task_key") or {}).get("task_id")) == task_id
                )
                if (
                    row.get("degraded") is True
                    or task_id not in input_ids
                    or (
                        not self.config.defer_evaluation
                        and task_id not in evaluated_ids
                    )
                ):
                    retry_ids = set(ordered_ids[ordered_ids.index(task_id):])
                    break
            if retry_ids:
                interaction_results = [
                    row for row in interaction_results
                    if str((row.get("task_key") or {}).get("task_id")) not in retry_ids
                ]
                evaluation_results = [
                    row for row in self._latest_by_task(evaluation_results)
                    if str((row.get("task_key") or {}).get("task_id")) not in retry_ids
                ]
                evaluator_inputs = [
                    row for row in evaluator_inputs
                    if str((row.get("task_key") or {}).get("task_id")) not in retry_ids
                ]
                legacy_results = [
                    row for row in legacy_results
                    if str((row.get("task_key") or {}).get("task_id")) not in retry_ids
                ]
                self._write_jsonl(interaction_path, interaction_results)
                self._write_jsonl(evaluation_path, evaluation_results)
                self._write_jsonl(evaluator_input_path, evaluator_inputs)
                self._write_jsonl(task_results_path, legacy_results)
        # Older resumes appended a second copy of an already-evaluated row.
        # Normalize all per-task artifacts to one row per task before the
        # completed-ID sets are built.
        interaction_results = self._latest_by_task(interaction_results)
        evaluation_results = self._latest_by_task(evaluation_results)
        evaluator_inputs = self._latest_by_task(evaluator_inputs)
        legacy_results = self._latest_by_task(legacy_results)
        self._write_jsonl(interaction_path, interaction_results)
        self._write_jsonl(evaluation_path, evaluation_results)
        self._write_jsonl(evaluator_input_path, evaluator_inputs)
        self._write_jsonl(task_results_path, legacy_results)
        memory_records = self._read_jsonl(memory_path)
        if self.config.resume or self.config.stop_on_degraded:
            memory_records = self._latest_by_task(memory_records)
        self._write_jsonl(memory_path, memory_records)
        if not interaction_results and legacy_results:
            interaction_results = [
                {key: copy.deepcopy(value) for key, value in row.items() if key != "evaluation"}
                for row in legacy_results
            ]
            self._write_jsonl(interaction_path, interaction_results)
        if not evaluation_results and legacy_results:
            evaluation_results = [
                {
                    "schema_version": "personsim_async_evaluation_v1",
                    "run_id": self.config.run_id,
                    "task_key": copy.deepcopy(row["task_key"]),
                    "task_index": row["task_index"],
                    "evaluation": copy.deepcopy(row["evaluation"]),
                    "token_usage": {
                        "evaluator": copy.deepcopy(
                            (row.get("token_usage") or {}).get("evaluator") or {}
                        )
                    },
                    "evaluator_input_sha256": None,
                    "created_at": row.get("created_at"),
                }
                for row in legacy_results
                if isinstance(row.get("evaluation"), dict)
            ]
            self._write_jsonl(evaluation_path, evaluation_results)

        embedding_records = self._read_jsonl(embedding_path)
        if self.config.resume:
            # Duplicate appends from older resumes collapse to the latest row.
            embedding_records = self._latest_by_task(embedding_records)
        memory_records, memory_repaired = self._reconcile_memory_records(
            task_results=interaction_results,
            memory_records=memory_records,
        )
        if memory_repaired:
            self._write_jsonl(
                self.output_dir / "memory_records.jsonl",
                memory_records,
            )
        persisted_vectors = self._reconcile_memory_embeddings(
            memory_records=memory_records,
            embedding_records=embedding_records,
        )
        interaction_ids = {
            str((row.get("task_key") or {}).get("task_id"))
            for row in interaction_results
            if row.get("degraded") is not True
        }
        evaluated_ids = {
            str((row.get("task_key") or {}).get("task_id"))
            for row in evaluation_results
            if (row.get("evaluation") or {}).get("pass") is not None
        }
        # Tasks whose interaction could not complete after retries.  They keep
        # their place in the ordered stream and are reported separately.
        input_by_id = {
            str((row.get("task_key") or {}).get("task_id")): row["evaluator_input"]
            for row in evaluator_inputs
        }
        self._completed_memory_task_ids = [
            self._memory_task_id(record) for record in memory_records
        ]
        if memory_records:
            restored_vectors = self.memory_store.write(
                memory_records,
                vectors=persisted_vectors,
            )
            if len(restored_vectors) != len(memory_records):
                raise RuntimeError("memory store did not return one embedding per memory")
            normalized_embeddings = [
                self._memory_embedding_record(record=record, vector=vector)
                for record, vector in zip(memory_records, restored_vectors)
            ]
            if normalized_embeddings != embedding_records:
                self._write_jsonl(embedding_path, normalized_embeddings)
            embedding_records = normalized_embeddings
        active_key: tuple[str, str] | None = None
        pending: dict[Future[dict[str, Any]], tuple[str, str]] = {}

        def persist_evaluation(future: Future[dict[str, Any]]) -> None:
            row = future.result()
            task_id = str(row["task_key"]["task_id"])
            if task_id in evaluated_ids:
                return
            for index, existing in enumerate(evaluation_results):
                if str((existing.get("task_key") or {}).get("task_id")) == task_id:
                    evaluation_results[index] = row
                    break
            else:
                evaluation_results.append(row)
            evaluated_ids.add(task_id)
            self._append_jsonl(evaluation_path, row)
            merged = self._merge_async_results(
                selected=selected,
                interactions=interaction_results,
                evaluations=evaluation_results,
            )
            self._write_jsonl(task_results_path, merged)
            self._write_json(
                self.output_dir / "summary.json",
                self._summary(
                    merged,
                    status="running",
                    interaction_completed_task_count=len(interaction_results),
                ),
            )

        try:
            with ThreadPoolExecutor(
                max_workers=self.config.evaluation_workers,
                thread_name_prefix="personsim-evaluator",
            ) as executor:
                for key in selected:
                    if self.config.defer_evaluation:
                        break
                    if key[1] in interaction_ids and key[1] not in evaluated_ids:
                        if key[1] not in input_by_id:
                            raise ValueError(
                                f"{key[1]}: completed interaction is missing its frozen evaluator input"
                            )
                        pending[
                            executor.submit(
                                self._evaluate_record,
                                key=key,
                                evaluator_input=input_by_id[key[1]],
                            )
                        ] = key

                bundle_for_task = self._bundle
                for key in selected:
                    if key[1] in interaction_ids:
                        continue
                    active_key = key
                    task_view = bundle_for_task._runtime_tasks[key]
                    try:
                        result, memory_record, evaluator_input = self._run_task_interaction(
                            key=key,
                            persona=personas[key[0]],
                        )
                    except Exception as error:
                        # Every write to a per-task artifact happens only after
                        # the whole interaction, native write, and embedding
                        # succeed.  A failure therefore leaves an unmodified
                        # prefix, making resume an exact replay.
                        if self.config.stop_on_degraded:
                            self._append_jsonl(
                                self.output_dir / "runtime_errors.jsonl",
                                {
                                    "schema_version": "personsim_runtime_error_v1",
                                    "run_id": self.config.run_id,
                                    "task_key": {"persona_id": key[0], "task_id": key[1]},
                                    "error_type": safe_error_details(error)["exception_type"],
                                    "message": safe_error_message(error),
                                    "degraded": True,
                                    "created_at": datetime.now(timezone.utc).isoformat(),
                                },
                            )
                            if self.config.defer_evaluation:
                                self._write_jsonl(task_results_path, [])
                                summary = self._summary(
                                    [
                                        {**copy.deepcopy(row), "evaluation": {}}
                                        for row in interaction_results
                                        if row.get("degraded") is not True
                                    ],
                                    status="run_degraded",
                                    interaction_completed_task_count=len(interaction_results),
                                )
                                summary["evaluation_deferred"] = True
                            else:
                                merged = self._merge_async_results(
                                    selected=selected,
                                    interactions=interaction_results,
                                    evaluations=evaluation_results,
                                )
                                self._write_jsonl(task_results_path, merged)
                                summary = self._summary(
                                    merged,
                                    status="degraded",
                                    interaction_completed_task_count=len(interaction_results),
                                )
                            summary["degraded_task_count"] = 1
                            self._write_json(self.output_dir / "summary.json", summary)
                            return summary
                        # Legacy continue-on-degraded mode: preserve the honest
                        # gap in the ordered stream (the recent-memory chain
                        # deliberately skips it).
                        failed = self._degraded_task_record(
                            key=key, task=task_view, error=error
                        )
                        interaction_results.append(failed["result"])
                        interaction_ids.add(key[1])
                        self._append_jsonl(interaction_path, failed["result"])
                        evaluation_results.append(
                            {
                                "schema_version": "personsim_async_evaluation_v1",
                                "run_id": self.config.run_id,
                                "task_key": {"persona_id": key[0], "task_id": key[1]},
                                "task_index": task_view["task_index"],
                                "evaluation": {
                                    "schema_version": "personsim_evaluation_result_v1",
                                    "task_id": key[1],
                                    "pass": None,
                                    "failures": {},
                                    "check_failures": {},
                                    "global_failures": {},
                                    "degraded": True,
                                    "structural_error": "interaction_incomplete",
                                },
                                "token_usage": {},
                                "created_at": datetime.now(timezone.utc).isoformat(),
                            }
                        )
                        evaluated_ids.add(key[1])
                        self._append_jsonl(
                            self.output_dir / "runtime_errors.jsonl",
                            {
                                "schema_version": "personsim_runtime_error_v1",
                                "run_id": self.config.run_id,
                                "task_key": {"persona_id": key[0], "task_id": key[1]},
                                "error_type": safe_error_details(error)["exception_type"],
                                "message": safe_error_message(error),
                                "degraded": True,
                                "created_at": datetime.now(timezone.utc).isoformat(),
                            },
                        )
                        continue
                    interaction_results.append(result)
                    interaction_ids.add(key[1])
                    embedded = self.memory_store.write([memory_record])
                    if len(embedded) != 1:
                        raise RuntimeError("memory store did not return the new memory embedding")
                    embedding_record = self._memory_embedding_record(
                        record=memory_record,
                        vector=embedded[0],
                    )
                    memory_records.append(memory_record)
                    embedding_records.append(embedding_record)
                    frozen_input = {
                        "schema_version": "personsim_frozen_evaluator_input_v1",
                        "run_id": self.config.run_id,
                        "task_key": copy.deepcopy(result["task_key"]),
                        "task_index": result["task_index"],
                        "evaluator_input_sha256": self._json_sha256(evaluator_input),
                        "evaluator_input": evaluator_input,
                        "created_at": datetime.now(timezone.utc).isoformat(),
                    }
                    evaluator_inputs.append(frozen_input)
                    input_by_id[key[1]] = evaluator_input
                    self._append_jsonl(interaction_path, result)
                    self._append_jsonl(
                        memory_path, memory_record
                    )
                    self._append_jsonl(embedding_path, embedding_record)
                    self._append_jsonl(evaluator_input_path, frozen_input)
                    self._completed_memory_task_ids.append(key[1])
                    if not self.config.defer_evaluation:
                        pending[
                            executor.submit(
                                self._evaluate_record,
                                key=key,
                                evaluator_input=evaluator_input,
                            )
                        ] = key

                    for future in [item for item in pending if item.done()]:
                        active_key = pending.pop(future)
                        persist_evaluation(future)

                    merged = self._merge_async_results(
                        selected=selected,
                        interactions=interaction_results,
                        evaluations=evaluation_results,
                    )
                    self._write_json(
                        self.output_dir / "summary.json",
                        self._summary(
                            merged,
                            status="running",
                            interaction_completed_task_count=len(interaction_results),
                        ),
                    )

                for future in as_completed(list(pending)):
                    active_key = pending[future]
                    persist_evaluation(future)
        except Exception as error:
            error_record: dict[str, Any] = {
                "schema_version": "personsim_runtime_error_v1",
                "run_id": self.config.run_id,
                "task_key": (
                    {"persona_id": active_key[0], "task_id": active_key[1]}
                    if active_key is not None
                    else None
                ),
                "error_type": safe_error_details(error)["exception_type"],
                "message": safe_error_message(error),
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            if isinstance(error, RuntimeInteractionError):
                error_record["diagnostics"] = [safe_diagnostics(item) for item in error.diagnostics]
            self._append_jsonl(self.output_dir / "runtime_errors.jsonl", error_record)
            self._write_json(
                self.output_dir / "summary.json",
                self._summary(
                    self._merge_async_results(
                        selected=selected,
                        interactions=interaction_results,
                        evaluations=evaluation_results,
                    ),
                    status="failed",
                    interaction_completed_task_count=len(interaction_results),
                ),
            )
            raise
        if self.config.defer_evaluation:
            # Run phase: interactions and memory are complete, evaluation is a
            # separate post-hoc pass over the frozen evaluator inputs.
            run_results = [
                {
                    **copy.deepcopy(row),
                    "evaluation": {},
                }
                for row in interaction_results
            ]
            self._write_jsonl(task_results_path, [])
            summary = self._summary(
                run_results,
                status=("run_degraded" if any(row.get("degraded") is True for row in run_results)
                        else "run_complete"),
                interaction_completed_task_count=len(interaction_results),
            )
            summary["evaluation_deferred"] = True
            self._write_json(self.output_dir / "summary.json", summary)
            return summary
        task_results = self._merge_async_results(
            selected=selected,
            interactions=interaction_results,
            evaluations=evaluation_results,
        )
        self._write_jsonl(task_results_path, task_results)
        self._write_jsonl(
            evaluation_path, self._latest_by_task(evaluation_results)
        )
        summary = self._summary(
            task_results,
            status="complete",
            interaction_completed_task_count=len(interaction_results),
        )
        self._write_json(self.output_dir / "summary.json", summary)
        return summary

    def _run_config_record(self, selected: list[tuple[str, str]]) -> dict[str, Any]:
        record = {
            "schema_version": "personsim_run_config_v2",
            "run_id": self.config.run_id,
            "setting": "lifelong",
            "protocol": "sequential_interaction_async_evaluation_v1",
            "data_dir": str(self.config.data_dir.resolve()),
            "dataset": self.config.dataset,
            "runtime_lifeline_sha256": self._file_sha256(self._dataset_paths()[0]),
            "eval_aggregate_sha256": self._file_sha256(self._dataset_paths()[1]),
            "persona_id": self.config.persona_id,
            "task_ids": [task_id for _, task_id in selected],
            "max_turns": self.config.max_turns,
            "memory_count_limit": self.config.memory_count_limit,
            "memory_protocol_id": MEMORY_PROTOCOL_ID,
            "common_prompt_sha256": COMMON_TESTED_AGENT_PROMPT_SHA256,
            "memory_token_budget": LONG_TERM_MEMORY_TOKEN_BUDGET,
            "memory_token_budget_enforced": True,
            "memory_budget_scope": (
                "agent-visible target-user self memory per tested-agent turn, "
                "measured with o200k_base; NaiveRAG packs recent plus as many "
                "similarity-ranked older transcripts as fit"
            ),
            "peer_memory_token_budget_per_source_user": PEER_MEMORY_TOKEN_BUDGET_PER_SOURCE_USER,
            "live": self.config.live,
            "evaluation_workers": self.config.evaluation_workers,
            "evaluation_strategy": self.config.evaluation_strategy,
            "evaluator_secondary_model": self.config.evaluator_secondary_model,
            "evaluation_deferred": self.config.defer_evaluation,
            "models": {
                role: settings.model for role, settings in self.role_settings.items()
            },
            # Credentials and URLs deliberately excluded. max_output_tokens is
            # sent as max_tokens (visible output + provider hidden reasoning).
            "completion_settings": {
                role: {
                    "model": settings.model,
                    "temperature": settings.temperature,
                    "max_output_tokens": settings.max_output_tokens,
                    "request_parameter": "max_tokens",
                    "timeout_seconds": settings.timeout_seconds,
                    "max_retries": settings.max_retries,
                }
                for role, settings in self.role_settings.items()
            },
            "embedding_model": self.embedding_settings.model,
            "embedding_dimensions": self.embedding_settings.dimensions,
        }
        if self.config.recent_token_budget is not None:
            record.update({
                "memory_protocol_id": "naiverag_independent_recent_older_v4",
                "common_prompt_sha256": COMMON_TESTED_AGENT_PROMPT_SHA256,
                "recent_memory_token_budget": self.config.recent_token_budget,
                "older_memory_token_budget": LONG_TERM_MEMORY_TOKEN_BUDGET,
                "memory_token_budget": self.config.recent_token_budget + LONG_TERM_MEMORY_TOKEN_BUDGET,
                "memory_budget_scope": "independent recent and older pools; older keeps its full 2048-token allowance",
            })
        return record

    @staticmethod
    def _validate_resume_config(
        *, existing: dict[str, Any], current: dict[str, Any]
    ) -> None:
        identity_fields = (
            "run_id",
            "setting",
            "data_dir",
            "runtime_lifeline_sha256",
            "eval_aggregate_sha256",
            "persona_id",
            "max_turns",
            "memory_count_limit",
            "models",
            "embedding_model",
            "embedding_dimensions",
            "memory_protocol_id",
            "memory_token_budget",
            "memory_token_budget_enforced",
            "peer_memory_token_budget_per_source_user",
            "common_prompt_sha256",
            "evaluation_deferred",
            "live",
        )
        mismatches = [
            field for field in identity_fields if existing.get(field) != current.get(field)
        ]
        if existing.get("evaluation_strategy", "single") != current.get(
            "evaluation_strategy", "single"
        ):
            mismatches.append("evaluation_strategy")
        if existing.get("evaluator_secondary_model") != current.get(
            "evaluator_secondary_model"
        ):
            mismatches.append("evaluator_secondary_model")
        for field in ("recent_memory_token_budget", "older_memory_token_budget"):
            if existing.get(field) != current.get(field):
                mismatches.append(field)
        for role in ("tested_agent", "user_simulator", "evaluator"):
            before = (existing.get("completion_settings") or {}).get(role) or {}
            after = (current.get("completion_settings") or {}).get(role) or {}
            if before != after:
                mismatches.append(f"completion_settings.{role}")
        existing_tasks = existing.get("task_ids")
        current_tasks = current.get("task_ids")
        if existing_tasks != current_tasks:
            # A staged Lifelong run may safely grow its task horizon after a
            # short concurrency soak, but it may never reorder, replace, or
            # remove an already executed task.
            if not (
                isinstance(existing_tasks, list)
                and isinstance(current_tasks, list)
                and len(current_tasks) >= len(existing_tasks)
                and current_tasks[: len(existing_tasks)] == existing_tasks
            ):
                mismatches.append("task_ids")
        if mismatches:
            raise ValueError(
                "resume configuration does not match the frozen run identity: "
                + ", ".join(mismatches)
            )

    def _evaluate_record(
        self,
        *,
        key: tuple[str, str],
        evaluator_input: dict[str, Any],
    ) -> dict[str, Any]:
        voting: dict[str, Any] | None = None
        if self.config.evaluation_strategy == "2plus1":
            evaluation, responses, voting = self._evaluate_two_plus_one(
                key=key,
                evaluator_input=copy.deepcopy(evaluator_input),
            )
        else:
            evaluation, responses = self._evaluate_frozen_input(
                key=key,
                evaluator_input=copy.deepcopy(evaluator_input),
            )
        row = {
            "schema_version": "personsim_async_evaluation_v1",
            "run_id": self.config.run_id,
            "task_key": {"persona_id": key[0], "task_id": key[1]},
            "task_index": evaluator_input["task_index"],
            "evaluation": evaluation,
            "token_usage": self._usage_by_role(
                [("evaluator", response) for response in responses]
            ),
            "evaluator_input_sha256": self._json_sha256(evaluator_input),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        if voting is not None:
            row["evaluation_voting"] = voting
        return row

    @staticmethod
    def _merge_async_results(
        *,
        selected: list[tuple[str, str]],
        interactions: list[dict[str, Any]],
        evaluations: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        interaction_by_id = {
            str(row["task_key"]["task_id"]): row for row in interactions
        }
        evaluation_by_id = {
            str(row["task_key"]["task_id"]): row for row in evaluations
        }
        merged = []
        for _, task_id in selected:
            if task_id not in interaction_by_id or task_id not in evaluation_by_id:
                continue
            row = copy.deepcopy(interaction_by_id[task_id])
            evaluation_row = evaluation_by_id[task_id]
            row["evaluation"] = copy.deepcopy(evaluation_row["evaluation"])
            row.setdefault("token_usage", {}).update(
                copy.deepcopy(evaluation_row.get("token_usage") or {})
            )
            if "evaluation_voting" in evaluation_row:
                row["evaluation_voting"] = copy.deepcopy(
                    evaluation_row["evaluation_voting"]
                )
            merged.append(row)
        return merged

    @staticmethod
    def _json_sha256(value: Any) -> str:
        encoded = json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    @staticmethod
    def _file_sha256(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    @classmethod
    def _reconcile_memory_records(
        cls,
        *,
        task_results: list[dict[str, Any]],
        memory_records: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], bool]:
        reconciled = []
        for result in task_results:
            if result.get("degraded") is True:
                continue
            task_id = cls._memory_task_id(result)
            if not task_id:
                raise ValueError("completed task result is missing task identity")
            reconciled.append(
                {
                    "task_key": copy.deepcopy(result["task_key"]),
                    "task_id": task_id,
                    "task_index": result["task_index"],
                    "source_turns": copy.deepcopy(result["transcript"]),
                    "interaction_success": bool(result["interaction_success"]),
                }
            )
        return reconciled, reconciled != memory_records

    def _memory_embedding_record(
        self,
        *,
        record: dict[str, Any],
        vector: list[float],
    ) -> dict[str, Any]:
        text = render_source_turns(record)
        if not text:
            raise ValueError("memory record cannot be embedded without natural source turns")
        if not vector:
            raise ValueError("memory embedding vector cannot be empty")
        return {
            "schema_version": "personsim_memory_embedding_v1",
            "task_key": copy.deepcopy(record["task_key"]),
            "task_id": self._memory_task_id(record),
            "task_index": record["task_index"],
            "embedding_model": self.embedding_settings.model,
            "embedding_dimensions": len(vector),
            "memory_text_sha256": "sha256:"
            + hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "vector": list(vector),
        }

    def _reconcile_memory_embeddings(
        self,
        *,
        memory_records: list[dict[str, Any]],
        embedding_records: list[dict[str, Any]],
    ) -> list[list[float] | None]:
        by_task_id: dict[str, dict[str, Any]] = {}
        for row in embedding_records:
            task_id = self._memory_task_id(row)
            if not task_id:
                raise ValueError("persisted memory embedding is missing task identity")
            if task_id in by_task_id:
                raise ValueError(f"duplicate persisted memory embedding: {task_id}")
            by_task_id[task_id] = row

        vectors: list[list[float] | None] = []
        for record in memory_records:
            task_id = self._memory_task_id(record)
            row = by_task_id.get(task_id)
            if row is None:
                vectors.append(None)
                continue
            expected = self._memory_embedding_record(
                record=record,
                vector=list(row.get("vector") or []),
            )
            for field in (
                "schema_version",
                "task_key",
                "task_id",
                "task_index",
                "embedding_model",
                "embedding_dimensions",
                "memory_text_sha256",
            ):
                if row.get(field) != expected[field]:
                    raise ValueError(
                        f"{task_id}: persisted memory embedding mismatch in {field}"
                    )
            vector = row.get("vector")
            if not isinstance(vector, list) or any(
                not isinstance(value, (int, float)) for value in vector
            ):
                raise ValueError(f"{task_id}: persisted memory embedding vector is invalid")
            vectors.append([float(value) for value in vector])
        return vectors

    def _summary(
        self,
        results: list[dict[str, Any]],
        *,
        status: str,
        interaction_completed_task_count: int | None = None,
    ) -> dict[str, Any]:
        evaluated = [
            result
            for result in results
            if isinstance(result.get("evaluation"), dict)
            and type(result["evaluation"].get("pass")) is bool
        ]
        selected_ids = set(self.config.task_ids)
        present_ids = {AggregateLifelineRunner._task_id_of(result) for result in results}
        resolved_ids = {AggregateLifelineRunner._task_id_of(result) for result in evaluated}
        missing_task_ids = [
            task_id for task_id in self.config.task_ids if task_id not in present_ids
        ]
        unresolved_task_ids = [
            task_id for task_id in self.config.task_ids if task_id not in resolved_ids
        ]
        evaluation_complete = (
            bool(selected_ids)
            and len(results) == len(self.config.task_ids)
            and present_ids == selected_ids
            and resolved_ids == selected_ids
            and len(evaluated) == len(results)
            and not any(result.get("degraded") is True for result in results)
            and not any(result["evaluation"].get("degraded") is True for result in results)
            and (
                interaction_completed_task_count is None
                or interaction_completed_task_count == len(self.config.task_ids)
            )
        )
        if status == "complete" and not evaluation_complete:
            status = "evaluation_incomplete"
        passed = [result for result in evaluated if result["evaluation"]["pass"] is True]
        interactions = [result for result in results if result["interaction_success"]]
        failure_counts: dict[str, int] = {}
        required_writer_count = 0
        retrieved_writer_count = 0
        memory_check_count = 0
        memory_check_retrieval_complete_count = 0
        required_fact_count = 0
        visible_fact_count = 0
        all_required_facts_visible_count = 0
        required_numeric_fact_count = 0
        visible_numeric_fact_count = 0
        for result in evaluated:
            for flag, failed in result["evaluation"].get("failures", {}).items():
                if failed is True:
                    failure_counts[flag] = failure_counts.get(flag, 0) + 1
            memory_checks = (
                result["evaluation"]
                .get("retrieval_diagnostics", {})
                .get("memory_checks", {})
            )
            for status_row in memory_checks.values():
                memory_check_count += 1
                required_writer_count += len(status_row["required_writer_task_ids"])
                retrieved_writer_count += len(status_row["retrieved_writer_task_ids"])
                if status_row["all_required_writers_retrieved"]:
                    memory_check_retrieval_complete_count += 1
                facts = status_row.get("required_fact_visibility") or []
                required_fact_count += len(facts)
                visible_fact_count += sum(
                    row.get("exact_value_visible") is True for row in facts
                )
                if status_row.get("all_required_facts_visible") is True:
                    all_required_facts_visible_count += 1
                required_numeric_fact_count += int(
                    status_row.get("required_numeric_fact_count") or 0
                )
                visible_numeric_fact_count += int(
                    status_row.get("exact_numeric_facts_visible") or 0
                )
        return {
            "schema_version": "personsim_lifelong_summary_v1",
            "run_id": self.config.run_id,
            "setting": "lifelong",
            "status": status,
            "persona_id": self.config.persona_id,
            "selected_task_count": len(self.config.task_ids),
            "completed_task_count": len(results),
            "interaction_completed_task_count": (
                len(results)
                if interaction_completed_task_count is None
                else interaction_completed_task_count
            ),
            "evaluated_task_count": len(evaluated),
            "evaluation_complete": evaluation_complete,
            "unresolved_task_ids": unresolved_task_ids,
            "missing_task_ids": missing_task_ids,
            "degraded_task_count": sum(
                1 for result in results if result.get("degraded") is True
            ),
            "evaluator_pass_rate": (
                len(passed) / len(evaluated) if evaluation_complete else None
            ),
            "resolved_evaluator_pass_rate": (
                len(passed) / len(evaluated) if evaluated else None
            ),
            "interaction_success_rate": len(interactions) / len(results) if results else None,
            "memory_retrieval": {
                "memory_check_count": memory_check_count,
                "memory_check_retrieval_complete_count": (
                    memory_check_retrieval_complete_count
                ),
                "required_writer_count": required_writer_count,
                "retrieved_required_writer_count": retrieved_writer_count,
                "required_writer_provenance_recall": (
                    retrieved_writer_count / required_writer_count
                    if required_writer_count
                    else None
                ),
                "required_fact_visibility": (
                    visible_fact_count / required_fact_count
                    if required_fact_count
                    else None
                ),
                "all_required_facts_visible_rate": (
                    all_required_facts_visible_count / memory_check_count
                    if memory_check_count
                    else None
                ),
                "exact_numeric_fact_visibility": (
                    visible_numeric_fact_count / required_numeric_fact_count
                    if required_numeric_fact_count
                    else None
                ),
            },
            "failure_counts": failure_counts,
        }

    @staticmethod
    def _append_jsonl(path: Path, value: dict[str, Any]) -> None:
        with path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")

    @staticmethod
    def _write_jsonl(path: Path, values: list[dict[str, Any]]) -> None:
        path.write_text(
            "".join(
                json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n"
                for value in values
            ),
            encoding="utf-8",
        )

    @staticmethod
    def _task_id_of(row: dict[str, Any]) -> str:
        return str((row.get("task_key") or {}).get("task_id") or row.get("task_id") or "")

    @classmethod
    def _latest_by_task(cls, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Keep the last readable row per task in first-seen task order."""
        order: list[str] = []
        latest: dict[str, dict[str, Any]] = {}
        for row in rows:
            task_id = cls._task_id_of(row)
            if task_id not in latest:
                order.append(task_id)
            latest[task_id] = row
        return [latest[task_id] for task_id in order]

    @staticmethod
    def _read_jsonl(path: Path) -> list[dict[str, Any]]:
        if not path.is_file():
            return []
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    @staticmethod
    def _write_json(path: Path, value: dict[str, Any]) -> None:
        path.write_text(
            json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
