from __future__ import annotations

from pathlib import Path

import pytest

from personsim_eval.aggregate_runner import AggregateLifelineRunner, AggregateRunConfig
from personsim_eval.models import LLMResponse, RoleSettings


PRIMARY = "dashscope.deepseek-v4.1-flash-1017"
SECONDARY = "dashscope.kimi-k3.1-pro"


def _runner(pass_values: list[bool | None]):
    runner = object.__new__(AggregateLifelineRunner)
    runner.config = AggregateRunConfig(
        data_dir=Path("data"),
        output_root=Path("outputs/test"),
        run_id="vote-test",
        evaluation_strategy="2plus1",
        evaluator_secondary_model=SECONDARY,
    )
    runner.role_settings = {"evaluator": RoleSettings(role="evaluator", model=PRIMARY)}
    runner.secondary_evaluator_settings = RoleSettings(
        role="evaluator", model=SECONDARY
    )
    remaining = list(pass_values)
    models = []

    def fake_evaluate(*, key, evaluator_input, evaluator_settings=None):
        value = remaining.pop(0)
        models.append(evaluator_settings.model)
        evaluation = {
            "pass": value,
            "failures": {"task_requirement_missing": value is False},
            "selected_by": evaluator_settings.model,
        }
        if value is None:
            evaluation["structural_error"] = "json_parse_error:test"
        return evaluation, [
            LLMResponse(
                content="{}",
                token_usage={"total_tokens": 10},
                metadata={"response_model": evaluator_settings.model},
            )
        ]

    runner._evaluate_frozen_input = fake_evaluate
    return runner, models


def _run(pass_values: list[bool | None]):
    runner, models = _runner(pass_values)
    evaluation, responses, audit = runner._evaluate_two_plus_one(
        key=("cap_002", "task_001"), evaluator_input={"task_index": 1}
    )
    return evaluation, responses, audit, models


def test_two_plus_one_stops_after_two_agreeing_valid_votes() -> None:
    evaluation, responses, audit, models = _run([True, True])

    assert evaluation["pass"] is True
    assert models == [PRIMARY, SECONDARY]
    assert len(responses) == 2
    assert audit["tiebreak_called"] is False
    assert audit["selected_vote"] == 1


def test_two_plus_one_uses_primary_tiebreak_and_selects_coherent_verdict() -> None:
    evaluation, responses, audit, models = _run([True, False, False])

    assert evaluation["pass"] is False
    assert evaluation["selected_by"] == SECONDARY
    assert models == [PRIMARY, SECONDARY, PRIMARY]
    assert len(responses) == 3
    assert audit["tiebreak_called"] is True
    assert audit["selected_vote"] == 2
    assert [vote["pass"] for vote in audit["votes"]] == [True, False, False]


@pytest.mark.parametrize("votes", [[None, None, True], [True, False, None]])
def test_two_plus_one_does_not_treat_missing_verdicts_as_a_majority(
    votes: list[bool | None],
) -> None:
    evaluation, _, audit, _ = _run(votes)

    assert evaluation["pass"] is None
    assert evaluation["structural_error"] == "two_plus_one_voting_unresolved"
    assert audit["selected_vote"] is None


def test_two_plus_one_requires_matching_secondary_configuration() -> None:
    with pytest.raises(ValueError, match="secondary_evaluator_settings"):
        AggregateLifelineRunner(
            AggregateRunConfig(
                data_dir=Path("data"),
                output_root=Path("outputs/test"),
                run_id="vote-test",
                evaluation_strategy="2plus1",
                evaluator_secondary_model=SECONDARY,
            ),
            role_settings={"evaluator": RoleSettings(role="evaluator", model=PRIMARY)},
        )
