import json

import pytest

from personsim_eval.runtime_prompts import (
    SCALING_PEER_MEMORY_POLICY_ID,
    SCALING_PEER_MEMORY_PROMPT_SHA256,
    build_scaling_tested_agent_messages,
    scaling_peer_policy_for_filter,
)


def test_evaluator_pass_policy_is_byte_compatible_with_frozen_default():
    expected = {
        'evaluator_pass_true_only_v1': 'retrievable_not_successful_template',
        'interaction_success_and_evaluator_pass_true_v1': 'not_present_after_source_filter',
    }
    for filter_id, failed_handling in expected.items():
        policy = scaling_peer_policy_for_filter(filter_id)
        assert policy['policy_id'] == SCALING_PEER_MEMORY_POLICY_ID
        assert policy['prompt_sha256'] == SCALING_PEER_MEMORY_PROMPT_SHA256
        assert policy['source_record_filter'] == filter_id
        assert policy['failed_interaction_handling'] == failed_handling


def test_unfiltered_policy_has_distinct_prompt_identity_and_metadata():
    policy = scaling_peer_policy_for_filter('none_all_frozen_records')
    assert policy['policy_id'] != SCALING_PEER_MEMORY_POLICY_ID
    assert policy['prompt_sha256'] != SCALING_PEER_MEMORY_PROMPT_SHA256
    assert 'unfiltered historical examples' in policy['system_prompt']
    assert 'evaluator-qualified examples' not in policy['system_prompt']
    assert policy['payload_policy']['source_eligibility_filter'] == 'none_all_frozen_records'
    assert policy['payload_policy']['failed_peer_interactions_are_templates'] is True
    assert policy['failed_interaction_handling'] == 'retrievable_not_successful_template'

    messages = build_scaling_tested_agent_messages(
        transcript=[], attachment={}, retrieved_memory=[],
        system_prompt=policy['system_prompt'],
    )
    assert messages[0]['content'] == policy['system_prompt']
    assert json.loads(messages[1]['content'])['peer_work_examples'] == []


def test_unknown_filter_is_rejected():
    with pytest.raises(ValueError, match='unsupported Scaling source-record filter'):
        scaling_peer_policy_for_filter('accidental-empty-filter')


if __name__ == '__main__':
    test_evaluator_pass_policy_is_byte_compatible_with_frozen_default()
    test_unfiltered_policy_has_distinct_prompt_identity_and_metadata()
    test_unknown_filter_is_rejected()
