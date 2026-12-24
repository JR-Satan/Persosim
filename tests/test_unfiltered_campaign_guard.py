import hashlib

import pytest

from personsim_eval.runtime_prompts import scaling_peer_policy_for_filter
from scripts.run_scaling_k_campaign import _validate_guarded_workspace


def _workspace(tmp_path, filter_id):
    policy = scaling_peer_policy_for_filter(filter_id)
    source = tmp_path / 'source_memory'
    source.mkdir(exist_ok=True)
    index_path = source / 'memory_index.sqlite3'
    index_path.write_bytes(b'frozen-index')
    manifest = {
        'schema_version': 'personsim_scaling_workspace_manifest_v3',
        'peer_memory_policy_id': policy['policy_id'],
        'peer_memory_prompt_sha256': policy['prompt_sha256'],
        'target_persona_ids': ['cap_001'],
        'conditions': [{'condition_id': 'all_user_k_2', 'candidate_mode': 'all_user', 'peer_k': 2}],
        'execution_models': {'user_simulator': 'fixture-model'},
        'peer_retrieval_policy': {
            'scope': 'two_stage_per_task',
            'schedule_id': 'two_stage_q_short_then_freeze_v2',
        },
        'source_memory': {'inventory': [{
            'name': 'memory_index.sqlite3',
            'sha256': 'sha256:' + hashlib.sha256(index_path.read_bytes()).hexdigest(),
        }]},
    }
    preflight = {
        'schema_version': 'personsim_scaling_k_preflight_v3',
        'selected_target_persona_ids': ['cap_001'],
        'conditions': [{'condition_id': 'all_user_k_2', 'candidate_mode': 'all_user', 'peer_k': 2}],
        'execution_models': {'user_simulator': 'fixture-model'},
        'peer_retrieval_policy': {
            'scope': 'two_stage_per_task',
            'schedule_id': 'two_stage_q_short_then_freeze_v2',
        },
        'peer_memory_authority': {
            'policy_id': policy['policy_id'],
            'tested_agent_prompt_sha256': policy['prompt_sha256'],
        },
        'source_memory_bank': {
            'record_count': 2,
            'peer_memory_eligibility_filter': filter_id,
        },
    }
    peer_index = type('Index', (), {
        'records': [None, None],
        'embedding_dimensions': 1536,
        'metadata': {
            'peer_memory_eligibility_filter': filter_id,
            'record_count': 2,
        },
    })()
    return manifest, preflight, peer_index


def test_guard_accepts_explicit_unfiltered_policy(tmp_path):
    manifest, preflight, peer_index = _workspace(tmp_path, 'none_all_frozen_records')
    _validate_guarded_workspace(
        root=tmp_path, manifest=manifest, preflight=preflight, peer_index=peer_index,
    )


def test_guard_rejects_filter_and_policy_drift(tmp_path):
    manifest, preflight, peer_index = _workspace(tmp_path, 'none_all_frozen_records')
    preflight['source_memory_bank']['peer_memory_eligibility_filter'] = 'interaction_success_and_evaluator_pass_true_v1'
    with pytest.raises(ValueError, match='peer-memory policy mismatch'):
        _validate_guarded_workspace(
            root=tmp_path, manifest=manifest, preflight=preflight, peer_index=peer_index,
        )
