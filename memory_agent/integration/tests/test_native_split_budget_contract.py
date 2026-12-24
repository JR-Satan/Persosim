"""Native self memory has independent recent and older 2048-token pools."""
import json

from integration.contracts import MemoryCandidate
from integration.fair_retrieval import count_agent_tokens, pack_long_term_candidates
from integration.prompts import build_native_scaling_tested_agent_messages
from personsim_eval.fair_memory_protocol import LONG_TERM_MEMORY_TOKEN_BUDGET


def test_recent_transcript_does_not_consume_native_older_budget():
    older = MemoryCandidate(
        memory_system='fixture', memory_id='older-native',
        text=('older synthetic memory ' * 2000).strip(),
        source_user_id='cap_002', source_task_ids=('task_001',),
        representation_type='summary', raw_score=1.0,
        score_kind='similarity', ranking_score=1.0, metadata={},
    )
    packed = pack_long_term_candidates(
        [older], recent_task_id=None, current_task_index=10,
        token_budget=LONG_TERM_MEMORY_TOKEN_BUDGET,
    )
    assert packed.audit['selected_token_count'] == LONG_TERM_MEMORY_TOKEN_BUDGET

    recent = [{
        'source_turns': [
            {'role': 'user', 'content': 'Recent synthetic transcript. ' * 100},
            {'role': 'assistant', 'content': 'Recent synthetic answer. ' * 100},
        ],
    }]
    messages = build_native_scaling_tested_agent_messages(
        transcript=[], attachment={}, recent_memory=recent,
        self_memory=list(packed.selected), peer_memory=[],
    )
    visible = json.loads(messages[1]['content'])['target_user_memory']
    assert len(visible) == 2
    recent_tokens = count_agent_tokens(visible[0]['text'])
    older_tokens = count_agent_tokens(visible[1]['text'])
    assert recent_tokens > 0
    assert older_tokens == LONG_TERM_MEMORY_TOKEN_BUDGET
    assert recent_tokens + older_tokens > LONG_TERM_MEMORY_TOKEN_BUDGET
    assert recent_tokens + older_tokens <= 2 * LONG_TERM_MEMORY_TOKEN_BUDGET


if __name__ == '__main__':
    test_recent_transcript_does_not_consume_native_older_budget()
