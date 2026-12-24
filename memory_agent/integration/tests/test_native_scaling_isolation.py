from dataclasses import replace
from pathlib import Path
import json

from integration.contracts import MemoryCandidate
from integration.native_runner import _audit_candidate, NativeScalingRunConfig, NativeScalingRunner
from integration.pool_manager import PopulationPoolManager
from integration.prompts import build_native_scaling_tested_agent_messages
from personsim_eval.runtime_prompts import SCALING_PEER_MEMORY_SYSTEM_PROMPT
from personsim_eval.fair_memory_protocol import LONG_TERM_MEMORY_TOKEN_BUDGET
from integration.fair_retrieval import pack_long_term_candidates, count_agent_tokens


def candidate(**kw):
    base = MemoryCandidate(memory_system="fixture", memory_id="summary", text="A summary shown once.",
        source_user_id="cap_001", source_task_ids=("task_001", "task_003"), representation_type="summary",
        raw_score=0.9, score_kind="similarity", ranking_score=0.9, metadata={})
    return replace(base, **kw)


def test_multitask_summaries_render_once_but_keep_all_audit_provenance():
    self_c = candidate(source_user_id="cap_002", source_task_ids=("task_001", "task_003", "task_005"))
    peer_c = candidate(text="Peer summary shown once.", source_task_ids=("task_010", "task_011", "task_012"))
    messages = build_native_scaling_tested_agent_messages(transcript=[{"role":"user","content":"Current"}],
        attachment={}, recent_memory=[], self_memory=[self_c], peer_memory=[peer_c])
    body = json.loads(messages[1]["content"])
    assert messages[0]["content"] == SCALING_PEER_MEMORY_SYSTEM_PROMPT
    assert body["target_user_memory"] == [{"representation_type":"summary", "text":self_c.text}]
    assert body["peer_work_examples"] == [{"representation_type":"summary", "text":peer_c.text}]
    assert messages[1]["content"].count("A summary shown once.") == 1
    assert len(_audit_candidate(self_c, retrieval_kind="rag", rank=2)) == 3
    assert len(_audit_candidate(peer_c, retrieval_kind="peer", rank=1)) == 3
    assert "source_task_ids" not in messages[1]["content"]


def test_scaling_excludes_current_task_before_top_k_even_in_a_summary(tmp_path: Path):
    contaminated = candidate(memory_id="contaminated", source_task_ids=("task_009","task_010"), ranking_score=0.99)
    allowed = candidate(memory_id="allowed", source_task_ids=("task_008",), ranking_score=0.8)
    class Shard:
        memory_system="fixture"
        persona_id="cap_001"
        def retrieve(self, query, limit): return [contaminated,allowed]
    pool = PopulationPoolManager(memory_system="fixture", shards={"cap_001":Shard()},
        eligible_task_ids_by_user={"cap_001":frozenset({"task_008","task_009","task_010"})}, eligibility_filter_id="fixture")
    runner = NativeScalingRunner.__new__(NativeScalingRunner)
    runner.config = NativeScalingRunConfig(data_dir=tmp_path, output_root=tmp_path, run_id="isolation",
        persona_id="cap_002", task_ids=("task_010",), condition_id="k1", candidate_user_ids=("cap_001",), peer_k=1)
    runner.peer_pool=pool;runner._fixed_peer_candidates=None;runner._fixed_peer_audit=None
    task={"request":{"text":"Current task"},"attachment":{}}
    selected=runner._peer_candidates(query="Current",key=("cap_002","task_010"),turn_index=2,task=task,
        transcript=[{"role":"user","content":"Opening"}])
    assert [x.memory_id for x in selected] == ["allowed"]
    assert pool.audit[-1]["excluded_task_id"] == "task_010"
    assert all("task_010" not in x.source_task_ids for x in selected)


def test_summary_budget_matches_single_visible_payload_not_source_count():
    c = candidate(source_user_id="cap_002",text=("word "*1000).strip(),source_task_ids=("task_001","task_002","task_003"))
    packed = pack_long_term_candidates([c], recent_task_id=None, current_task_index=10)
    messages = build_native_scaling_tested_agent_messages(transcript=[],attachment={},recent_memory=[],
        self_memory=list(packed.selected),peer_memory=[])
    body=json.loads(messages[1]["content"])
    visible=sum(count_agent_tokens(x["text"]) for x in body["target_user_memory"])
    assert visible == packed.audit["selected_token_count"]
    assert visible <= LONG_TERM_MEMORY_TOKEN_BUDGET
    assert body["peer_work_examples"] == []
