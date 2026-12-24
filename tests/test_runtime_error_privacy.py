"""Runtime error artifacts retain failure state without provider contents."""
import json

import pytest

from personsim_eval.aggregate_runner import (
    AggregateLifelineRunner, AggregateRunConfig, RuntimeInteractionError,
)
from personsim_eval.offline import (
    OfflineChatClient, OfflineEmbeddingClient, offline_role_settings, offline_embedding_settings,
)


def _runner(tmp_path, synthetic_data_dir, *, stop=True):
    return AggregateLifelineRunner(
        AggregateRunConfig(data_dir=synthetic_data_dir, output_root=tmp_path,
                           run_id='artificial-error-check', persona_id='cap_001',
                           task_ids=('task_001',), stop_on_degraded=stop, defer_evaluation=True),
        client=OfflineChatClient(fail_rate=0), role_settings=offline_role_settings(),
        embedding_client=OfflineEmbeddingClient(), embedding_settings=offline_embedding_settings(),
    )


@pytest.mark.parametrize('stop', [True, False])
def test_interaction_failure_keeps_marker_out_of_artifacts(tmp_path, synthetic_data_dir, monkeypatch, stop):
    marker = 'private-dialogue-' + 'x' * 24
    runner = _runner(tmp_path, synthetic_data_dir, stop=stop)
    def fail(**kwargs):
        raise RuntimeError(marker)
    monkeypatch.setattr(runner, '_run_task_interaction', fail)
    summary = runner.run()
    assert summary['degraded_task_count'] == 1
    artifacts = ''.join(p.read_text() for p in runner.output_dir.glob('*.json*'))
    assert marker not in artifacts
    errors = [json.loads(line) for line in (runner.output_dir / 'runtime_errors.jsonl').read_text().splitlines()]
    assert errors[0]['message'] == 'RuntimeError'


def test_outer_failure_drops_sensitive_diagnostics_and_preserves_exception(tmp_path, synthetic_data_dir, monkeypatch):
    marker = 'private-provider-' + 'x' * 24
    runner = _runner(tmp_path, synthetic_data_dir)
    error = RuntimeInteractionError(marker, [{'attempt': 2, 'response': marker, 'api_key': marker}])
    def fail(*args, **kwargs):
        raise error
    monkeypatch.setattr(runner.memory_store, 'write', fail)
    with pytest.raises(RuntimeInteractionError) as failure:
        runner.run()
    assert failure.value is error
    rows = [json.loads(line) for line in (runner.output_dir / 'runtime_errors.jsonl').read_text().splitlines()]
    assert rows[-1]['message'] == 'RuntimeInteractionError'
    assert rows[-1]['diagnostics'] == [{'attempt': 2}]
    assert marker not in json.dumps(rows)
    assert json.loads((runner.output_dir / 'summary.json').read_text())['status'] == 'failed'
