from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from personsim_eval import offline_server
from integration.scripts import run_native_offline_chain as chain


class FakeServer:
    server_address = ("127.0.0.1", 23456)

    def __init__(self) -> None:
        self.router = SimpleNamespace(counts={"synthetic_route": 1})
        self.closed = 0
        self.shutdowns = 0
        self.served = 0

    def serve_forever(self):
        self.served += 1
        raise KeyboardInterrupt

    def shutdown(self):
        self.shutdowns += 1

    def server_close(self):
        self.closed += 1


@pytest.mark.parametrize("requested_port", [0, 18765])
def test_standalone_server_announces_assigned_port_without_opening_sockets(
    monkeypatch, capsys, requested_port
) -> None:
    server = FakeServer()
    calls = []

    def serve(**kwargs):
        calls.append(kwargs)
        return server

    monkeypatch.setattr(offline_server, "serve", serve)
    assert offline_server.main(["--port", str(requested_port)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report == {"status": "listening", "base_url": "http://127.0.0.1:23456/v1"}
    assert calls[0]["port"] == requested_port
    assert server.served == server.closed == 1


def test_native_offline_chain_routes_every_stage_to_assigned_port_without_backends(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    server = FakeServer()
    server_calls = []
    user_calls = []
    threads = []

    class FakeThread:
        def __init__(self, *, target, daemon):
            assert target == server.serve_forever
            assert daemon is True
            self.started = False
            threads.append(self)

        def start(self):
            self.started = True

    def serve(**kwargs):
        server_calls.append(kwargs)
        return server

    def run_user(**kwargs):
        user_calls.append(kwargs)
        return {"persona_id": kwargs["persona_id"], "status": "complete"}

    monkeypatch.setattr(chain, "serve", serve)
    monkeypatch.setattr(chain.threading, "Thread", FakeThread)
    monkeypatch.setattr(chain.repo_paths, "DATA_DIR", tmp_path / "synthetic_data")
    monkeypatch.setattr(chain, "load_aggregate_runtime", lambda *_: SimpleNamespace(
        persona_ids=("synthetic_a", "synthetic_b")
    ))
    monkeypatch.setattr(chain, "build_task_metadata", lambda *_: {
        "synthetic_task": {"task_index": 1, "period_id": "synthetic_period", "period_end": True}
    })
    monkeypatch.setattr(chain, "_run_user", run_user)
    monkeypatch.setattr(chain, "freeze_population", lambda **_: None)
    monkeypatch.setattr(chain, "build_qualified_population_manifest", lambda **_: {
        "user_count": 2, "source_task_count": 2, "eligible_task_count": 2,
        "eligibility_filter": {"id": "synthetic_filter"},
    })

    assert chain.main([
        "--system", "lightmem", "--users", "2", "--tasks", "1", "--port", "0",
        "--output-root", str(tmp_path / "synthetic_output"),
    ]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["base_url"] == "http://127.0.0.1:23456/v1"
    assert server_calls == [{"port": 0}]
    assert len(user_calls) == 4
    assert {call["setting"] for call in user_calls} == {"lifelong", "scaling"}
    assert all(call["base_url"] == report["base_url"] for call in user_calls)
    assert len(threads) == 1 and threads[0].started
    assert server.served == 0
    assert server.shutdowns == server.closed == 1
