"""Local OpenAI-compatible endpoint backed by the offline backends.

The native memory systems (Mem0, A-Mem, LightMem, StructMem) call an LLM
through their own vendor clients, so they cannot be handed a Python object.
This server exposes ``/v1/chat/completions`` and ``/v1/embeddings`` on
localhost so their unmodified vendor code runs end to end without a provider:

    python -m personsim_eval.offline_server --port 18765

Chat requests are routed to the right script by inspecting the prompt:
PersoSim runtime roles (simulator, tested agent, evaluator) reuse
``OfflineChatClient``; native memory-update calls receive minimal JSON that
satisfies each vendor's documented response schema.  Nothing is forwarded to
the network.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .models import EmbeddingSettings, RoleSettings
from .offline import OFFLINE_EMBEDDING_DIMENSIONS, OfflineChatClient, OfflineEmbeddingClient


def _text(messages: list[dict[str, Any]]) -> str:
    return "\n".join(str(message.get("content") or "") for message in messages)


def _last_user_text(messages: list[dict[str, Any]]) -> str:
    for message in reversed(messages):
        if message.get("role") == "user":
            return str(message.get("content") or "")
    return ""


class OfflineRouter:
    def __init__(self, *, fail_rate: float = 0.25) -> None:
        self.chat = OfflineChatClient(fail_rate=fail_rate)
        self.embedder = OfflineEmbeddingClient()
        self.counts: dict[str, int] = {}
        self._lock = threading.Lock()

    def _count(self, route: str) -> None:
        with self._lock:
            self.counts[route] = self.counts.get(route, 0) + 1

    # -- routing ---------------------------------------------------------
    def classify(self, messages: list[dict[str, Any]]) -> str:
        system = next((str(m.get("content") or "") for m in messages if m.get("role") == "system"), "")
        body = _text(messages)
        if "PersonSim post-hoc evaluator" in system:
            return "evaluator"
        if "PersonSim user simulator" in system:
            return "simulator_operation" if "operation and user_message" in body else "simulator_cue"
        if "current_task_transcript" in body and "personal assistant" in system:
            return "tested_agent"
        # LightMem/StructMem prompts are checked before Mem0's: StructMem's
        # relational prompt also calls itself a "Memory Extractor".
        if '"data"' in system and "source_id" in system:
            return "lightmem_relational" if '"relation"' in system else "lightmem_extract"
        if "conversation summarization assistant" in body or "Output the summary directly" in body:
            return "summary"
        if "Memory Extractor" in system:
            return "mem0_extract"
        if '"should_evolve"' in body or "should_evolve" in body:
            return "a_mem_evolve"
        if '"keywords"' in body and '"tags"' in body:
            return "a_mem_analyze"
        if '"action": "update" | "delete" | "ignore"' in system or "Target memory:" in body:
            return "lightmem_update"
        return "generic_json"

    def complete(self, payload: dict[str, Any]) -> str:
        messages = list(payload.get("messages") or [])
        route = self.classify(messages)
        self._count(route)
        if route in {"evaluator", "simulator_cue", "simulator_operation", "tested_agent"}:
            role = {
                "evaluator": "evaluator",
                "simulator_cue": "user_simulator",
                "simulator_operation": "user_simulator",
                "tested_agent": "tested_agent",
            }[route]
            metadata = {"mode": "operation"} if route == "simulator_operation" else {}
            if route == "simulator_cue":
                metadata["cue_id"] = "cue_01" if '"cue_id": "cue_01"' in _text(messages) else "cue_02"
            settings = RoleSettings(role=role, model=str(payload.get("model") or "offline"))
            return self.chat.complete(role, messages, settings, metadata).content
        user = _last_user_text(messages)
        snippet = " ".join(user.split())[:240] or "an earlier task"
        if route == "mem0_extract":
            return json.dumps({"memory": [{"text": f"User discussed: {snippet}"}]})
        if route == "a_mem_analyze":
            return json.dumps({
                "keywords": ["plan", "budget", "schedule"],
                "context": f"Personal task: {snippet[:120]}",
                "tags": ["personal", "planning", "task"],
            })
        if route == "a_mem_evolve":
            return json.dumps({
                "should_evolve": False,
                "actions": [],
                "suggested_connections": [],
                "new_context_neighborhood": [],
                "tags_to_update": [],
                "new_tags_neighborhood": [],
            })
        if route == "lightmem_update":
            return json.dumps({"action": "ignore"})
        if route == "lightmem_extract":
            return json.dumps({"data": [{"source_id": 0, "fact": f"User stated: {snippet}"}]})
        if route == "lightmem_relational":
            return json.dumps({"data": [{"source_id": 0, "relation": f"User and assistant discussed: {snippet[:160]}"}]})
        if route == "summary":
            return f"Summary of earlier interaction: {snippet}"
        return json.dumps({})

    def embed(self, payload: dict[str, Any]) -> list[list[float]]:
        self._count("embedding")
        raw = payload.get("input")
        texts = [raw] if isinstance(raw, str) else [str(item) for item in raw or []]
        dimensions = int(payload.get("dimensions") or OFFLINE_EMBEDDING_DIMENSIONS)
        client = self.embedder if dimensions == self.embedder.dimensions else OfflineEmbeddingClient(dimensions=dimensions)
        settings = EmbeddingSettings(model=str(payload.get("model") or "offline"), dimensions=dimensions)
        return client.embed(texts, settings).vectors


def make_handler(router: OfflineRouter):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_args: Any) -> None:  # quiet
            return

        def _send(self, status: int, body: dict[str, Any]) -> None:
            data = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802
            if self.path.rstrip("/").endswith("/health"):
                self._send(200, {"status": "ok", "counts": router.counts})
            elif self.path.rstrip("/").endswith("/models"):
                self._send(200, {"object": "list", "data": [{"id": "offline", "object": "model"}]})
            else:
                self._send(404, {"error": {"message": "not found"}})

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(length) or b"{}")
            model = str(payload.get("model") or "offline")
            if self.path.endswith("/chat/completions"):
                content = router.complete(payload)
                prompt_tokens = max(1, len(_text(payload.get("messages") or [])) // 4)
                completion_tokens = max(1, len(content) // 4)
                self._send(200, {
                    "id": "chatcmpl-offline-" + uuid.uuid4().hex[:12],
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens,
                    },
                })
            elif self.path.endswith("/embeddings"):
                vectors = router.embed(payload)
                self._send(200, {
                    "object": "list",
                    "model": model,
                    "data": [
                        {"object": "embedding", "index": index, "embedding": vector}
                        for index, vector in enumerate(vectors)
                    ],
                    "usage": {"prompt_tokens": 1, "total_tokens": 1},
                })
            else:
                self._send(404, {"error": {"message": f"unsupported path {self.path}"}})

    return Handler


def serve(*, host: str = "127.0.0.1", port: int = 18765, fail_rate: float = 0.25) -> ThreadingHTTPServer:
    router = OfflineRouter(fail_rate=fail_rate)
    server = ThreadingHTTPServer((host, port), make_handler(router))
    server.router = router  # type: ignore[attr-defined]
    return server


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18765)
    parser.add_argument("--fail-rate", type=float, default=0.25)
    args = parser.parse_args(argv)
    if args.host not in {"127.0.0.1", "localhost", "::1"}:
        parser.error("the offline server only binds to loopback")
    server = serve(host=args.host, port=args.port, fail_rate=args.fail_rate)
    print(json.dumps({"status": "listening", "base_url": f"http://{args.host}:{server.server_address[1]}/v1"}), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
