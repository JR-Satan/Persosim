from __future__ import annotations

import argparse
from pathlib import Path

from src.dataset import load_dataset
from src.memory import MEMORY_SYSTEMS
from src.scaling import ScalingRunConfig, run_scaling


parser = argparse.ArgumentParser(description="Run fresh-self-memory Scaling with a frozen Evaluator-pass peer pool.")
parser.add_argument("--data", type=Path, default=Path("data/20user_lifeline.json"))
parser.add_argument("--output-root", type=Path, default=Path("outputs"))
parser.add_argument("--run-id", required=True)
parser.add_argument("--peer-pool", type=Path, required=True)
parser.add_argument("--persona-id", action="append", help="Repeat for a subset; omit to run all personas sequentially.")
parser.add_argument("--memory-system", choices=MEMORY_SYSTEMS, default="naive_rag")
parser.add_argument("--peer-k", type=int, default=2)
parser.add_argument("--task-limit", type=int)
parser.add_argument("--config", type=Path, default=Path("configs/api.md"))
parser.add_argument("--tested-agent-model")
parser.add_argument("--user-simulator-model")
parser.add_argument("--evaluator-model")
parser.add_argument("--embedding-model")
parser.add_argument("--memory-model")
args = parser.parse_args()
available = {persona.persona_id for persona in load_dataset(args.data)}
personas = args.persona_id or sorted(available)
if unknown := set(personas) - available:
    raise SystemExit("unknown personas: " + ", ".join(sorted(unknown)))
for persona_id in personas:
    print(run_scaling(ScalingRunConfig(
        data_path=args.data, output_root=args.output_root, run_id=args.run_id, persona_id=persona_id,
        peer_pool_path=args.peer_pool, memory_system=args.memory_system, peer_k=args.peer_k,
        task_limit=args.task_limit, config_path=args.config, tested_agent_model=args.tested_agent_model,
        user_simulator_model=args.user_simulator_model, evaluator_model=args.evaluator_model,
        embedding_model=args.embedding_model, memory_model=args.memory_model,
    )))
