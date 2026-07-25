from __future__ import annotations

import argparse
from pathlib import Path

from src.scaling import build_evaluator_pass_experience_pool


parser = argparse.ArgumentParser(description="Freeze an Evaluator-pass-only Scaling experience pool from Lifelong outputs.")
parser.add_argument("--lifelong-root", required=True, type=Path, help="e.g. outputs/structmem/lifelong-run")
parser.add_argument("--output", required=True, type=Path)
args = parser.parse_args()
print(build_evaluator_pass_experience_pool(lifelong_root=args.lifelong_root, output_path=args.output))
