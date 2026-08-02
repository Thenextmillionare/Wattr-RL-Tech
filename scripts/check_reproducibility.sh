#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_dir"

python_bin="${PYTHON_BIN:-.venv/bin/python}"

"$python_bin" -m pytest
"$python_bin" -m control_lab.train \
  --config configs/smoke.json \
  --seed 7 \
  --output-dir artifacts/tmp/repro-a
"$python_bin" -m control_lab.train \
  --config configs/smoke.json \
  --seed 7 \
  --output-dir artifacts/tmp/repro-b

"$python_bin" - <<'PY'
from pathlib import Path
import json

a = json.loads(Path("artifacts/tmp/repro-a/ppo_seed7_training.json").read_text())
b = json.loads(Path("artifacts/tmp/repro-b/ppo_seed7_training.json").read_text())

for run in (a, b):
    run.pop("optimizer_wall_clock_seconds", None)
    run.pop("evaluation_wall_clock_seconds", None)
    run.pop("run_wall_clock_seconds", None)

if a != b:
    raise SystemExit("Seeded smoke runs differ")

print("Seeded smoke metrics match exactly.")
PY
