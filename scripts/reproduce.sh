#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_dir"

python_bin="${PYTHON_BIN:-.venv/bin/python}"
config="${CONFIG:-configs/competition.json}"
final_checkpoint_dir="${CHECKPOINT_DIR:-artifacts/checkpoints}"
mkdir -p "$repo_dir/artifacts/tmp"
staging_root="$(mktemp -d "$repo_dir/artifacts/tmp/reproduce.XXXXXX")"
checkpoint_dir="$staging_root/checkpoints"
result_dir="$staging_root/results"
report_dir="$staging_root/report"

mkdir -p "$checkpoint_dir" "$result_dir" "$report_dir"

report_failure() {
  status=$?
  if [[ $status -ne 0 ]]; then
    echo "Reproduction failed; partial artifacts remain isolated at $staging_root" >&2
  fi
}
trap report_failure EXIT

training_seeds="$($python_bin -c 'import json, sys; print(" ".join(map(str, json.load(open(sys.argv[1]))["evaluation"]["training_seeds"])))' "$config")"

for seed in $training_seeds; do
  "$python_bin" -m control_lab.train \
    --config "$config" \
    --seed "$seed" \
    --output-dir "$checkpoint_dir"

  "$python_bin" -m control_lab.train_sb3 \
    --config "$config" \
    --seed "$seed" \
    --output-dir "$checkpoint_dir"
done

"$python_bin" -m control_lab.evaluate \
  --config "$config" \
  --checkpoint-dir "$checkpoint_dir" \
  --output "$result_dir/evaluation.csv"

"$python_bin" -m control_lab.report \
  --results "$result_dir/evaluation.csv" \
  --training-dir "$checkpoint_dir" \
  --output "$report_dir"

"$python_bin" -m control_lab.demo \
  --checkpoint "$checkpoint_dir/ppo_seed7.pt" \
  --scenario latency \
  --output "$staging_root/demo.gif"

previous_dir="$staging_root/previous-release"
mkdir -p "$previous_dir"

promote_path() {
  source_path="$1"
  target_path="$2"
  target_parent="$(dirname "$target_path")"
  target_name="$(basename "$target_path")"
  mkdir -p "$target_parent"
  if [[ -e "$target_path" ]]; then
    mv "$target_path" "$previous_dir/$target_name"
  fi
  if ! mv "$source_path" "$target_path"; then
    if [[ -e "$previous_dir/$target_name" ]]; then
      mv "$previous_dir/$target_name" "$target_path"
    fi
    return 1
  fi
}

# No final checkpoint is touched until all six training runs, the certified
# evaluation, report generation, and demo generation have succeeded in staging.
promote_path "$checkpoint_dir" "$final_checkpoint_dir"
promote_path "$result_dir" artifacts/results
promote_path "$report_dir" artifacts/report
promote_path "$staging_root/demo.gif" artifacts/demo.gif
promote_path "$staging_root/demo.json" artifacts/demo.json

trap - EXIT
echo "Reproduction complete. See artifacts/report and artifacts/results."
echo "The previous release, if any, is retained under $previous_dir."
