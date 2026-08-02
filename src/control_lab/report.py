"""Generate the competition scorecard and plots from measured artifacts."""

from __future__ import annotations

import argparse
import csv
import json
import os
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "control-lab-matplotlib"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ALGORITHM_LABELS = {
    "ppo_from_scratch": "PPO — this repo",
    "stable_baselines3_ppo_2.7.0": "SB3 PPO 2.7.0",
    "energy_shaping_pd": "Energy-shaping PD",
}
SCENARIO_LABELS = {
    "nominal": "Nominal",
    "actuation_latency": "1-step latency",
    "sensor_dropout": "Sensor dropout",
    "torque_impulse": "Torque impulse",
}
COLORS = {
    "ppo_from_scratch": "#2563EB",
    "stable_baselines3_ppo_2.7.0": "#F59E0B",
    "energy_shaping_pd": "#10B981",
}


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _scorecard(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    episode_groups: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        episode_groups[(row["algorithm"], row["training_seed"], row["scenario"])].append(row)

    seed_means: dict[tuple[str, str], list[dict[str, float | int | str]]] = defaultdict(list)
    for (algorithm, training_seed, scenario), group in episode_groups.items():
        returns = np.asarray([float(row["episode_return"]) for row in group], dtype=np.float64)
        action_rms = np.asarray([float(row["action_rms"]) for row in group], dtype=np.float64)
        saturation = np.asarray(
            [float(row["saturation_fraction"]) for row in group], dtype=np.float64
        )
        seed_means[(algorithm, scenario)].append(
            {
                "training_seed": training_seed,
                "mean_return": float(returns.mean()),
                "std_return": (float(returns.std(ddof=1)) if returns.size > 1 else 0.0),
                "mean_action_rms": float(action_rms.mean()),
                "mean_saturation_fraction": float(saturation.mean()),
                "episodes": int(returns.size),
            }
        )

    scorecard: list[dict[str, Any]] = []
    for (algorithm, scenario), values in sorted(seed_means.items()):
        means = np.asarray([value["mean_return"] for value in values], dtype=np.float64)
        action_means = np.asarray([value["mean_action_rms"] for value in values], dtype=np.float64)
        saturation_means = np.asarray(
            [value["mean_saturation_fraction"] for value in values],
            dtype=np.float64,
        )
        scorecard.append(
            {
                "algorithm": algorithm,
                "scenario": scenario,
                "policy_variants": len(values),
                "training_seeds": 0 if algorithm == "energy_shaping_pd" else len(values),
                "episodes_per_variant": min(int(value["episodes"]) for value in values),
                "mean_of_seed_means": float(means.mean()),
                "between_seed_std": (float(means.std(ddof=1)) if means.size > 1 else 0.0),
                "mean_within_seed_std": float(np.mean([value["std_return"] for value in values])),
                "mean_action_rms": float(action_means.mean()),
                "between_seed_std_action_rms": (
                    float(action_means.std(ddof=1)) if action_means.size > 1 else 0.0
                ),
                "mean_saturation_fraction": float(saturation_means.mean()),
                "between_seed_std_saturation_fraction": (
                    float(saturation_means.std(ddof=1)) if saturation_means.size > 1 else 0.0
                ),
            }
        )
    return scorecard


def _write_dict_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty report table: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _plot_scorecard(scorecard: list[dict[str, Any]], output_dir: Path) -> None:
    algorithms = list(ALGORITHM_LABELS)
    scenarios = list(SCENARIO_LABELS)
    lookup = {(row["algorithm"], row["scenario"]): row for row in scorecard}
    present_algorithms = [
        algorithm
        for algorithm in algorithms
        if any((algorithm, scenario) in lookup for scenario in scenarios)
    ]

    x = np.arange(len(scenarios), dtype=np.float64)
    width = 0.78 / max(1, len(present_algorithms))
    figure, axis = plt.subplots(figsize=(10, 5.5), constrained_layout=True)
    for index, algorithm in enumerate(present_algorithms):
        values = [
            float(lookup[(algorithm, scenario)]["mean_of_seed_means"])
            if (algorithm, scenario) in lookup
            else np.nan
            for scenario in scenarios
        ]
        errors = [
            float(lookup[(algorithm, scenario)]["between_seed_std"])
            if (algorithm, scenario) in lookup
            else 0.0
            for scenario in scenarios
        ]
        offset = (index - (len(present_algorithms) - 1) / 2.0) * width
        axis.bar(
            x + offset,
            values,
            width,
            yerr=errors,
            capsize=3,
            color=COLORS[algorithm],
            label=ALGORITHM_LABELS[algorithm],
        )

    axis.axhline(0.0, color="#64748B", linewidth=0.8)
    axis.set_xticks(x, [SCENARIO_LABELS[name] for name in scenarios])
    axis.set_ylabel("Mean episodic return (higher is better)")
    axis.set_title("Held-out robustness (error bars span learned-policy seeds)")
    axis.grid(axis="y", alpha=0.2)
    axis.legend(frameon=False)
    figure.savefig(output_dir / "robustness_returns.png", dpi=180)
    plt.close(figure)


def _plot_action_effort(scorecard: list[dict[str, Any]], output_dir: Path) -> None:
    algorithms = list(ALGORITHM_LABELS)
    scenarios = list(SCENARIO_LABELS)
    lookup = {(row["algorithm"], row["scenario"]): row for row in scorecard}
    present_algorithms = [
        algorithm
        for algorithm in algorithms
        if any((algorithm, scenario) in lookup for scenario in scenarios)
    ]

    x = np.arange(len(scenarios), dtype=np.float64)
    width = 0.78 / max(1, len(present_algorithms))
    figure, axis = plt.subplots(figsize=(10, 5.5), constrained_layout=True)
    for index, algorithm in enumerate(present_algorithms):
        values = [
            float(lookup[(algorithm, scenario)]["mean_action_rms"])
            if (algorithm, scenario) in lookup
            else np.nan
            for scenario in scenarios
        ]
        errors = [
            float(lookup[(algorithm, scenario)]["between_seed_std_action_rms"])
            if (algorithm, scenario) in lookup
            else 0.0
            for scenario in scenarios
        ]
        offset = (index - (len(present_algorithms) - 1) / 2.0) * width
        axis.bar(
            x + offset,
            values,
            width,
            yerr=errors,
            capsize=3,
            color=COLORS[algorithm],
            label=ALGORITHM_LABELS[algorithm],
        )

    axis.set_xticks(x, [SCENARIO_LABELS[name] for name in scenarios])
    axis.set_ylabel("Action RMS")
    axis.set_title("Control effort (error bars span learned-policy seeds)")
    axis.grid(axis="y", alpha=0.2)
    axis.legend(frameon=False)
    figure.savefig(output_dir / "action_effort.png", dpi=180)
    plt.close(figure)


def _load_training_runs(training_dir: Path) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    for path in sorted(training_dir.glob("*_training.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        data["metadata_file"] = path.name
        runs.append(data)
    return runs


def _plot_training_curves(runs: list[dict[str, Any]], output_dir: Path) -> None:
    by_algorithm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for run in runs:
        by_algorithm[str(run["algorithm"])].append(run)

    figure, axis = plt.subplots(figsize=(9, 5.5), constrained_layout=True)
    for algorithm in ("ppo_from_scratch", "stable_baselines3_ppo_2.7.0"):
        algorithm_runs = by_algorithm.get(algorithm, [])
        if not algorithm_runs:
            continue
        step_sets = [{int(point["env_steps"]) for point in run["curve"]} for run in algorithm_runs]
        common_steps = sorted(set.intersection(*step_sets))
        curves = []
        for run in algorithm_runs:
            lookup = {
                int(point["env_steps"]): float(point["mean_return"]) for point in run["curve"]
            }
            curves.append([lookup[step] for step in common_steps])
        values = np.asarray(curves, dtype=np.float64)
        mean = values.mean(axis=0)
        std = values.std(axis=0, ddof=1) if values.shape[0] > 1 else np.zeros_like(mean)
        color = COLORS[algorithm]
        axis.plot(common_steps, mean, color=color, label=ALGORITHM_LABELS[algorithm])
        axis.fill_between(
            common_steps,
            mean - std,
            mean + std,
            color=color,
            alpha=0.18,
        )

    axis.set_xlabel("Training environment steps")
    axis.set_ylabel("Fixed-seed evaluation return")
    axis.set_title("Training curve: mean ± std across independent seeds")
    axis.grid(alpha=0.2)
    axis.legend(frameon=False)
    figure.savefig(output_dir / "training_curves.png", dpi=180)
    plt.close(figure)


def _compute_rows(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "algorithm": run["algorithm"],
            "seed": run["seed"],
            "trained_env_steps": run["trained_env_steps"],
            "optimizer_wall_clock_seconds": run["optimizer_wall_clock_seconds"],
            "evaluation_env_steps": run["evaluation_env_steps"],
            "evaluation_wall_clock_seconds": run["evaluation_wall_clock_seconds"],
            "run_wall_clock_seconds": run["run_wall_clock_seconds"],
            "device": run["runtime"]["device"],
            "machine_architecture": run["runtime"]["machine_architecture"],
        }
        for run in runs
    ]


def _write_results_markdown(
    path: Path, scorecard: list[dict[str, Any]], compute_rows: list[dict[str, Any]]
) -> None:
    nominal = [row for row in scorecard if row["scenario"] == "nominal"]
    lines = [
        "# Measured results",
        "",
        "> All values below come from the committed synthetic Pendulum benchmark.",
        "> They are not production or customer claims.",
        "",
        "## Nominal evaluation",
        "",
        "| Algorithm | Variants | Episodes/variant | Mean return | Between-seed std "
        "| Action RMS | Saturation |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in nominal:
        lines.append(
            f"| {ALGORITHM_LABELS.get(row['algorithm'], row['algorithm'])} "
            f"| {row['policy_variants']} | {row['episodes_per_variant']} "
            f"| {row['mean_of_seed_means']:.2f} | {row['between_seed_std']:.2f} "
            f"| {row['mean_action_rms']:.3f} "
            f"| {100.0 * row['mean_saturation_fraction']:.1f}% |"
        )
    lines.extend(
        [
            "",
            "## Compute disclosure",
            "",
            "| Algorithm | Seed | Training steps | Optimizer seconds | Run seconds |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in compute_rows:
        lines.append(
            f"| {ALGORITHM_LABELS.get(row['algorithm'], row['algorithm'])} "
            f"| {row['seed']} | {row['trained_env_steps']} "
            f"| {float(row['optimizer_wall_clock_seconds']):.2f} "
            f"| {float(row['run_wall_clock_seconds']):.2f} |"
        )
    lines.extend(
        [
            "",
            "For learned methods, robustness error bars are standard deviations across "
            "independently trained seeds; the deterministic PD reference has no training-seed "
            "error bar. Pendulum-v1 has no official binary success threshold, so the "
            "report does not invent a success-rate metric.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def generate_report(results_path: Path, training_dir: Path, output_dir: Path) -> Path:
    rows = _read_csv(results_path)
    protocol_path = results_path.with_name(f"{results_path.stem}_protocol.json")
    if not protocol_path.exists():
        raise FileNotFoundError(f"missing evaluation protocol: {protocol_path}")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if len(rows) != int(protocol["episode_rows"]):
        raise ValueError("episode CSV row count does not match its evaluation protocol")

    runs = _load_training_runs(training_dir)
    if protocol.get("complete_grid_certified"):
        expected_runs = {
            (algorithm, int(seed))
            for algorithm in (
                "ppo_from_scratch",
                "stable_baselines3_ppo_2.7.0",
            )
            for seed in protocol["training_seeds"]
        }
        actual_runs = {(str(run["algorithm"]), int(run["seed"])) for run in runs}
        if actual_runs != expected_runs:
            raise ValueError(
                f"training metadata grid mismatch: expected={expected_runs}, actual={actual_runs}"
            )
        if any(run.get("config_fingerprint") != protocol["config_fingerprint"] for run in runs):
            raise ValueError("training metadata and evaluation config fingerprints differ")

    output_dir.mkdir(parents=True, exist_ok=True)
    scorecard = _scorecard(rows)
    _write_dict_csv(output_dir / "scorecard.csv", scorecard)
    _plot_scorecard(scorecard, output_dir)
    _plot_action_effort(scorecard, output_dir)

    if runs:
        _plot_training_curves(runs, output_dir)
        compute_rows = _compute_rows(runs)
        _write_dict_csv(output_dir / "compute.csv", compute_rows)
    else:
        compute_rows = []
    _write_results_markdown(output_dir / "RESULTS.md", scorecard, compute_rows)
    return output_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--training-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    output = generate_report(args.results, args.training_dir, args.output)
    print(f"Saved report to {output}")


if __name__ == "__main__":
    main()
