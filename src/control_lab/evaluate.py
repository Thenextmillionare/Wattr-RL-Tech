"""Policy evaluation with reproducible episode seeds and control metrics."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium.spaces import Box
from stable_baselines3 import PPO

from .baselines import EnergyShapingPD
from .env import make_env, scenario_from_parameters
from .io import config_fingerprint, load_config, load_ppo_checkpoint, write_json


@dataclass(frozen=True, slots=True)
class EpisodeMetrics:
    episode_return: float
    length: int
    action_rms: float
    mean_absolute_action: float
    saturation_fraction: float


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    scenario: str
    seed: int
    episode_count: int
    mean_return: float
    std_return: float
    mean_length: float
    std_length: float
    mean_action_rms: float
    std_action_rms: float
    mean_saturation_fraction: float
    success_rate: float | None
    episodes: tuple[EpisodeMetrics, ...]

    def as_dict(self, *, include_episodes: bool = True) -> dict[str, Any]:
        """Return JSON-friendly aggregate metrics and optional episode rows."""

        result = asdict(self)
        if not include_episodes:
            result.pop("episodes")
        return result


def _policy_action(policy: object, observation: np.ndarray, deterministic: bool) -> np.ndarray:
    if hasattr(policy, "act"):
        action = policy.act(observation, deterministic=deterministic)  # type: ignore[attr-defined]
    elif hasattr(policy, "predict"):
        action = policy.predict(  # type: ignore[attr-defined]
            observation, deterministic=deterministic
        )
    elif callable(policy):
        action = policy(observation)
    else:
        raise TypeError("policy must be callable or provide act/predict")
    if isinstance(action, tuple):
        action = action[0]
    return np.asarray(action, dtype=np.float32)


def evaluate_policy(
    env: gym.Env,
    policy: object,
    *,
    episodes: int = 10,
    seed: int = 10_000,
    deterministic: bool = True,
    max_steps: int | None = None,
    success_threshold: float | None = None,
) -> EvaluationResult:
    """Evaluate a policy using consecutive, reported episode seeds.

    ``success_rate`` is only computed when the caller supplies a return
    threshold.  Pendulum-v1 has no official binary success definition, so this
    function does not silently invent one.
    """

    if episodes < 1:
        raise ValueError("episodes must be positive")
    if max_steps is not None and max_steps < 1:
        raise ValueError("max_steps must be positive when provided")
    if not isinstance(env.action_space, Box):
        raise TypeError("continuous-control evaluation requires a Box action space")

    episode_rows: list[EpisodeMetrics] = []
    successes: list[bool] = []

    for episode_index in range(episodes):
        observation, _ = env.reset(seed=seed + episode_index)
        if hasattr(policy, "reset"):
            policy.reset()  # type: ignore[attr-defined]

        episode_return = 0.0
        length = 0
        squared_actions: list[float] = []
        absolute_actions: list[float] = []
        saturated_elements = 0
        action_elements = 0

        while True:
            action = _policy_action(policy, np.asarray(observation), deterministic)
            if action.shape != env.action_space.shape:
                raise ValueError(
                    f"policy returned shape {action.shape}; expected {env.action_space.shape}"
                )
            action = np.clip(action, env.action_space.low, env.action_space.high)
            observation, reward, terminated, truncated, _ = env.step(action)
            episode_return += float(reward)
            length += 1

            squared_actions.extend(np.square(action, dtype=np.float64).flat)
            absolute_actions.extend(np.abs(action, dtype=np.float64).flat)
            tolerance = 1e-6 * np.maximum(1.0, np.abs(env.action_space.high))
            at_lower = np.isclose(action, env.action_space.low, rtol=0.0, atol=tolerance)
            at_upper = np.isclose(action, env.action_space.high, rtol=0.0, atol=tolerance)
            saturated_elements += int(np.count_nonzero(at_lower | at_upper))
            action_elements += int(action.size)

            manually_stopped = max_steps is not None and length >= max_steps
            if terminated or truncated or manually_stopped:
                break

        row = EpisodeMetrics(
            episode_return=episode_return,
            length=length,
            action_rms=float(np.sqrt(np.mean(squared_actions))),
            mean_absolute_action=float(np.mean(absolute_actions)),
            saturation_fraction=saturated_elements / action_elements,
        )
        episode_rows.append(row)
        if success_threshold is not None:
            successes.append(episode_return >= success_threshold)

    returns = np.asarray([row.episode_return for row in episode_rows], dtype=np.float64)
    lengths = np.asarray([row.length for row in episode_rows], dtype=np.float64)
    action_rms = np.asarray([row.action_rms for row in episode_rows], dtype=np.float64)
    saturation = np.asarray([row.saturation_fraction for row in episode_rows], dtype=np.float64)
    scenario = getattr(getattr(env, "scenario", None), "name", "unspecified")

    return EvaluationResult(
        scenario=str(scenario),
        seed=seed,
        episode_count=episodes,
        mean_return=float(returns.mean()),
        std_return=float(returns.std(ddof=0)),
        mean_length=float(lengths.mean()),
        std_length=float(lengths.std(ddof=0)),
        mean_action_rms=float(action_rms.mean()),
        std_action_rms=float(action_rms.std(ddof=0)),
        mean_saturation_fraction=float(saturation.mean()),
        success_rate=float(np.mean(successes)) if successes else None,
        episodes=tuple(episode_rows),
    )


def _read_training_metadata(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _episode_rows(
    *,
    algorithm: str,
    training_seed: str,
    checkpoint: str,
    result: EvaluationResult,
    metadata: dict[str, Any],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for episode_index, episode in enumerate(result.episodes):
        rows.append(
            {
                "algorithm": algorithm,
                "training_seed": training_seed,
                "scenario": result.scenario,
                "eval_seed": result.seed + episode_index,
                "episode_index": episode_index,
                "episode_return": episode.episode_return,
                "episode_length": episode.length,
                "action_rms": episode.action_rms,
                "mean_absolute_action": episode.mean_absolute_action,
                "saturation_fraction": episode.saturation_fraction,
                "trained_env_steps": metadata.get("trained_env_steps", 0),
                "optimizer_wall_clock_seconds": metadata.get("optimizer_wall_clock_seconds", 0.0),
                "run_wall_clock_seconds": metadata.get("run_wall_clock_seconds", 0.0),
                "checkpoint": checkpoint,
            }
        )
    return rows


def _write_episode_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("evaluation produced no episode rows")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _write_summary_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        key = (row["algorithm"], row["training_seed"], row["scenario"])
        groups.setdefault(key, []).append(row)

    summary: list[dict[str, Any]] = []
    for (algorithm, training_seed, scenario), group in sorted(groups.items()):
        returns = np.asarray([float(row["episode_return"]) for row in group], dtype=np.float64)
        action_rms = np.asarray([float(row["action_rms"]) for row in group], dtype=np.float64)
        return_std = float(returns.std(ddof=1)) if returns.size > 1 else 0.0
        standard_error = return_std / float(np.sqrt(returns.size))
        summary.append(
            {
                "algorithm": algorithm,
                "training_seed": training_seed,
                "scenario": scenario,
                "episodes": int(returns.size),
                "mean_return": float(returns.mean()),
                "sample_std_return": return_std,
                "standard_error_return": standard_error,
                "ci95_low_return": float(returns.mean() - 1.96 * standard_error),
                "ci95_high_return": float(returns.mean() + 1.96 * standard_error),
                "mean_action_rms": float(action_rms.mean()),
                "sample_std_action_rms": (
                    float(action_rms.std(ddof=1)) if action_rms.size > 1 else 0.0
                ),
                "trained_env_steps": group[0]["trained_env_steps"],
                "optimizer_wall_clock_seconds": group[0]["optimizer_wall_clock_seconds"],
                "run_wall_clock_seconds": group[0]["run_wall_clock_seconds"],
            }
        )

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)


def _configured_env(config: dict[str, Any], scenario: str) -> gym.Env:
    return make_env(
        scenario,
        perturbations=config["perturbations"],
        max_episode_steps=int(config["environment"]["max_episode_steps"]),
    )


def _checkpoint_seed(path: Path, prefix: str) -> int:
    seed_text = path.stem.removeprefix(prefix)
    if not seed_text.isdigit():
        raise ValueError(f"unexpected checkpoint filename: {path.name}")
    return int(seed_text)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_checkpoint_identity(metadata: dict[str, Any], checkpoint: Path) -> None:
    expected = {
        "checkpoint": checkpoint.name,
        "checkpoint_sha256": _sha256_file(checkpoint),
    }
    mismatches = {
        key: (metadata.get(key), value)
        for key, value in expected.items()
        if metadata.get(key) != value
    }
    if mismatches:
        raise ValueError(f"checkpoint identity mismatch for {checkpoint.name}: {mismatches}")


def _validate_seed_partitions(
    *,
    training_seeds: list[int],
    curve_seed: int,
    curve_episodes: int,
    eval_seed: int,
    episodes: int,
) -> None:
    partitions = {
        "training": set(training_seeds),
        "curve_evaluation": set(range(curve_seed, curve_seed + curve_episodes)),
        "final_evaluation": set(range(eval_seed, eval_seed + episodes)),
    }
    names = list(partitions)
    overlaps = {
        f"{left}/{right}": sorted(partitions[left] & partitions[right])
        for index, left in enumerate(names)
        for right in names[index + 1 :]
        if partitions[left] & partitions[right]
    }
    if overlaps:
        raise ValueError(
            f"training, curve-evaluation, and final-evaluation seeds overlap: {overlaps}"
        )


def _validate_metadata(
    metadata: dict[str, Any],
    *,
    algorithm: str,
    seed: int,
    fingerprint: str,
    expected_steps: int,
) -> None:
    if not metadata:
        raise ValueError(f"missing training metadata for {algorithm} seed {seed}")
    expected = {
        "algorithm": algorithm,
        "seed": seed,
        "config_fingerprint": fingerprint,
        "trained_env_steps": expected_steps,
    }
    mismatches = {
        key: (metadata.get(key), value)
        for key, value in expected.items()
        if metadata.get(key) != value
    }
    if mismatches:
        raise ValueError(f"stale or mismatched metadata for {algorithm} seed {seed}: {mismatches}")


def _validate_complete_grid(
    rows: list[dict[str, Any]],
    *,
    training_seeds: list[int],
    scenarios: list[str],
    episodes: int,
) -> None:
    expected: Counter[tuple[str, str, str]] = Counter()
    for algorithm in ("ppo_from_scratch", "stable_baselines3_ppo_2.7.0"):
        for seed in training_seeds:
            for scenario in scenarios:
                expected[(algorithm, str(seed), scenario)] = episodes
    for scenario in scenarios:
        expected[("energy_shaping_pd", "not_applicable", scenario)] = episodes

    actual = Counter(
        (str(row["algorithm"]), str(row["training_seed"]), str(row["scenario"])) for row in rows
    )
    if actual != expected:
        missing = expected - actual
        unexpected = actual - expected
        raise ValueError(
            "evaluation grid is incomplete or contains stale rows; "
            f"missing={dict(missing)}, unexpected={dict(unexpected)}"
        )


def run_evaluation(
    config_path: Path,
    checkpoint_dir: Path,
    output_path: Path,
    *,
    episodes_override: int | None = None,
) -> Path:
    """Evaluate every available learned seed and the classical baseline."""

    config = load_config(config_path)
    evaluation = config["evaluation"]
    configured_episodes = int(evaluation["episodes"])
    require_complete_grid = bool(evaluation.get("require_complete_grid", False))
    if (
        require_complete_grid
        and episodes_override is not None
        and episodes_override != configured_episodes
    ):
        raise ValueError("a certified evaluation cannot override the configured episode count")
    episodes = int(episodes_override if episodes_override is not None else configured_episodes)
    eval_seed = int(evaluation["eval_seed_start"])
    max_steps = int(config["environment"]["max_episode_steps"])
    scenarios = [
        scenario_from_parameters(str(name), config["perturbations"]).name
        for name in evaluation["scenarios"]
    ]
    if len(scenarios) != len(set(scenarios)):
        raise ValueError("evaluation scenarios must resolve to unique canonical names")
    expected_seeds = [int(seed) for seed in evaluation["training_seeds"]]
    curve_seed = int(evaluation["curve_eval_seed_start"])
    curve_episodes = int(config["training"]["curve_evaluation_episodes"])
    _validate_seed_partitions(
        training_seeds=expected_seeds,
        curve_seed=curve_seed,
        curve_episodes=curve_episodes,
        eval_seed=eval_seed,
        episodes=episodes,
    )
    fingerprint = config_fingerprint(config)
    expected_steps = int(config["training"]["total_steps"])
    rows: list[dict[str, Any]] = []

    ppo_checkpoints = sorted(checkpoint_dir.glob("ppo_seed*.pt"))
    sb3_checkpoints = sorted(checkpoint_dir.glob("sb3_seed*.zip"))
    if not ppo_checkpoints and not sb3_checkpoints:
        raise FileNotFoundError(f"no learned checkpoints found in {checkpoint_dir}")

    ppo_seeds = [_checkpoint_seed(path, "ppo_seed") for path in ppo_checkpoints]
    sb3_seeds = [_checkpoint_seed(path, "sb3_seed") for path in sb3_checkpoints]
    if len(ppo_seeds) != len(set(ppo_seeds)) or len(sb3_seeds) != len(set(sb3_seeds)):
        raise ValueError("duplicate learned-policy seeds found")
    if require_complete_grid:
        if episodes < 50 or len(expected_seeds) < 3:
            raise ValueError("certified Griffin evaluation requires 50 episodes and 3 seeds")
        if sorted(ppo_seeds) != sorted(expected_seeds):
            raise ValueError(
                f"from-scratch checkpoint seeds {ppo_seeds} do not match {expected_seeds}"
            )
        if sorted(sb3_seeds) != sorted(expected_seeds):
            raise ValueError(f"SB3 checkpoint seeds {sb3_seeds} do not match {expected_seeds}")

    for checkpoint in ppo_checkpoints:
        model, payload = load_ppo_checkpoint(checkpoint)
        seed = int(payload["seed"])
        filename_seed = _checkpoint_seed(checkpoint, "ppo_seed")
        if seed != filename_seed or payload.get("config_fingerprint") != fingerprint:
            raise ValueError(f"stale or mislabeled checkpoint: {checkpoint.name}")
        metadata = _read_training_metadata(checkpoint_dir / f"ppo_seed{seed}_training.json")
        _validate_metadata(
            metadata,
            algorithm="ppo_from_scratch",
            seed=seed,
            fingerprint=fingerprint,
            expected_steps=expected_steps,
        )
        for scenario in scenarios:
            env = _configured_env(config, scenario)
            try:
                result = evaluate_policy(
                    env,
                    model,
                    episodes=episodes,
                    seed=eval_seed,
                    max_steps=max_steps,
                )
            finally:
                env.close()
            rows.extend(
                _episode_rows(
                    algorithm="ppo_from_scratch",
                    training_seed=str(seed),
                    checkpoint=checkpoint.name,
                    result=result,
                    metadata=metadata,
                )
            )

    for checkpoint in sb3_checkpoints:
        seed = _checkpoint_seed(checkpoint, "sb3_seed")
        metadata = _read_training_metadata(checkpoint_dir / f"sb3_seed{seed}_training.json")
        _validate_metadata(
            metadata,
            algorithm="stable_baselines3_ppo_2.7.0",
            seed=seed,
            fingerprint=fingerprint,
            expected_steps=expected_steps,
        )
        _validate_checkpoint_identity(metadata, checkpoint)
        model = PPO.load(checkpoint, device="cpu")
        for scenario in scenarios:
            env = _configured_env(config, scenario)
            try:
                result = evaluate_policy(
                    env,
                    model,
                    episodes=episodes,
                    seed=eval_seed,
                    max_steps=max_steps,
                )
            finally:
                env.close()
            rows.extend(
                _episode_rows(
                    algorithm="stable_baselines3_ppo_2.7.0",
                    training_seed=str(seed),
                    checkpoint=checkpoint.name,
                    result=result,
                    metadata=metadata,
                )
            )

    classical_policy = EnergyShapingPD()
    for scenario in scenarios:
        env = _configured_env(config, scenario)
        try:
            result = evaluate_policy(
                env,
                classical_policy,
                episodes=episodes,
                seed=eval_seed,
                max_steps=max_steps,
            )
        finally:
            env.close()
        rows.extend(
            _episode_rows(
                algorithm="energy_shaping_pd",
                training_seed="not_applicable",
                checkpoint="none",
                result=result,
                metadata={},
            )
        )

    if require_complete_grid:
        _validate_complete_grid(
            rows,
            training_seeds=expected_seeds,
            scenarios=scenarios,
            episodes=episodes,
        )
    _write_episode_csv(output_path, rows)
    summary_path = output_path.with_name(f"{output_path.stem}_summary.csv")
    _write_summary_csv(summary_path, rows)
    config_bytes = config_path.read_bytes()
    write_json(
        output_path.with_name(f"{output_path.stem}_protocol.json"),
        {
            "config": str(config_path),
            "config_fingerprint": fingerprint,
            "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
            "complete_grid_certified": require_complete_grid,
            "episode_rows": len(rows),
            "episodes_per_policy_seed_per_scenario": episodes,
            "curve_eval_seed_first": curve_seed,
            "curve_eval_seed_last": curve_seed + curve_episodes - 1,
            "eval_seed_first": eval_seed,
            "eval_seed_last": eval_seed + episodes - 1,
            "scenarios": scenarios,
            "training_seeds": expected_seeds,
            "all_seed_partitions_are_disjoint": True,
        },
    )
    return output_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    output = run_evaluation(
        args.config,
        args.checkpoint_dir,
        args.output,
        episodes_override=args.episodes,
    )
    print(f"Saved episode-level evaluation to {output}")
    print(f"Saved aggregate evaluation to {output.with_name(f'{output.stem}_summary.csv')}")


if __name__ == "__main__":
    main()
