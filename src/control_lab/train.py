"""Train the repository's from-scratch PPO policy."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np

from .env import SCENARIOS, make_env
from .evaluate import evaluate_policy
from .io import (
    config_fingerprint,
    load_config,
    ppo_config_from_dict,
    runtime_metadata,
    save_ppo_checkpoint,
    write_json,
)
from .model import ActorCritic
from .ppo import PPOTrainer, seed_everything


def _curve_point(
    model: ActorCritic, config: dict[str, Any], *, env_steps: int
) -> dict[str, float | int]:
    evaluation = config["evaluation"]
    environment = config["environment"]
    env = make_env(
        "nominal",
        perturbations=config["perturbations"],
        max_episode_steps=int(environment["max_episode_steps"]),
    )
    try:
        result = evaluate_policy(
            env,
            model,
            episodes=int(config["training"]["curve_evaluation_episodes"]),
            seed=int(evaluation["curve_eval_seed_start"]),
            max_steps=int(environment["max_episode_steps"]),
        )
    finally:
        env.close()
    return {
        "env_steps": int(env_steps),
        "eval_episodes": int(result.episode_count),
        "mean_return": float(result.mean_return),
        "std_return": float(result.std_return),
    }


def train(config_path: Path, seed: int, output_dir: Path, device: str) -> Path:
    """Run one seeded training job and return its checkpoint path."""

    config = load_config(config_path)
    if config["environment"]["id"] != "Pendulum-v1":
        raise ValueError("this benchmark intentionally supports only Pendulum-v1")

    seed_everything(seed)
    env = make_env(
        "nominal",
        seed=seed,
        perturbations=config["perturbations"],
        max_episode_steps=int(config["environment"]["max_episode_steps"]),
    )
    hidden_sizes = tuple(int(width) for width in config["training"]["hidden_sizes"])
    model = ActorCritic(
        int(np.prod(env.observation_space.shape)),
        env.action_space.low.flatten(),
        env.action_space.high.flatten(),
        hidden_sizes=hidden_sizes,
        initial_log_std=float(config["training"]["initial_log_std"]),
    )
    trainer = PPOTrainer(
        env,
        ppo_config_from_dict(config, seed=seed, device=device),
        model=model,
    )

    total_steps = int(config["training"]["total_steps"])
    interval = int(config["training"]["evaluation_interval_steps"])
    if interval < 1:
        raise ValueError("evaluation_interval_steps must be positive")

    update_history: list[dict[str, float | int | None]] = []
    optimizer_wall_clock = 0.0
    run_start = time.perf_counter()
    evaluation_start = time.perf_counter()
    curve = [_curve_point(trainer.model, config, env_steps=0)]
    evaluation_wall_clock = time.perf_counter() - evaluation_start

    try:
        while trainer.timesteps < total_steps:
            steps = min(interval, total_steps - trainer.timesteps)
            train_start = time.perf_counter()
            update_history.extend(trainer.train(steps))
            optimizer_wall_clock += time.perf_counter() - train_start

            evaluation_start = time.perf_counter()
            curve.append(_curve_point(trainer.model, config, env_steps=trainer.timesteps))
            evaluation_wall_clock += time.perf_counter() - evaluation_start
    finally:
        env.close()

    run_wall_clock = time.perf_counter() - run_start
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / f"ppo_seed{seed}.pt"
    metadata_path = output_dir / f"ppo_seed{seed}_training.json"
    save_ppo_checkpoint(
        checkpoint_path,
        model=trainer.model,
        seed=seed,
        config=config,
        trained_env_steps=trainer.timesteps,
    )
    write_json(
        metadata_path,
        {
            "algorithm": "ppo_from_scratch",
            "checkpoint": checkpoint_path.name,
            "config_file": str(config_path),
            "config_fingerprint": config_fingerprint(config),
            "curve": curve,
            "environment": config["environment"],
            "evaluation_env_steps": sum(
                int(point["eval_episodes"]) * int(config["environment"]["max_episode_steps"])
                for point in curve
            ),
            "evaluation_wall_clock_seconds": evaluation_wall_clock,
            "implementation": "src/control_lab/ppo.py",
            "optimizer_wall_clock_seconds": optimizer_wall_clock,
            "perturbations": config["perturbations"],
            "run_wall_clock_seconds": run_wall_clock,
            "runtime": runtime_metadata(device),
            "seed": seed,
            "trained_env_steps": trainer.timesteps,
            "training_config": config["training"],
            "update_history": update_history,
        },
    )
    return checkpoint_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    checkpoint = train(args.config, args.seed, args.output_dir, args.device)
    print(f"Saved {checkpoint}")
    print(f"Declared scenarios: {', '.join(SCENARIOS)}")


if __name__ == "__main__":
    main()
