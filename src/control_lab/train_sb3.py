"""Train Stable-Baselines3 PPO as the published-library baseline."""

from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path
from typing import Any

import torch
from stable_baselines3 import PPO

from .env import make_env
from .evaluate import evaluate_policy
from .io import config_fingerprint, load_config, runtime_metadata, write_json


def _curve_point(model: PPO, config: dict[str, Any], *, env_steps: int) -> dict[str, float | int]:
    env = make_env(
        "nominal",
        perturbations=config["perturbations"],
        max_episode_steps=int(config["environment"]["max_episode_steps"]),
    )
    try:
        result = evaluate_policy(
            env,
            model,
            episodes=int(config["training"]["curve_evaluation_episodes"]),
            seed=int(config["evaluation"]["curve_eval_seed_start"]),
            max_steps=int(config["environment"]["max_episode_steps"]),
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
    config = load_config(config_path)
    training = config["training"]
    if config["environment"]["id"] != "Pendulum-v1":
        raise ValueError("this benchmark intentionally supports only Pendulum-v1")

    env = make_env(
        "nominal",
        seed=seed,
        perturbations=config["perturbations"],
        max_episode_steps=int(config["environment"]["max_episode_steps"]),
    )
    hidden_sizes = [int(width) for width in training["hidden_sizes"]]
    baseline_rollout_steps = int(training.get("baseline_rollout_steps", training["rollout_steps"]))
    interval = int(training["evaluation_interval_steps"])
    if interval % baseline_rollout_steps != 0:
        raise ValueError("evaluation_interval_steps must be divisible by baseline_rollout_steps")

    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=float(training["learning_rate"]),
        n_steps=baseline_rollout_steps,
        batch_size=int(training["minibatch_size"]),
        n_epochs=int(training["update_epochs"]),
        gamma=float(training["gamma"]),
        gae_lambda=float(training["gae_lambda"]),
        clip_range=float(training["clip_coefficient"]),
        clip_range_vf=float(training["value_clip_coefficient"]),
        ent_coef=float(training["entropy_coefficient"]),
        vf_coef=float(training["value_coefficient"]),
        max_grad_norm=float(training["max_grad_norm"]),
        policy_kwargs={
            "activation_fn": torch.nn.Tanh,
            "log_std_init": float(training["initial_log_std"]),
            "net_arch": {"pi": hidden_sizes, "vf": hidden_sizes},
            "ortho_init": True,
        },
        seed=seed,
        device=device,
        verbose=0,
    )

    total_steps = int(training["total_steps"])
    optimizer_wall_clock = 0.0
    run_start = time.perf_counter()
    evaluation_start = time.perf_counter()
    curve = [_curve_point(model, config, env_steps=0)]
    evaluation_wall_clock = time.perf_counter() - evaluation_start

    try:
        while model.num_timesteps < total_steps:
            steps = min(interval, total_steps - model.num_timesteps)
            if steps % baseline_rollout_steps != 0:
                raise ValueError("remaining baseline step budget must fill complete rollouts")
            train_start = time.perf_counter()
            model.learn(
                total_timesteps=steps,
                reset_num_timesteps=False,
                progress_bar=False,
            )
            optimizer_wall_clock += time.perf_counter() - train_start

            evaluation_start = time.perf_counter()
            curve.append(_curve_point(model, config, env_steps=model.num_timesteps))
            evaluation_wall_clock += time.perf_counter() - evaluation_start
    finally:
        env.close()

    run_wall_clock = time.perf_counter() - run_start
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_stem = output_dir / f"sb3_seed{seed}"
    model.save(checkpoint_stem)
    checkpoint_path = checkpoint_stem.with_suffix(".zip")
    checkpoint_sha256 = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    write_json(
        output_dir / f"sb3_seed{seed}_training.json",
        {
            "algorithm": "stable_baselines3_ppo_2.7.0",
            "checkpoint": checkpoint_path.name,
            "checkpoint_sha256": checkpoint_sha256,
            "config_file": str(config_path),
            "config_fingerprint": config_fingerprint(config),
            "curve": curve,
            "environment": config["environment"],
            "evaluation_env_steps": sum(
                int(point["eval_episodes"]) * int(config["environment"]["max_episode_steps"])
                for point in curve
            ),
            "evaluation_wall_clock_seconds": evaluation_wall_clock,
            "implementation": "stable_baselines3.PPO",
            "optimizer_wall_clock_seconds": optimizer_wall_clock,
            "perturbations": config["perturbations"],
            "run_wall_clock_seconds": run_wall_clock,
            "runtime": runtime_metadata(device),
            "seed": seed,
            "trained_env_steps": int(model.num_timesteps),
            "training_config": {
                **training,
                "baseline_rollout_steps": baseline_rollout_steps,
            },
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


if __name__ == "__main__":
    main()
