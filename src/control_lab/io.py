"""Configuration, checkpoint, and run-metadata helpers."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import Any

import gymnasium
import numpy as np
import torch

from .model import ActorCritic
from .ppo import PPOConfig


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a JSON experiment configuration."""

    config_path = Path(path)
    data = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("experiment config must contain a JSON object")
    return data


def write_json(path: str | Path, data: Any) -> None:
    """Write deterministic, human-readable JSON."""

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def config_fingerprint(config: dict[str, Any]) -> str:
    """Hash the semantic JSON configuration with canonical key ordering."""

    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )
    return hashlib.sha256(canonical).hexdigest()


def ppo_config_from_dict(config: dict[str, Any], *, seed: int, device: str = "cpu") -> PPOConfig:
    """Translate the public JSON names into the explicit PPO dataclass."""

    training = config["training"]
    return PPOConfig(
        total_timesteps=int(training["total_steps"]),
        rollout_steps=int(training["rollout_steps"]),
        update_epochs=int(training["update_epochs"]),
        minibatch_size=int(training["minibatch_size"]),
        learning_rate=float(training["learning_rate"]),
        gamma=float(training["gamma"]),
        gae_lambda=float(training["gae_lambda"]),
        clip_coef=float(training["clip_coefficient"]),
        value_clip_coef=float(training.get("value_clip_coefficient", 0.2)),
        entropy_coef=float(training["entropy_coefficient"]),
        value_coef=float(training["value_coefficient"]),
        max_grad_norm=float(training["max_grad_norm"]),
        target_kl=(float(training["target_kl"]) if training.get("target_kl") is not None else None),
        seed=seed,
        device=device,
    )


def runtime_metadata(device: str) -> dict[str, Any]:
    """Return useful compute facts without hostnames, usernames, or identifiers."""

    return {
        "device": device,
        "machine_architecture": platform.machine(),
        "operating_system": platform.system(),
        "python": platform.python_version(),
        "packages": {
            "gymnasium": gymnasium.__version__,
            "numpy": np.__version__,
            "stable_baselines3": version("stable-baselines3"),
            "torch": torch.__version__,
        },
        "python_executable_kind": Path(sys.executable).name,
    }


def save_ppo_checkpoint(
    path: str | Path,
    *,
    model: ActorCritic,
    seed: int,
    config: dict[str, Any],
    trained_env_steps: int,
) -> None:
    """Save only the toy policy and the information needed to reconstruct it."""

    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 1,
        "algorithm": "ppo_from_scratch",
        "config_fingerprint": config_fingerprint(config),
        "experiment_config": config,
        "seed": int(seed),
        "trained_env_steps": int(trained_env_steps),
        "observation_dim": int(model.observation_dim),
        "action_low": model.action_low.detach().cpu(),
        "action_high": model.action_high.detach().cpu(),
        "hidden_sizes": list(config["training"]["hidden_sizes"]),
        "ppo_config": asdict(ppo_config_from_dict(config, seed=seed)),
        "model_state_dict": {
            key: value.detach().cpu() for key, value in model.state_dict().items()
        },
    }
    torch.save(payload, checkpoint_path)


def load_ppo_checkpoint(
    path: str | Path, *, device: str = "cpu"
) -> tuple[ActorCritic, dict[str, Any]]:
    """Load a checkpoint produced by :func:`save_ppo_checkpoint`."""

    payload = torch.load(Path(path), map_location=device, weights_only=True)
    if payload.get("format_version") != 1:
        raise ValueError("unsupported checkpoint format")
    if payload.get("algorithm") != "ppo_from_scratch":
        raise ValueError("checkpoint is not a from-scratch PPO policy")
    model = ActorCritic(
        int(payload["observation_dim"]),
        payload["action_low"].cpu().numpy(),
        payload["action_high"].cpu().numpy(),
        hidden_sizes=tuple(int(width) for width in payload["hidden_sizes"]),
    ).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, payload
