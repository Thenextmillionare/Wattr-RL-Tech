"""Auditable reinforcement-learning control experiments."""

import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "control-lab-matplotlib"))

from .baselines import EnergyShapingPD, PDController
from .env import (
    SCENARIOS,
    PerturbationScenario,
    PerturbedPendulum,
    make_env,
    resolve_scenario,
)
from .model import ActorCritic
from .ppo import PPOConfig, PPOTrainer, RolloutBatch, compute_gae, train_ppo

__all__ = [
    "SCENARIOS",
    "ActorCritic",
    "EnergyShapingPD",
    "PDController",
    "PPOConfig",
    "PPOTrainer",
    "PerturbationScenario",
    "PerturbedPendulum",
    "RolloutBatch",
    "compute_gae",
    "make_env",
    "resolve_scenario",
    "train_ppo",
]
