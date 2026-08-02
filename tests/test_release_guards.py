from __future__ import annotations

import numpy as np
import pytest

from control_lab.env import make_env, scenario_from_parameters
from control_lab.evaluate import _validate_complete_grid, _validate_seed_partitions
from control_lab.io import config_fingerprint


def test_configured_perturbations_drive_environment_and_horizon() -> None:
    perturbations = {
        "actuation_latency_steps": 2,
        "sensor_dropout_steps": [1, 3],
        "impulse_step": 2,
        "impulse_torque": -0.75,
    }
    scenario = scenario_from_parameters("impulse", perturbations)
    assert scenario.impulse_step == 2
    assert scenario.impulse_torque == -0.75

    env = make_env(
        "sensor_dropout",
        perturbations=perturbations,
        max_episode_steps=3,
    )
    try:
        reset_observation, info = env.reset(seed=9)
        first_observation, _, _, first_truncated, first_info = env.step(
            np.array([0.0], dtype=np.float32)
        )
        np.testing.assert_array_equal(first_observation, reset_observation)
        assert first_info["sensor_dropout"] is True
        assert first_truncated is False

        env.step(np.array([0.0], dtype=np.float32))
        _, _, _, third_truncated, _ = env.step(np.array([0.0], dtype=np.float32))
        assert third_truncated is True
        assert info["perturbation"]["sensor_dropout_steps"] == [1, 3]
    finally:
        env.close()


def test_config_fingerprint_ignores_object_key_order() -> None:
    assert config_fingerprint({"a": 1, "b": {"c": 2}}) == config_fingerprint(
        {"b": {"c": 2}, "a": 1}
    )


def test_complete_grid_guard_rejects_one_missing_episode() -> None:
    rows = []
    seeds = [7, 42, 2026]
    scenarios = ["nominal"]
    for algorithm in ("ppo_from_scratch", "stable_baselines3_ppo_2.7.0"):
        for seed in seeds:
            rows.extend(
                {
                    "algorithm": algorithm,
                    "training_seed": str(seed),
                    "scenario": "nominal",
                }
                for _ in range(2)
            )
    rows.extend(
        {
            "algorithm": "energy_shaping_pd",
            "training_seed": "not_applicable",
            "scenario": "nominal",
        }
        for _ in range(2)
    )

    _validate_complete_grid(
        rows,
        training_seeds=seeds,
        scenarios=scenarios,
        episodes=2,
    )
    with pytest.raises(ValueError, match="incomplete"):
        _validate_complete_grid(
            rows[:-1],
            training_seeds=seeds,
            scenarios=scenarios,
            episodes=2,
        )


def test_seed_partition_guard_rejects_overlap_before_evaluation() -> None:
    _validate_seed_partitions(
        training_seeds=[7, 42, 2026],
        curve_seed=5000,
        curve_episodes=10,
        eval_seed=20000,
        episodes=50,
    )
    with pytest.raises(ValueError, match="overlap"):
        _validate_seed_partitions(
            training_seeds=[7, 42, 2026],
            curve_seed=7,
            curve_episodes=10,
            eval_seed=20000,
            episodes=50,
        )
