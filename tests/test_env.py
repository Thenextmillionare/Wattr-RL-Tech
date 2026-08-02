from __future__ import annotations

import numpy as np
import pytest

from control_lab.baselines import EnergyShapingPD
from control_lab.env import (
    SCENARIOS,
    PerturbationScenario,
    PerturbedPendulum,
)
from control_lab.evaluate import evaluate_policy


@pytest.mark.parametrize("scenario_name", SCENARIOS)
def test_scenarios_preserve_spaces(scenario_name: str) -> None:
    nominal = PerturbedPendulum("nominal")
    candidate = PerturbedPendulum(scenario_name)
    try:
        assert candidate.observation_space == nominal.observation_space
        assert candidate.action_space == nominal.action_space
        observation, info = candidate.reset(seed=11)
        assert candidate.observation_space.contains(observation)
        assert info["scenario"] == scenario_name
        assert info["perturbation"]["name"] == scenario_name
    finally:
        nominal.close()
        candidate.close()


@pytest.mark.parametrize("scenario_name", SCENARIOS)
def test_seed_reproduces_trajectory(scenario_name: str) -> None:
    first = PerturbedPendulum(scenario_name)
    second = PerturbedPendulum(scenario_name)
    actions = [np.array([np.sin(index) * 1.7], dtype=np.float32) for index in range(120)]
    try:
        first_observation, _ = first.reset(seed=37)
        second_observation, _ = second.reset(seed=37)
        np.testing.assert_array_equal(first_observation, second_observation)

        for action in actions:
            first_step = first.step(action)
            second_step = second.step(action)
            np.testing.assert_array_equal(first_step[0], second_step[0])
            assert first_step[1:4] == second_step[1:4]
            np.testing.assert_array_equal(
                first_step[4]["applied_action"],
                second_step[4]["applied_action"],
            )
    finally:
        first.close()
        second.close()


def test_one_step_latency_delays_requested_action() -> None:
    env = PerturbedPendulum("actuation_latency")
    try:
        env.reset(seed=5)
        _, _, _, _, first_info = env.step(np.array([1.25], dtype=np.float32))
        np.testing.assert_array_equal(
            first_info["applied_action"], np.array([0.0], dtype=np.float32)
        )

        _, _, _, _, second_info = env.step(np.array([-0.5], dtype=np.float32))
        np.testing.assert_allclose(
            second_info["applied_action"], np.array([1.25], dtype=np.float32)
        )
        np.testing.assert_allclose(
            second_info["requested_action"], np.array([-0.5], dtype=np.float32)
        )
    finally:
        env.close()


def test_sensor_dropout_holds_last_delivered_observation() -> None:
    scenario = PerturbationScenario(
        name="test_dropout",
        description="Drop the first post-reset sensor sample.",
        sensor_dropout_steps=(1,),
    )
    env = PerturbedPendulum(scenario)
    try:
        reset_observation, _ = env.reset(seed=9)
        delivered, _, _, _, info = env.step(np.array([0.5], dtype=np.float32))
        np.testing.assert_array_equal(delivered, reset_observation)
        assert info["sensor_dropout"] is True
        assert info["transition_index"] == 1
    finally:
        env.close()


def test_torque_impulse_is_declared_clipped_and_reported() -> None:
    scenario = PerturbationScenario(
        name="test_impulse",
        description="Known impulse for a focused test.",
        impulse_step=1,
        impulse_torque=0.75,
    )
    env = PerturbedPendulum(scenario)
    try:
        env.reset(seed=3)
        _, _, _, _, info = env.step(np.array([0.0], dtype=np.float32))
        np.testing.assert_allclose(info["applied_action"], np.array([0.75], dtype=np.float32))
        assert info["impulse_torque"] == pytest.approx(0.75)
    finally:
        env.close()


def test_classical_baseline_evaluation_reports_reproducible_aggregates() -> None:
    policy = EnergyShapingPD()
    first_env = PerturbedPendulum("nominal")
    second_env = PerturbedPendulum("nominal")
    try:
        first = evaluate_policy(first_env, policy, episodes=2, seed=101)
        second = evaluate_policy(second_env, policy, episodes=2, seed=101)
    finally:
        first_env.close()
        second_env.close()

    assert first == second
    assert first.episode_count == 2
    assert first.mean_return == pytest.approx(
        np.mean([episode.episode_return for episode in first.episodes])
    )
    assert first.std_return >= 0.0
    assert first.std_action_rms >= 0.0
    assert first.success_rate is None
