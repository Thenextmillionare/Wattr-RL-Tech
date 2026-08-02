from __future__ import annotations

import numpy as np
import pytest
import torch

from control_lab.env import PerturbedPendulum
from control_lab.model import ActorCritic
from control_lab.ppo import PPOConfig, PPOTrainer, compute_gae


def test_squashed_policy_stays_bounded_and_has_consistent_log_prob() -> None:
    torch.manual_seed(4)
    model = ActorCritic(3, np.array([-2.0]), np.array([2.0]))
    observations = torch.randn(128, 3)

    with torch.no_grad():
        actions, pre_tanh, sampled_log_prob, entropy, values = model.sample_action_and_value(
            observations
        )
        evaluated_log_prob, evaluated_entropy, evaluated_values = model.evaluate_pre_tanh_actions(
            observations, pre_tanh
        )

    assert torch.all(actions >= -2.0)
    assert torch.all(actions <= 2.0)
    assert torch.isfinite(sampled_log_prob).all()
    assert torch.isfinite(entropy).all()
    assert torch.isfinite(evaluated_entropy).all()
    torch.testing.assert_close(sampled_log_prob, evaluated_log_prob, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(values, evaluated_values)


def test_pre_tanh_likelihood_stays_consistent_at_numeric_action_boundary() -> None:
    model = ActorCritic(3, np.array([-2.0]), np.array([2.0]))
    with torch.no_grad():
        model.actor_mean.bias.fill_(20.0)
        observations = torch.zeros(4, 3)
        actions, pre_tanh, old_log_prob, _, _ = model.sample_action_and_value(
            observations, deterministic=True
        )
        new_log_prob, _, _ = model.evaluate_pre_tanh_actions(observations, pre_tanh)

    assert torch.equal(actions, torch.full_like(actions, 2.0))
    torch.testing.assert_close(old_log_prob, new_log_prob, rtol=0.0, atol=0.0)
    torch.testing.assert_close((new_log_prob - old_log_prob).exp(), torch.ones_like(old_log_prob))


def test_gae_bootstraps_boundary_but_does_not_cross_it() -> None:
    rewards = torch.tensor([1.0, 1.0, 1.0])
    values = torch.tensor([0.5, 0.5, 0.5])
    # The second transition represents a time-limit truncation and therefore
    # has a non-zero terminal-observation bootstrap value.
    bootstrap_values = torch.tensor([0.5, 4.0, 0.0])
    episode_boundaries = torch.tensor([0.0, 1.0, 1.0])

    advantages, returns = compute_gae(
        rewards,
        values,
        bootstrap_values,
        episode_boundaries,
        gamma=1.0,
        gae_lambda=1.0,
    )

    torch.testing.assert_close(advantages, torch.tensor([5.5, 4.5, 0.5]))
    torch.testing.assert_close(returns, torch.tensor([6.0, 5.0, 1.0]))


def _collect_seeded_rollout(seed: int) -> tuple[torch.Tensor, ...]:
    env = PerturbedPendulum("sensor_dropout")
    config = PPOConfig(
        total_timesteps=12,
        rollout_steps=12,
        update_epochs=1,
        minibatch_size=6,
        seed=seed,
    )
    try:
        trainer = PPOTrainer(env, config)
        batch, _, _ = trainer.collect_rollout()
        return (
            batch.observations.cpu(),
            batch.actions.cpu(),
            batch.pre_tanh_actions.cpu(),
            batch.rewards.cpu(),
            batch.old_log_probs.cpu(),
        )
    finally:
        env.close()


def test_seed_reproduces_model_initialization_and_rollout() -> None:
    first = _collect_seeded_rollout(17)
    second = _collect_seeded_rollout(17)
    for first_tensor, second_tensor in zip(first, second, strict=True):
        torch.testing.assert_close(first_tensor, second_tensor, rtol=0.0, atol=0.0)


def test_tiny_ppo_update_changes_parameters_and_reports_losses() -> None:
    env = PerturbedPendulum("nominal")
    config = PPOConfig(
        total_timesteps=32,
        rollout_steps=32,
        update_epochs=2,
        minibatch_size=16,
        seed=23,
    )
    try:
        trainer = PPOTrainer(env, config)
        before = [parameter.detach().clone() for parameter in trainer.model.parameters()]
        history = trainer.train()
        after = list(trainer.model.parameters())

        assert trainer.timesteps == 32
        assert len(history) == 1
        assert any(
            not torch.equal(old, new.detach()) for old, new in zip(before, after, strict=True)
        )
        for metric in (
            "loss",
            "policy_loss",
            "value_loss",
            "entropy",
            "approx_kl",
            "clip_fraction",
        ):
            assert np.isfinite(history[0][metric])
        assert history[0]["epochs"] in (1, 2)
    finally:
        env.close()


@pytest.mark.parametrize("invalid_steps", [0, -1])
def test_collect_rollout_rejects_invalid_length(invalid_steps: int) -> None:
    env = PerturbedPendulum()
    try:
        trainer = PPOTrainer(
            env,
            PPOConfig(total_timesteps=1, rollout_steps=1, minibatch_size=1),
        )
        with pytest.raises(ValueError, match="num_steps"):
            trainer.collect_rollout(invalid_steps)
    finally:
        env.close()
