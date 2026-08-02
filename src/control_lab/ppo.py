"""A compact, from-scratch PPO implementation for continuous control.

The implementation is intentionally single-environment and explicit: rollout
collection, time-limit bootstrapping, GAE, minibatch sampling, and every loss
term are visible here rather than delegated to an RL framework.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
from gymnasium.spaces import Box
from torch import Tensor
from torch.nn import functional as F

from .model import ActorCritic


def seed_everything(seed: int, *, deterministic_torch: bool = True) -> None:
    """Seed Python, NumPy, and PyTorch from one experiment seed."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic_torch:
        torch.use_deterministic_algorithms(True, warn_only=True)


@dataclass(frozen=True, slots=True)
class PPOConfig:
    """Hyperparameters needed to reproduce a training run."""

    total_timesteps: int = 20_000
    rollout_steps: int = 1_024
    update_epochs: int = 10
    minibatch_size: int = 64
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    value_clip_coef: float = 0.2
    entropy_coef: float = 1e-3
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float | None = 0.03
    normalize_advantage: bool = True
    seed: int = 0
    device: str = "cpu"

    def __post_init__(self) -> None:
        positive_ints = {
            "total_timesteps": self.total_timesteps,
            "rollout_steps": self.rollout_steps,
            "update_epochs": self.update_epochs,
            "minibatch_size": self.minibatch_size,
        }
        for name, value in positive_ints.items():
            if value < 1:
                raise ValueError(f"{name} must be positive")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        if not 0.0 <= self.gamma <= 1.0:
            raise ValueError("gamma must be in [0, 1]")
        if not 0.0 <= self.gae_lambda <= 1.0:
            raise ValueError("gae_lambda must be in [0, 1]")
        if self.clip_coef <= 0.0 or self.value_clip_coef <= 0.0:
            raise ValueError("clip coefficients must be positive")
        if self.entropy_coef < 0.0 or self.value_coef < 0.0:
            raise ValueError("loss coefficients must be non-negative")
        if self.max_grad_norm <= 0.0:
            raise ValueError("max_grad_norm must be positive")
        if self.target_kl is not None and self.target_kl <= 0.0:
            raise ValueError("target_kl must be positive when provided")


@dataclass(slots=True)
class RolloutBatch:
    observations: Tensor
    actions: Tensor
    pre_tanh_actions: Tensor
    old_log_probs: Tensor
    rewards: Tensor
    dones: Tensor
    old_values: Tensor
    advantages: Tensor
    returns: Tensor

    @property
    def size(self) -> int:
        return int(self.observations.shape[0])


def compute_gae(
    rewards: Tensor,
    values: Tensor,
    bootstrap_values: Tensor,
    episode_boundaries: Tensor,
    *,
    gamma: float,
    gae_lambda: float,
) -> tuple[Tensor, Tensor]:
    """Compute GAE with explicit per-transition bootstrap values.

    ``bootstrap_values[t]`` is zero for a true terminal transition, the value
    of the final observation for a time-limit truncation, and the ordinary next
    observation value otherwise.  ``episode_boundaries`` stops the recursive
    trace for both termination and truncation so it never crosses a reset.
    """

    tensors = (rewards, values, bootstrap_values, episode_boundaries)
    if any(tensor.ndim != 1 for tensor in tensors):
        raise ValueError("GAE inputs must be one-dimensional")
    if len({tensor.shape for tensor in tensors}) != 1:
        raise ValueError("GAE inputs must have identical shapes")

    advantages = torch.zeros_like(rewards)
    next_advantage = torch.zeros((), dtype=rewards.dtype, device=rewards.device)
    for index in range(rewards.shape[0] - 1, -1, -1):
        delta = rewards[index] + gamma * bootstrap_values[index] - values[index]
        continue_trace = 1.0 - episode_boundaries[index]
        next_advantage = delta + gamma * gae_lambda * continue_trace * next_advantage
        advantages[index] = next_advantage
    return advantages, advantages + values


class PPOTrainer:
    """Single-environment continuous-action PPO trainer."""

    def __init__(
        self,
        env: gym.Env,
        config: PPOConfig | None = None,
        *,
        model: ActorCritic | None = None,
    ) -> None:
        self.env = env
        self.config = config or PPOConfig()
        seed_everything(self.config.seed)

        if not isinstance(env.observation_space, Box) or not isinstance(env.action_space, Box):
            raise TypeError("PPOTrainer requires Box observation and action spaces")
        if not np.all(np.isfinite(env.action_space.low)) or not np.all(
            np.isfinite(env.action_space.high)
        ):
            raise ValueError("PPOTrainer requires finite action bounds")

        self.device = torch.device(self.config.device)
        observation_dim = int(np.prod(env.observation_space.shape))
        self.action_shape = env.action_space.shape
        if model is None:
            model = ActorCritic(
                observation_dim,
                env.action_space.low.flatten(),
                env.action_space.high.flatten(),
            )
        self.model = model.to(self.device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.config.learning_rate, eps=1e-5
        )
        self._shuffle_generator = torch.Generator(device="cpu")
        self._shuffle_generator.manual_seed(self.config.seed)

        self.timesteps = 0
        self.episodes = 0
        self._observation: np.ndarray | None = None
        self._episode_return = 0.0
        self._episode_length = 0

    def _reset(self) -> None:
        observation, _ = self.env.reset(seed=self.config.seed + self.episodes)
        self._observation = np.asarray(observation, dtype=np.float32).reshape(-1)

    def collect_rollout(
        self, num_steps: int | None = None
    ) -> tuple[RolloutBatch, list[float], list[int]]:
        """Collect a rollout and return completed episode statistics."""

        steps = self.config.rollout_steps if num_steps is None else num_steps
        if steps < 1:
            raise ValueError("num_steps must be positive")
        if self._observation is None:
            self._reset()

        observations: list[Tensor] = []
        actions: list[Tensor] = []
        pre_tanh_actions: list[Tensor] = []
        log_probs: list[Tensor] = []
        rewards: list[float] = []
        boundaries: list[float] = []
        values: list[Tensor] = []
        bootstrap_values: list[Tensor] = []
        completed_returns: list[float] = []
        completed_lengths: list[int] = []

        for _ in range(steps):
            assert self._observation is not None
            observation = torch.as_tensor(
                self._observation, dtype=torch.float32, device=self.device
            )
            with torch.no_grad():
                action, pre_tanh_action, log_prob, _, value = self.model.sample_action_and_value(
                    observation.unsqueeze(0)
                )
            action = action.squeeze(0)
            pre_tanh_action = pre_tanh_action.squeeze(0)
            log_prob = log_prob.squeeze(0)
            value = value.squeeze(0)

            next_observation, reward, terminated, truncated, _ = self.env.step(
                action.cpu().numpy().reshape(self.action_shape)
            )
            next_observation_flat = np.asarray(next_observation, dtype=np.float32).reshape(-1)
            done = bool(terminated or truncated)

            with torch.no_grad():
                if terminated:
                    next_value = torch.zeros((), device=self.device)
                else:
                    next_tensor = torch.as_tensor(
                        next_observation_flat,
                        dtype=torch.float32,
                        device=self.device,
                    )
                    next_value = self.model.value(next_tensor.unsqueeze(0)).squeeze(0)

            observations.append(observation)
            actions.append(action)
            pre_tanh_actions.append(pre_tanh_action)
            log_probs.append(log_prob)
            rewards.append(float(reward))
            boundaries.append(float(done))
            values.append(value)
            bootstrap_values.append(next_value)

            self.timesteps += 1
            self._episode_return += float(reward)
            self._episode_length += 1

            if done:
                completed_returns.append(self._episode_return)
                completed_lengths.append(self._episode_length)
                self.episodes += 1
                self._episode_return = 0.0
                self._episode_length = 0
                self._reset()
            else:
                self._observation = next_observation_flat

        reward_tensor = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        boundary_tensor = torch.tensor(boundaries, dtype=torch.float32, device=self.device)
        value_tensor = torch.stack(values)
        bootstrap_tensor = torch.stack(bootstrap_values)
        advantages, returns = compute_gae(
            reward_tensor,
            value_tensor,
            bootstrap_tensor,
            boundary_tensor,
            gamma=self.config.gamma,
            gae_lambda=self.config.gae_lambda,
        )

        batch = RolloutBatch(
            observations=torch.stack(observations),
            actions=torch.stack(actions),
            pre_tanh_actions=torch.stack(pre_tanh_actions),
            old_log_probs=torch.stack(log_probs),
            rewards=reward_tensor,
            dones=boundary_tensor,
            old_values=value_tensor,
            advantages=advantages,
            returns=returns,
        )
        return batch, completed_returns, completed_lengths

    def update(self, batch: RolloutBatch) -> dict[str, float | int]:
        """Perform PPO minibatch updates and return aggregate diagnostics."""

        advantages = batch.advantages
        if self.config.normalize_advantage and batch.size > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)

        metrics: dict[str, list[float]] = {
            "loss": [],
            "policy_loss": [],
            "value_loss": [],
            "entropy": [],
            "approx_kl": [],
            "clip_fraction": [],
        }
        epochs_completed = 0
        stop_for_kl = False

        for _ in range(self.config.update_epochs):
            permutation = torch.randperm(batch.size, generator=self._shuffle_generator)
            for start in range(0, batch.size, self.config.minibatch_size):
                indices = permutation[start : start + self.config.minibatch_size].to(self.device)
                new_log_prob, entropy, new_value = self.model.evaluate_pre_tanh_actions(
                    batch.observations[indices],
                    batch.pre_tanh_actions[indices],
                )
                log_ratio = new_log_prob - batch.old_log_probs[indices]
                ratio = log_ratio.exp()

                minibatch_advantages = advantages[indices]
                unclipped_policy_loss = -minibatch_advantages * ratio
                clipped_policy_loss = -minibatch_advantages * ratio.clamp(
                    1.0 - self.config.clip_coef, 1.0 + self.config.clip_coef
                )
                policy_loss = torch.maximum(unclipped_policy_loss, clipped_policy_loss).mean()

                value_delta = new_value - batch.old_values[indices]
                clipped_value = batch.old_values[indices] + value_delta.clamp(
                    -self.config.value_clip_coef, self.config.value_clip_coef
                )
                value_loss_unclipped = F.mse_loss(
                    new_value, batch.returns[indices], reduction="none"
                )
                value_loss_clipped = F.mse_loss(
                    clipped_value, batch.returns[indices], reduction="none"
                )
                value_loss = 0.5 * torch.maximum(value_loss_unclipped, value_loss_clipped).mean()
                entropy_mean = entropy.mean()
                loss = (
                    policy_loss
                    + self.config.value_coef * value_loss
                    - self.config.entropy_coef * entropy_mean
                )

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean()
                    clip_fraction = ((ratio - 1.0).abs() > self.config.clip_coef).float().mean()
                values_to_record = {
                    "loss": loss,
                    "policy_loss": policy_loss,
                    "value_loss": value_loss,
                    "entropy": entropy_mean,
                    "approx_kl": approx_kl,
                    "clip_fraction": clip_fraction,
                }
                for name, tensor in values_to_record.items():
                    metrics[name].append(float(tensor.detach().cpu()))

            epochs_completed += 1
            if self.config.target_kl is not None:
                epoch_kl = float(
                    np.mean(
                        metrics["approx_kl"][-max(1, batch.size // self.config.minibatch_size) :]
                    )
                )
                if epoch_kl > self.config.target_kl:
                    stop_for_kl = True
            if stop_for_kl:
                break

        with torch.no_grad():
            return_variance = batch.returns.var(unbiased=False)
            if float(return_variance) > 1e-12:
                explained_variance = (
                    1.0 - (batch.returns - batch.old_values).var(unbiased=False) / return_variance
                )
                explained_variance_value = float(explained_variance.cpu())
            else:
                explained_variance_value = 0.0

        result: dict[str, float | int] = {
            name: float(np.mean(values)) for name, values in metrics.items()
        }
        result["explained_variance"] = explained_variance_value
        result["epochs"] = epochs_completed
        return result

    def train(self, total_timesteps: int | None = None) -> list[dict[str, float | int | None]]:
        """Train for an exact number of environment transitions."""

        target_steps = self.config.total_timesteps if total_timesteps is None else total_timesteps
        if target_steps < 1:
            raise ValueError("total_timesteps must be positive")
        final_timestep = self.timesteps + target_steps
        history: list[dict[str, float | int | None]] = []

        while self.timesteps < final_timestep:
            rollout_size = min(self.config.rollout_steps, final_timestep - self.timesteps)
            batch, episode_returns, episode_lengths = self.collect_rollout(rollout_size)
            update_metrics = self.update(batch)
            record: dict[str, float | int | None] = {
                "timesteps": self.timesteps,
                "episodes": self.episodes,
                "completed_episodes": len(episode_returns),
                "episode_return_mean": (
                    float(np.mean(episode_returns)) if episode_returns else None
                ),
                "episode_length_mean": (
                    float(np.mean(episode_lengths)) if episode_lengths else None
                ),
            }
            record.update(update_metrics)
            history.append(record)
        return history


def train_ppo(
    env: gym.Env, config: PPOConfig | None = None
) -> tuple[ActorCritic, list[dict[str, float | int | None]]]:
    """Convenience function returning the trained model and update history."""

    trainer = PPOTrainer(env, config)
    history = trainer.train()
    return trainer.model, history
