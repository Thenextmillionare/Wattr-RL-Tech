"""Small actor-critic network for bounded, continuous control."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch
from torch import Tensor, nn
from torch.distributions import Normal
from torch.nn import functional as F


def _layer_init(layer: nn.Linear, std: float = math.sqrt(2.0)) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, 0.0)
    return layer


def _mlp(input_dim: int, hidden_sizes: Sequence[int]) -> nn.Sequential:
    layers: list[nn.Module] = []
    previous = input_dim
    for width in hidden_sizes:
        if width < 1:
            raise ValueError("hidden layer widths must be positive")
        layers.extend((_layer_init(nn.Linear(previous, width)), nn.Tanh()))
        previous = width
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    """Diagonal Gaussian policy transformed into the environment action box.

    Actions are sampled in an unconstrained space, passed through ``tanh``, and
    then affine-scaled to ``[action_low, action_high]``.  Log probabilities
    include both the tanh Jacobian and the affine scale term; simply clipping a
    Gaussian would not produce a valid likelihood for PPO's importance ratio.
    """

    def __init__(
        self,
        observation_dim: int,
        action_low: np.ndarray | Sequence[float],
        action_high: np.ndarray | Sequence[float],
        *,
        hidden_sizes: Sequence[int] = (64, 64),
        initial_log_std: float = -0.5,
    ) -> None:
        super().__init__()
        if observation_dim < 1:
            raise ValueError("observation_dim must be positive")

        low = torch.as_tensor(action_low, dtype=torch.float32).flatten()
        high = torch.as_tensor(action_high, dtype=torch.float32).flatten()
        if low.numel() == 0 or low.shape != high.shape:
            raise ValueError("action bounds must be non-empty and have matching shapes")
        if not torch.all(torch.isfinite(low)) or not torch.all(torch.isfinite(high)):
            raise ValueError("ActorCritic requires finite action bounds")
        if not torch.all(high > low):
            raise ValueError("every action upper bound must exceed its lower bound")

        self.observation_dim = observation_dim
        self.action_dim = int(low.numel())
        self.actor_body = _mlp(observation_dim, hidden_sizes)
        self.critic_body = _mlp(observation_dim, hidden_sizes)
        final_width = hidden_sizes[-1] if hidden_sizes else observation_dim
        self.actor_mean = _layer_init(nn.Linear(final_width, self.action_dim), 0.01)
        self.critic = _layer_init(nn.Linear(final_width, 1), 1.0)
        self.actor_log_std = nn.Parameter(torch.full((self.action_dim,), float(initial_log_std)))

        self.register_buffer("action_low", low)
        self.register_buffer("action_high", high)
        self.register_buffer("action_scale", (high - low) / 2.0)
        self.register_buffer("action_bias", (high + low) / 2.0)

    def _check_observation(self, observation: Tensor) -> Tensor:
        if observation.shape[-1] != self.observation_dim:
            raise ValueError(
                f"expected final observation dimension {self.observation_dim}, "
                f"received {observation.shape[-1]}"
            )
        return observation

    def distribution(self, observation: Tensor) -> Normal:
        observation = self._check_observation(observation)
        features = self.actor_body(observation)
        mean = self.actor_mean(features)
        log_std = self.actor_log_std.clamp(-20.0, 2.0).expand_as(mean)
        return Normal(mean, log_std.exp())

    def _squash(self, pre_tanh: Tensor) -> Tensor:
        return self.action_bias + self.action_scale * torch.tanh(pre_tanh)

    def _log_prob(self, distribution: Normal, pre_tanh: Tensor) -> Tensor:
        base_log_prob = distribution.log_prob(pre_tanh)
        # Stable form of log(1 - tanh(x)^2), used by common tanh transforms.
        tanh_log_abs_det = 2.0 * (math.log(2.0) - pre_tanh - F.softplus(-2.0 * pre_tanh))
        affine_log_abs_det = torch.log(self.action_scale)
        return (base_log_prob - tanh_log_abs_det - affine_log_abs_det).sum(dim=-1)

    def value(self, observation: Tensor) -> Tensor:
        observation = self._check_observation(observation)
        return self.critic(self.critic_body(observation)).squeeze(-1)

    def get_action_and_value(
        self,
        observation: Tensor,
        *,
        deterministic: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return a bounded action, log probability, entropy sample, and value.

        Training retains the pre-tanh latent via
        :meth:`sample_action_and_value`. Reconstructing a large latent from a
        rounded boundary action is numerically lossy and must not be used for
        PPO's importance ratio.
        """

        action, _, log_prob, entropy, value = self.sample_action_and_value(
            observation, deterministic=deterministic
        )
        return action, log_prob, entropy, value

    def sample_action_and_value(
        self,
        observation: Tensor,
        *,
        deterministic: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Sample and return both bounded and pre-tanh actions."""

        distribution = self.distribution(observation)
        pre_tanh = distribution.mean if deterministic else distribution.rsample()
        action = self._squash(pre_tanh)
        log_prob = self._log_prob(distribution, pre_tanh)
        entropy = -log_prob
        return action, pre_tanh, log_prob, entropy, self.value(observation)

    def evaluate_pre_tanh_actions(
        self, observation: Tensor, pre_tanh_action: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Evaluate stored latent actions without a lossy inverse transform."""

        distribution = self.distribution(observation)
        log_prob = self._log_prob(distribution, pre_tanh_action)
        entropy_pre_tanh = distribution.rsample()
        entropy = -self._log_prob(distribution, entropy_pre_tanh)
        return log_prob, entropy, self.value(observation)

    @torch.no_grad()
    def act(self, observation: np.ndarray, *, deterministic: bool = True) -> np.ndarray:
        """NumPy policy interface used by the evaluation utilities."""

        device = self.action_scale.device
        observation_tensor = torch.as_tensor(observation, dtype=torch.float32, device=device)
        was_unbatched = observation_tensor.ndim == 1
        if was_unbatched:
            observation_tensor = observation_tensor.unsqueeze(0)
        action, _, _, _ = self.get_action_and_value(observation_tensor, deterministic=deterministic)
        result = action.cpu().numpy()
        return result[0] if was_unbatched else result
