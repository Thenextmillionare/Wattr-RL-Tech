"""Reproducible, declared perturbations for Gymnasium's Pendulum task.

The wrapper deliberately changes neither the observation space nor the action
space.  Every perturbation is represented by a frozen configuration object so
an evaluation can report exactly what was applied.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Final

import gymnasium as gym
import numpy as np
from gymnasium.spaces import Box


@dataclass(frozen=True, slots=True)
class PerturbationScenario:
    """A fully specified perturbation schedule.

    Step numbers are one-based: ``impulse_step=100`` affects the hundredth
    transition after ``reset``.  Sensor dropout steps return the most recent
    observation delivered to the policy (hold-last-value), while the simulator
    itself continues normally.
    """

    name: str
    description: str
    actuation_latency_steps: int = 0
    sensor_dropout_steps: tuple[int, ...] = ()
    impulse_step: int | None = None
    impulse_torque: float = 0.0

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("scenario name must not be empty")
        if self.actuation_latency_steps < 0:
            raise ValueError("actuation_latency_steps must be non-negative")
        if any(step < 1 for step in self.sensor_dropout_steps):
            raise ValueError("sensor dropout steps must be positive")
        if len(set(self.sensor_dropout_steps)) != len(self.sensor_dropout_steps):
            raise ValueError("sensor dropout steps must be unique")
        if self.impulse_step is not None and self.impulse_step < 1:
            raise ValueError("impulse_step must be positive")

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable description of the scenario."""

        data = asdict(self)
        data["sensor_dropout_steps"] = list(self.sensor_dropout_steps)
        return data


SCENARIOS: Final[Mapping[str, PerturbationScenario]] = {
    "nominal": PerturbationScenario(
        name="nominal",
        description="Unmodified Pendulum-v1 dynamics and observations.",
    ),
    "actuation_latency": PerturbationScenario(
        name="actuation_latency",
        description="One-transition actuator delay; reset fills the delay with zero torque.",
        actuation_latency_steps=1,
    ),
    "sensor_dropout": PerturbationScenario(
        name="sensor_dropout",
        description="Hold the last delivered observation at four declared transitions.",
        sensor_dropout_steps=(25, 75, 125, 175),
    ),
    "torque_impulse": PerturbationScenario(
        name="torque_impulse",
        description="Add a +1.0 torque command at transition 100, then enforce action limits.",
        impulse_step=100,
        impulse_torque=1.0,
    ),
}

_SCENARIO_ALIASES: Final[Mapping[str, str]] = {
    "latency": "actuation_latency",
    "dropout": "sensor_dropout",
    "impulse": "torque_impulse",
}


def resolve_scenario(
    scenario: str | PerturbationScenario,
) -> PerturbationScenario:
    """Resolve a scenario name (or return an explicit scenario unchanged)."""

    if isinstance(scenario, PerturbationScenario):
        return scenario
    canonical_name = _SCENARIO_ALIASES.get(scenario, scenario)
    try:
        return SCENARIOS[canonical_name]
    except KeyError as exc:
        choices = ", ".join(sorted(SCENARIOS))
        raise ValueError(f"unknown scenario {scenario!r}; choose one of: {choices}") from exc


def scenario_from_parameters(
    scenario: str,
    perturbations: Mapping[str, object],
) -> PerturbationScenario:
    """Build a declared scenario from a public experiment configuration."""

    canonical_name = _SCENARIO_ALIASES.get(scenario, scenario)
    if canonical_name == "nominal":
        return SCENARIOS["nominal"]
    if canonical_name == "actuation_latency":
        return PerturbationScenario(
            name=canonical_name,
            description="Configured actuator delay; reset fills the delay with zero torque.",
            actuation_latency_steps=int(perturbations["actuation_latency_steps"]),
        )
    if canonical_name == "sensor_dropout":
        steps = tuple(int(step) for step in perturbations["sensor_dropout_steps"])
        return PerturbationScenario(
            name=canonical_name,
            description="Hold the last delivered observation at configured transitions.",
            sensor_dropout_steps=steps,
        )
    if canonical_name == "torque_impulse":
        return PerturbationScenario(
            name=canonical_name,
            description="Add the configured torque command at one declared transition.",
            impulse_step=int(perturbations["impulse_step"]),
            impulse_torque=float(perturbations["impulse_torque"]),
        )
    choices = ", ".join(sorted(SCENARIOS))
    raise ValueError(f"unknown scenario {scenario!r}; choose one of: {choices}")


class PerturbedPendulum(gym.Wrapper[np.ndarray, np.ndarray, np.ndarray, np.ndarray]):
    """Pendulum-v1 with a small set of auditable I/O perturbations."""

    def __init__(
        self,
        scenario: str | PerturbationScenario = "nominal",
        *,
        render_mode: str | None = None,
        max_episode_steps: int | None = None,
    ) -> None:
        if max_episode_steps is not None and max_episode_steps < 1:
            raise ValueError("max_episode_steps must be positive")
        env = gym.make(
            "Pendulum-v1",
            render_mode=render_mode,
            max_episode_steps=max_episode_steps,
        )
        super().__init__(env)
        self.scenario = resolve_scenario(scenario)

        if not isinstance(self.action_space, Box):  # defensive: Pendulum is Box
            raise TypeError("Pendulum-v1 must expose a Box action space")

        self._transition_index = 0
        self._last_observation: np.ndarray | None = None
        self._action_queue: deque[np.ndarray] = deque()

    @property
    def transition_index(self) -> int:
        """Number of transitions completed since the last reset."""

        return self._transition_index

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, object] | None = None,
    ) -> tuple[np.ndarray, dict[str, object]]:
        observation, info = self.env.reset(seed=seed, options=options)
        if seed is not None:
            self.action_space.seed(seed)
            self.observation_space.seed(seed)

        self._transition_index = 0
        self._last_observation = np.asarray(observation).copy()
        zero_action = np.zeros(self.action_space.shape, dtype=self.action_space.dtype)
        self._action_queue = deque(
            zero_action.copy() for _ in range(self.scenario.actuation_latency_steps)
        )

        reset_info: dict[str, object] = dict(info)
        reset_info["scenario"] = self.scenario.name
        reset_info["perturbation"] = self.scenario.as_dict()
        return self._last_observation.copy(), reset_info

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, object]]:
        requested_action = np.asarray(action, dtype=self.action_space.dtype)
        if requested_action.shape != self.action_space.shape:
            raise ValueError(
                f"expected action shape {self.action_space.shape}, "
                f"received {requested_action.shape}"
            )
        requested_action = np.clip(requested_action, self.action_space.low, self.action_space.high)

        if self.scenario.actuation_latency_steps:
            delayed_action = self._action_queue.popleft()
            self._action_queue.append(requested_action.copy())
        else:
            delayed_action = requested_action.copy()

        transition_index = self._transition_index + 1
        impulse = (
            self.scenario.impulse_torque if transition_index == self.scenario.impulse_step else 0.0
        )
        applied_action = np.clip(
            delayed_action + impulse,
            self.action_space.low,
            self.action_space.high,
        ).astype(self.action_space.dtype, copy=False)

        observation, reward, terminated, truncated, info = self.env.step(applied_action)
        self._transition_index = transition_index

        sensor_dropout = transition_index in self.scenario.sensor_dropout_steps
        raw_observation = np.asarray(observation)
        if sensor_dropout:
            if self._last_observation is None:  # reset is required by Gymnasium
                raise RuntimeError("reset must be called before step")
            delivered_observation = self._last_observation.copy()
        else:
            delivered_observation = raw_observation.copy()
            self._last_observation = delivered_observation.copy()

        step_info: dict[str, object] = dict(info)
        step_info.update(
            {
                "scenario": self.scenario.name,
                "transition_index": transition_index,
                "requested_action": requested_action.copy(),
                "delayed_action": delayed_action.copy(),
                "applied_action": applied_action.copy(),
                "impulse_torque": float(impulse),
                "sensor_dropout": sensor_dropout,
            }
        )
        return (
            delivered_observation,
            float(reward),
            bool(terminated),
            bool(truncated),
            step_info,
        )


def make_env(
    scenario: str | PerturbationScenario = "nominal",
    *,
    seed: int | None = None,
    render_mode: str | None = None,
    perturbations: Mapping[str, object] | None = None,
    max_episode_steps: int | None = None,
) -> PerturbedPendulum:
    """Construct a wrapped Pendulum environment and optionally seed its spaces.

    The caller still controls episode boundaries.  Passing ``seed`` performs an
    initial reset so sampling from either space is reproducible; training code
    may safely reset again with the same or a different episode seed.
    """

    resolved = (
        scenario_from_parameters(scenario, perturbations)
        if isinstance(scenario, str) and perturbations is not None
        else resolve_scenario(scenario)
    )
    env = PerturbedPendulum(
        scenario=resolved,
        render_mode=render_mode,
        max_episode_steps=max_episode_steps,
    )
    if seed is not None:
        env.reset(seed=seed)
    return env
