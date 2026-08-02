"""Transparent classical controllers for comparison with learned policies."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _pendulum_state(observation: np.ndarray) -> tuple[float, float]:
    observation = np.asarray(observation, dtype=np.float64)
    if observation.shape != (3,):
        raise ValueError("expected Pendulum observation [cos(theta), sin(theta), theta_dot]")
    theta = float(np.arctan2(observation[1], observation[0]))
    theta_dot = float(observation[2])
    return theta, theta_dot


@dataclass(frozen=True, slots=True)
class PDController:
    """Clipped proportional-derivative controller around the upright state."""

    kp: float = 8.0
    kd: float = 2.0
    torque_limit: float = 2.0

    def act(self, observation: np.ndarray, *, deterministic: bool = True) -> np.ndarray:
        del deterministic
        theta, theta_dot = _pendulum_state(observation)
        torque = -self.kp * theta - self.kd * theta_dot
        return np.array(
            [np.clip(torque, -self.torque_limit, self.torque_limit)],
            dtype=np.float32,
        )


@dataclass(frozen=True, slots=True)
class EnergyShapingPD:
    """Energy-shaping swing-up with a local PD stabilizer.

    The energy expression uses the same uniform-rod parameters as
    ``Pendulum-v1``.  Away from upright, torque adds or removes mechanical
    energy according to the direction of motion.  Inside ``switch_angle`` the
    controller switches to an ordinary PD law.  All constants are public and
    directly inspectable; this is a reference controller, not a tuned claim of
    optimality.
    """

    energy_gain: float = 2.0
    swing_damping: float = 0.05
    kp: float = 8.0
    kd: float = 2.0
    switch_angle: float = 0.5
    torque_limit: float = 2.0
    mass: float = 1.0
    length: float = 1.0
    gravity: float = 10.0
    direction_deadband: float = 1e-3

    def __post_init__(self) -> None:
        positive = {
            "energy_gain": self.energy_gain,
            "kp": self.kp,
            "kd": self.kd,
            "switch_angle": self.switch_angle,
            "torque_limit": self.torque_limit,
            "mass": self.mass,
            "length": self.length,
            "gravity": self.gravity,
            "direction_deadband": self.direction_deadband,
        }
        if any(value <= 0.0 for value in positive.values()):
            raise ValueError("controller gains and physical constants must be positive")
        if self.swing_damping < 0.0:
            raise ValueError("swing_damping must be non-negative")

    def act(self, observation: np.ndarray, *, deterministic: bool = True) -> np.ndarray:
        del deterministic
        theta, theta_dot = _pendulum_state(observation)

        if abs(theta) <= self.switch_angle:
            torque = -self.kp * theta - self.kd * theta_dot
        else:
            inertia = self.mass * self.length**2 / 3.0
            kinetic_energy = 0.5 * inertia * theta_dot**2
            potential_energy = 0.5 * self.mass * self.gravity * self.length * np.cos(theta)
            upright_energy = 0.5 * self.mass * self.gravity * self.length
            energy_error = upright_energy - (kinetic_energy + potential_energy)

            if abs(theta_dot) > self.direction_deadband:
                direction = float(np.sign(theta_dot))
            else:
                # Supplies a deterministic initial kick when nearly stationary.
                direction = 1.0 if np.sin(theta) >= 0.0 else -1.0
            torque = self.energy_gain * energy_error * direction - self.swing_damping * theta_dot

        return np.array(
            [np.clip(torque, -self.torque_limit, self.torque_limit)],
            dtype=np.float32,
        )
