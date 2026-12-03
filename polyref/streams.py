"""The target-stream boundary and the absolute streams.

A stream answers one question per 15 Hz tick: what absolute joint target
should the controller receive?  ``hold`` reproduces DROID's "do nothing"
action; ``step`` is the step-response probe.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol, Tuple

import numpy as np

from . import droid


@dataclass(frozen=True)
class Target:
    """One tick's target and its equivalent normalized velocity."""

    q_d: np.ndarray
    v_equiv: np.ndarray
    phase: str


class TargetStream(Protocol):
    def __len__(self) -> int: ...

    def target(self, tick: int, q_measured: np.ndarray) -> Target: ...


def absolute_target(q_d: np.ndarray, q_measured: np.ndarray, phase: str) -> Target:
    """Wrap an absolute target, deriving the equivalent normalized velocity."""
    velocity = (np.asarray(q_d) - np.asarray(q_measured)) / droid.ACTION_SCALE
    return Target(np.asarray(q_d, dtype=np.float64), np.clip(velocity, -1.0, 1.0), phase)


class HoldStream:
    """DROID ``v = 0``: the target follows the measured pose."""

    def __init__(self, n_ticks: int) -> None:
        self._n_ticks = int(n_ticks)

    def __len__(self) -> int:
        return self._n_ticks

    def target(self, tick: int, q_measured: np.ndarray) -> Target:
        return absolute_target(q_measured, q_measured, "hold")


@dataclass(frozen=True)
class StepConfig:
    joints: Tuple[int, ...] = (0, 1, 3, 4, 5, 6)
    amplitude_rad: float = 0.05
    hold_ticks: int = 8
    settle_ticks: int = 8


def step_tick_count(config: Optional[StepConfig] = None) -> int:
    """Number of ticks a ``StepStream`` produces for the given config."""
    cfg = config or StepConfig()
    return cfg.settle_ticks + len(cfg.joints) * 2 * 2 * cfg.hold_ticks


class StepStream:
    """Single-joint absolute steps from a base pose, then back."""

    def __init__(
        self,
        base: np.ndarray,
        config: Optional[StepConfig] = None,
        limits: Optional[np.ndarray] = None,
    ) -> None:
        self._base = np.asarray(base, dtype=np.float64).copy()
        self._config = config or StepConfig()
        self._limits = droid.JOINT_LIMITS if limits is None else np.asarray(limits)
        self._targets, self._phases = self._build()

    def _build(self) -> Tuple[np.ndarray, Tuple[str, ...]]:
        cfg = self._config
        targets = [self._base.copy() for _ in range(cfg.settle_ticks)]
        phases = ["step:base"] * cfg.settle_ticks
        for joint in cfg.joints:
            for sign in (1.0, -1.0):
                targets.extend([self._stepped(joint, sign)] * cfg.hold_ticks)
                phases.extend([f"step:j{joint + 1}{'+' if sign > 0 else '-'}"] * cfg.hold_ticks)
                targets.extend([self._base.copy()] * cfg.hold_ticks)
                phases.extend([f"step:j{joint + 1}:return"] * cfg.hold_ticks)
        return np.asarray(targets, dtype=np.float64), tuple(phases)

    def _stepped(self, joint: int, sign: float) -> np.ndarray:
        q = self._base.copy()
        low, high = self._limits[joint]
        q[joint] = float(np.clip(q[joint] + sign * self._config.amplitude_rad, low, high))
        return q

    def __len__(self) -> int:
        return len(self._targets)

    def target(self, tick: int, q_measured: np.ndarray) -> Target:
        return absolute_target(self._targets[tick], q_measured, self._phases[tick])
