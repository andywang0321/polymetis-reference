"""A slow, bounded absolute trajectory: the synthetic stand-in for a policy
commanding a moving target.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from . import droid
from .streams import Target, absolute_target

#: Conservative amplitudes (rad) for the DROID reset pose.  Shoulder and
#: elbow move the tool most, so they stay smaller.
DEFAULT_AMPLITUDE = np.array([0.06, 0.05, 0.05, 0.05, 0.05, 0.05, 0.08])
DEFAULT_FREQUENCY_RANGE_HZ = (0.05, 0.15)


class SmoothStream:
    """Sum-of-sinusoids absolute target, ramped in over one second."""

    def __init__(
        self,
        base: np.ndarray,
        duration_s: float = 20.0,
        seed: int = 0,
        amplitude: Optional[np.ndarray] = None,
        amplitude_scale: float = 1.0,
        frequency_scale: float = 1.0,
    ) -> None:
        if not math.isfinite(amplitude_scale) or amplitude_scale <= 0.0:
            raise ValueError("amplitude_scale must be a positive finite number")
        if not math.isfinite(frequency_scale) or frequency_scale <= 0.0:
            raise ValueError("frequency_scale must be a positive finite number")
        self._base = np.asarray(base, dtype=np.float64).copy()
        self._ticks = max(1, int(round(duration_s * droid.CONTROL_HZ)))
        rng = np.random.default_rng(seed)
        low, high = DEFAULT_FREQUENCY_RANGE_HZ
        self._frequencies = rng.uniform(low, high, size=7) * frequency_scale
        self._phases = rng.uniform(0.0, 2.0 * math.pi, size=7)
        base_amplitude = DEFAULT_AMPLITUDE if amplitude is None else np.asarray(amplitude, dtype=float)
        self._amplitude = base_amplitude * amplitude_scale
        if self._amplitude.shape != (7,):
            raise ValueError("amplitude must be a 7-vector")

    def __len__(self) -> int:
        return self._ticks

    def offset(self, tick: int) -> np.ndarray:
        time_s = tick / droid.CONTROL_HZ
        ramp = min(1.0, time_s)
        angle = 2.0 * math.pi * self._frequencies * time_s + self._phases
        return ramp * self._amplitude * np.sin(angle)

    def target(self, tick: int, q_measured: np.ndarray) -> Target:
        q_d = np.clip(
            self._base + self.offset(tick),
            droid.JOINT_LIMITS[:, 0],
            droid.JOINT_LIMITS[:, 1],
        )
        return absolute_target(q_d, q_measured, "smooth")
