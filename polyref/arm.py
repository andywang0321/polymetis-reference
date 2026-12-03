"""The arm boundary: one narrow port, two adapters (Polymetis, fake).

Everything the session needs from a robot lives here as data.  Adapter
methods return ``ArmFault`` for anything the caller must handle (a
disconnected arm, a failed command packet); exceptions are reserved for bugs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol, Tuple, Union

import numpy as np


@dataclass(frozen=True)
class ArmMetadata:
    """Controller metadata served by the robot client."""

    kq: Tuple[float, ...]
    kqd: Tuple[float, ...]
    kx: Tuple[float, ...]
    kxd: Tuple[float, ...]
    hz: float
    ee_link: str


@dataclass(frozen=True)
class JointSample:
    """One measured robot state, sampled by the 15 Hz loop."""

    q: np.ndarray
    dq: np.ndarray
    tau_computed: np.ndarray
    tau_safened: np.ndarray
    tau_measured: np.ndarray
    tau_external: np.ndarray
    t_state_ns: int
    latency_ms: float
    command_ok: bool
    error_code: int


@dataclass(frozen=True)
class ArmFault:
    """An expected failure at the arm boundary."""

    message: str


def as_fault(result: Union[JointSample, ArmFault, None]) -> Optional[ArmFault]:
    """Return the fault in ``result``, or ``None`` when it succeeded."""
    return result if isinstance(result, ArmFault) else None


class ArmPort(Protocol):
    """What the session needs; implemented by ``PolymetisArm`` and ``FakeArm``."""

    def connect(self) -> Optional[ArmFault]:
        """Open the connection; return a fault instead of raising."""
        ...

    def metadata(self) -> Optional[ArmMetadata]:
        """Controller metadata, or ``None`` before ``connect``."""
        ...

    def read(self) -> Union[JointSample, ArmFault]:
        """Sample the robot state."""
        ...

    def send_target(self, q_d: np.ndarray) -> Optional[ArmFault]:
        """Set the absolute joint target used by the running controller."""
        ...

    def reset_to(self, q: np.ndarray) -> Optional[ArmFault]:
        """Blocking joint move used by the session reset."""
        ...

    def start_impedance(self) -> Optional[ArmFault]:
        """Start DROID's hybrid joint impedance controller."""
        ...

    def stop(self) -> None:
        """Stop the controller; safe to call more than once."""
        ...

    def policy_running(self) -> Optional[bool]:
        """Whether a controller policy is active; ``None`` if unknown."""
        ...

    def ee_position(self, q: np.ndarray) -> Optional[np.ndarray]:
        """Flange position for the z-floor guard, or ``None`` if unavailable."""
        ...
