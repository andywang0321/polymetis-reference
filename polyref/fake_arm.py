"""An in-memory arm for tests and for ``polyref --fake`` sessions.

The fake does not model Franka dynamics.  Its job is to exercise the
session logic end to end without a robot: a target is adopted immediately,
the state is deterministic, and faults can be injected by tick.
"""

from __future__ import annotations

from typing import Optional, Sequence, Union

import numpy as np

from . import droid
from .arm import ArmFault, ArmMetadata, JointSample


class FakeArm:
    """Deterministic ``ArmPort`` implementation."""

    def __init__(
        self,
        metadata: Optional[ArmMetadata] = None,
        q0: Optional[np.ndarray] = None,
        fault_at_read: Optional[int] = None,
    ) -> None:
        self._metadata = metadata or self._droid_metadata()
        self._q = droid.RESET_JOINTS.copy() if q0 is None else np.asarray(q0, dtype=np.float64)
        self._fault_at_read = fault_at_read
        self._reads = 0
        self._targets: list[np.ndarray] = []

    @staticmethod
    def _droid_metadata() -> ArmMetadata:
        return ArmMetadata(
            kq=tuple(droid.KQ),
            kqd=tuple(droid.KQD),
            kx=tuple(np.diag(droid.KX)),
            kxd=tuple(np.diag(droid.KXD)),
            hz=1000.0,
            ee_link=droid.EE_LINK_NAME,
        )

    @property
    def targets(self) -> Sequence[np.ndarray]:
        return tuple(self._targets)

    @property
    def q(self) -> np.ndarray:
        return self._q.copy()

    def connect(self) -> Optional[ArmFault]:
        return None

    def metadata(self) -> Optional[ArmMetadata]:
        return self._metadata

    def read(self) -> Union[JointSample, ArmFault]:
        if self._fault_at_read is not None and self._reads >= self._fault_at_read:
            return ArmFault("injected read fault")
        self._reads += 1
        return JointSample(
            q=self._q.copy(),
            dq=np.zeros(7),
            tau_computed=np.zeros(7),
            tau_safened=np.zeros(7),
            tau_measured=np.zeros(7),
            tau_external=np.zeros(7),
            t_state_ns=0,
            latency_ms=0.0,
            command_ok=True,
            error_code=0,
        )

    def send_target(self, q_d: np.ndarray) -> Optional[ArmFault]:
        target = np.asarray(q_d, dtype=np.float64).copy()
        self._targets.append(target)
        self._q = target
        return None

    def reset_to(self, q: np.ndarray) -> Optional[ArmFault]:
        self._q = np.asarray(q, dtype=np.float64).copy()
        return None

    def start_impedance(self) -> Optional[ArmFault]:
        return None

    def stop(self) -> None:
        pass

    def policy_running(self) -> Optional[bool]:
        return False

    def ee_position(self, q: np.ndarray) -> Optional[np.ndarray]:
        return np.array([0.5, 0.0, 0.3])
