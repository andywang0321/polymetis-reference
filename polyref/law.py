"""DROID's controller law, recomputed offline.

The reference is ``HybridJointImpedanceControl`` from fairo's torchcontrol:

    tau = (J^T Kx J + diag(Kq))(q_d - q)
        + (J^T Kxd J + diag(Kqd))(-dq)
        + coriolis

with the full 6x7 end-effector Jacobian.  Gravity is compensated by the
Franka control box, so it is not part of this law.  ``coriolis`` comes from
the caller's model (pinocchio): ``rnea(q, dq, 0) - rnea(q, 0, 0)``.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from . import droid


def hybrid_gains(jacobian: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``Kp = J^T Kx J + diag(Kq)`` and the damping twin.

    ``jacobian`` must be 6x7 (linear rows first).  Both Kx blocks are
    isotropic, so the result does not depend on the Jacobian's frame
    convention, only on the frame's origin.
    """
    j = np.asarray(jacobian, dtype=np.float64)
    if j.shape != (6, 7):
        raise ValueError(f"expected a 6x7 Jacobian, got {j.shape}")
    return j.T @ droid.KX @ j + np.diag(droid.KQ), j.T @ droid.KXD @ j + np.diag(droid.KQD)


def hybrid_torque(
    q: np.ndarray,
    dq: np.ndarray,
    q_d: np.ndarray,
    jacobian: np.ndarray,
    coriolis: Optional[np.ndarray] = None,
) -> np.ndarray:
    """DROID's commanded torque for one controller tick."""
    kp, kd = hybrid_gains(jacobian)
    tau = kp @ (np.asarray(q_d, dtype=np.float64) - np.asarray(q, dtype=np.float64))
    tau = tau + kd @ (-np.asarray(dq, dtype=np.float64))
    if coriolis is None:
        return tau
    return tau + np.asarray(coriolis, dtype=np.float64)


def controller_metadata() -> dict:
    """Controller constants for recording provenance."""
    return {
        "control_hz": droid.CONTROL_HZ,
        "action_scale": droid.ACTION_SCALE,
        "Kq": droid.KQ.tolist(),
        "Kqd": droid.KQD.tolist(),
        "Kx": np.diag(droid.KX).tolist(),
        "Kxd": np.diag(droid.KXD).tolist(),
        "torque_limits": droid.TORQUE_LIMITS.tolist(),
        "joint_limits": droid.JOINT_LIMITS.tolist(),
        "reset_joints": droid.RESET_JOINTS.tolist(),
        "ee_link_name": droid.EE_LINK_NAME,
        "gravity": "compensated by the Franka control box",
        "coriolis": "added by the controller (fairo torchcontrol InverseDynamics)",
    }
