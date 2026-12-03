"""DROID reference constants and the action-to-target convention.

Sources (verified from the pinned source, see ``investigation/findings.md``):

- ``droid-dataset/droid/config/panda/franka_hardware.yaml`` (gains, rates)
- ``droid/robot_ik/robot_ik_solver.py`` (0.2 rad scale, joint limits)
- ``droid/franka/robot.py`` (``joint_velocity_to_delta``)
- ``facebookresearch/fairo@0a01a7f`` polymetis (the controller law, in ``law.py``)
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

CONTROL_HZ = 15.0
CONTROL_PERIOD_S = 1.0 / CONTROL_HZ

# DROID normalizes the velocity vector so max|v| <= 1, then scales by this
# constant to get a per-tick joint delta in radians.
ACTION_SCALE = 0.2

# controller constants from DROID's franka_hardware.yaml
KQ = np.array([40.0, 30.0, 50.0, 25.0, 35.0, 25.0, 10.0])
KQD = np.array([4.0, 6.0, 5.0, 5.0, 3.0, 2.0, 1.0])
KX = np.diag([400.0, 400.0, 400.0, 15.0, 15.0, 15.0])
KXD = np.diag([37.0, 37.0, 37.0, 2.0, 2.0, 2.0])

TORQUE_LIMITS = np.array([86.0] * 4 + [11.5] * 3)

# (low, high) per joint; DROID's safety controller keeps 0.2 rad of margin.
JOINT_LIMITS = np.array(
    [
        [-2.8973, 2.8973],
        [-1.7628, 1.7628],
        [-2.8973, 2.8973],
        [-3.0718, -0.0698],
        [-2.8973, 2.8973],
        [-0.0175, 3.7525],
        [-2.8973, 2.8973],
    ]
)

JOINT_VEL_LIMITS = np.array([2.075] * 4 + [2.51] * 3)

# DROID's reset pose (droid/robot_env.py ``reset_joints``).
RESET_JOINTS = np.array([0.0, -math.pi / 5.0, 0.0, -4.0 * math.pi / 5.0, 0.0, 3.0 * math.pi / 5.0, 0.0])

# polymetis metadata ``ee_link_name`` for the Panda config.
EE_LINK_NAME = "panda_link8"

# Conservative flange-z abort floor for human-supervised reference sessions.
DEFAULT_Z_FLOOR_M = 0.10


def normalize_velocity(v: np.ndarray) -> np.ndarray:
    """DROID's ``joint_velocity_to_delta`` normalization: max|v| <= 1."""
    v = np.asarray(v, dtype=np.float64)
    return v / np.maximum(np.max(np.abs(v)), 1.0)


def velocity_to_target(
    q_measured: np.ndarray,
    v_action: np.ndarray,
    scale: float = ACTION_SCALE,
    limits: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Absolute joint target for a normalized velocity action.

    ``q_d = clip(q_measured + scale * normalize(v))``.  ``limits`` is an
    optional (7, 2) array of (low, high) per joint.
    """
    q_d = np.asarray(q_measured, dtype=np.float64) + scale * normalize_velocity(v_action)
    if limits is None:
        return q_d
    return np.clip(q_d, np.asarray(limits)[:, 0], np.asarray(limits)[:, 1])


def joint_step_rad(q: np.ndarray, q_d: np.ndarray) -> float:
    """Largest absolute per-joint difference, in radians."""
    return float(np.max(np.abs(np.asarray(q_d) - np.asarray(q))))


def within_limits(q: np.ndarray, margin_rad: float) -> bool:
    """True when every joint is at least ``margin_rad`` inside its limits."""
    q = np.asarray(q)
    low = JOINT_LIMITS[:, 0] + margin_rad
    high = JOINT_LIMITS[:, 1] - margin_rad
    return bool(np.all(q >= low) and np.all(q <= high))


def reset_distance_rad(q: np.ndarray) -> float:
    """Largest absolute difference from DROID's reset pose, in radians."""
    return joint_step_rad(q, RESET_JOINTS)
