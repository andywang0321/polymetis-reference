"""Adapter over the old Polymetis ``RobotInterface`` (the fairo pin).

``torch`` and ``polymetis`` are imported inside ``connect`` so the rest of
the toolkit runs without them.  Every method returns an ``ArmFault`` for an
expected failure instead of raising.
"""

from __future__ import annotations

from typing import Any, Optional, Union

import numpy as np

from .arm import ArmFault, ArmMetadata, JointSample
from .law import controller_metadata

_STATE_FIELDS = (
    "joint_positions",
    "joint_velocities",
    "joint_torques_computed",
    "prev_joint_torques_computed_safened",
    "motor_torques_measured",
    "motor_torques_external",
)


def _vec(state: Any, name: str) -> np.ndarray:
    values = getattr(state, name, None)
    return np.full(7, np.nan) if values is None else np.asarray(values, dtype=np.float64)


def _sample_from_state(state: Any) -> JointSample:
    timestamp = getattr(state, "timestamp", None)
    t_state_ns = 0 if timestamp is None else int(timestamp.seconds) * 1_000_000_000 + int(timestamp.nanos)
    return JointSample(
        q=_vec(state, "joint_positions"),
        dq=_vec(state, "joint_velocities"),
        tau_computed=_vec(state, "joint_torques_computed"),
        tau_safened=_vec(state, "prev_joint_torques_computed_safened"),
        tau_measured=_vec(state, "motor_torques_measured"),
        tau_external=_vec(state, "motor_torques_external"),
        t_state_ns=t_state_ns,
        latency_ms=float(getattr(state, "prev_controller_latency_ms", 0.0)),
        command_ok=bool(getattr(state, "prev_command_successful", True)),
        error_code=int(getattr(state, "error_code", 0)),
    )


def _metadata_from_interface(interface: Any) -> Optional[ArmMetadata]:
    meta = getattr(interface, "metadata", None)
    if meta is None:
        return None

    def floats(name: str) -> tuple:
        return tuple(float(x) for x in getattr(meta, name))

    return ArmMetadata(
        kq=floats("default_Kq"),
        kqd=floats("default_Kqd"),
        kx=floats("default_Kx"),
        kxd=floats("default_Kxd"),
        hz=float(meta.hz),
        ee_link=str(getattr(meta, "ee_link_name", controller_metadata()["ee_link_name"])),
    )


class PolymetisArm:
    """The robot boundary as implemented by the pinned Polymetis client."""

    def __init__(
        self,
        ip_address: str = "localhost",
        port: int = 50051,
        use_grav_comp: bool = True,
    ) -> None:
        self._ip_address = ip_address
        self._port = int(port)
        self._use_grav_comp = bool(use_grav_comp)
        self._torch: Any = None
        self._robot: Any = None
        self._metadata: Optional[ArmMetadata] = None

    def connect(self) -> Optional[ArmFault]:
        try:
            import torch
            from polymetis import RobotInterface
        except Exception as exc:
            return ArmFault(
                f"could not import torch/polymetis; run inside the pinned 'polymetis-local' environment ({exc})"
            )
        try:
            self._robot = RobotInterface(
                ip_address=self._ip_address,
                port=self._port,
                use_grav_comp=self._use_grav_comp,
            )
            self._torch = torch
            self._metadata = _metadata_from_interface(self._robot)
        except Exception as exc:
            return ArmFault(
                f"could not connect to the Polymetis robot client at "
                f"{self._ip_address}:{self._port} ({exc}); is launch_robot.py running?"
            )
        return None

    def metadata(self) -> Optional[ArmMetadata]:
        return self._metadata

    def read(self) -> Union[JointSample, ArmFault]:
        try:
            return _sample_from_state(self._robot.get_robot_state())
        except Exception as exc:
            return ArmFault(f"get_robot_state failed ({exc})")

    def send_target(self, q_d: np.ndarray) -> Optional[ArmFault]:
        try:
            self._robot.update_desired_joint_positions(self._torch.tensor(np.asarray(q_d, dtype=np.float32)))
        except Exception as exc:
            return ArmFault(f"update_desired_joint_positions failed ({exc})")
        return None

    def reset_to(self, q: np.ndarray) -> Optional[ArmFault]:
        try:
            self._robot.move_to_joint_positions(self._torch.tensor(np.asarray(q, dtype=np.float32)))
        except Exception as exc:
            return ArmFault(f"move_to_joint_positions failed ({exc})")
        return None

    def start_impedance(self) -> Optional[ArmFault]:
        try:
            self._robot.start_cartesian_impedance()
        except Exception as exc:
            return ArmFault(f"start_cartesian_impedance failed ({exc})")
        return None

    def stop(self) -> None:
        if self._robot is None:
            return
        try:
            if self._robot.is_running_policy():
                self._robot.terminate_current_policy(return_log=False, timeout=5.0)
        except Exception:
            pass

    def policy_running(self) -> Optional[bool]:
        try:
            return bool(self._robot.is_running_policy())
        except Exception:
            return None

    def ee_position(self, q: np.ndarray) -> Optional[np.ndarray]:
        try:
            position, _ = self._robot.robot_model.forward_kinematics(
                self._torch.tensor(np.asarray(q, dtype=np.float32))
            )
            return np.asarray(position, dtype=np.float64).reshape(3)
        except Exception:
            return None
