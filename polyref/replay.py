"""DROID velocity-action replay: ``q_d = q_measured + 0.2 * normalize(v)``."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from . import droid
from .streams import Target, absolute_target

_NAMES = ("joint_velocity", "v", "actions")


@dataclass(frozen=True)
class ActionStream:
    """A recorded action sequence plus provenance."""

    joint_velocity: np.ndarray
    gripper: Optional[np.ndarray] = None
    info: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class StreamFault:
    """The action stream could not be loaded."""

    message: str


def _find_dataset(group: Any, names: Tuple[str, ...]) -> Optional[str]:
    """First existing dataset path whose basename is in ``names``."""
    matches: List[str] = []

    def visit(node: Any, prefix: str) -> None:
        for key in node:
            path = f"{prefix}/{key}" if prefix else key
            if hasattr(node[key], "keys"):
                visit(node[key], path)
            elif key in names:
                matches.append(path)

    visit(group, "")
    return matches[0] if matches else None


def _load_npz(path: Path) -> ActionStream:
    with np.load(path, allow_pickle=False) as data:
        name = next((key for key in _NAMES if key in data), None)
        if name is None:
            raise KeyError(f"{path}: no {_NAMES} array; keys={list(data.files)}")
        velocity = np.asarray(data[name], dtype=np.float64)
        gripper = np.asarray(data["gripper_position"], dtype=np.float64) if "gripper_position" in data else None
    if velocity.ndim == 2 and velocity.shape[1] == 8:
        velocity, gripper = velocity[:, :7], velocity[:, 7]
    return ActionStream(velocity, gripper, {"source": str(path.resolve())})


def _load_hdf5(path: Path) -> ActionStream:
    import h5py

    with h5py.File(path, "r") as handle:
        velocity_path = _find_dataset(handle, ("joint_velocity",))
        if velocity_path is None:
            raise KeyError(f"{path}: no 'joint_velocity' dataset")
        velocity = np.asarray(handle[velocity_path], dtype=np.float64)
        gripper_path = _find_dataset(handle, ("gripper_position",))
        gripper = np.asarray(handle[gripper_path], dtype=np.float64) if gripper_path else None
        info = {"source": str(path.resolve()), "h5_paths": {"joint_velocity": velocity_path}}
    return ActionStream(velocity, gripper, info)


def load_action_stream(path: Union[str, Path]) -> Union[ActionStream, StreamFault]:
    """Load a DROID action stream from ``.npz`` or raw ``.h5``."""
    path = Path(path)
    if not path.is_file():
        return StreamFault(f"action stream not found: {path}")
    try:
        stream = _load_npz(path) if path.suffix == ".npz" else _load_hdf5(path)
    except Exception as exc:
        return StreamFault(f"could not read {path}: {exc}")
    stream = ActionStream(np.atleast_2d(stream.joint_velocity), stream.gripper, stream.info)
    if stream.joint_velocity.shape[1] != 7:
        return StreamFault(f"joint velocity must be (N,7), got {stream.joint_velocity.shape}")
    if not np.all(np.isfinite(stream.joint_velocity)):
        return StreamFault("action stream contains non-finite values")
    return stream


def scaled(stream: ActionStream, scale: float) -> ActionStream:
    """Scale velocities by a safety factor, clamped to DROID's range."""
    velocity = np.clip(np.asarray(stream.joint_velocity) * float(scale), -1.0, 1.0)
    return ActionStream(velocity, stream.gripper, dict(stream.info, scale=float(scale)))


class ReplayStream:
    """DROID's velocity semantics over a recorded action stream."""

    def __init__(self, stream: ActionStream, max_ticks: Optional[int] = None) -> None:
        self._velocity = np.asarray(stream.joint_velocity, dtype=np.float64)
        self._n_ticks = len(self._velocity) if max_ticks is None else min(int(max_ticks), len(self._velocity))

    def __len__(self) -> int:
        return self._n_ticks

    def target(self, tick: int, q_measured: np.ndarray) -> Target:
        q_d = droid.velocity_to_target(q_measured, self._velocity[tick], limits=droid.JOINT_LIMITS)
        return absolute_target(q_d, q_measured, "replay")
