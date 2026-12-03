"""Offline law check: recompute DROID's torque from ``(q, dq, q_d)``.

Pinocchio is an optional, dev-only dependency; when it is missing the check
returns ``{"skipped": ...}`` rather than failing.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np

from .. import law
from ..recording import Recording


def _load_model(urdf_path: str, ee_frame: str) -> Dict[str, Any]:
    import pinocchio as pin

    model = pin.buildModelFromUrdf(urdf_path)
    frame_id = model.getFrameId(ee_frame)
    return {"pin": pin, "model": model, "data": model.createData(), "frame_id": frame_id}


def _reference_torque(handle: Dict[str, Any], q: np.ndarray, dq: np.ndarray, q_d: np.ndarray) -> np.ndarray:
    pin, model, data = handle["pin"], handle["model"], handle["data"]
    pin.computeFrameJacobian(model, data, q, handle["frame_id"], pin.LOCAL_WORLD_ALIGNED)
    jacobian = np.asarray(pin.getFrameJacobian(model, data, handle["frame_id"], pin.LOCAL_WORLD_ALIGNED))
    zero = np.zeros(7)
    coriolis = np.asarray(pin.rnea(model, data, q, dq, zero)) - np.asarray(pin.rnea(model, data, q, zero, zero))
    return law.hybrid_torque(q, dq, q_d, jacobian, coriolis)


def _reference_torques(handle: Dict[str, Any], recording: Recording, n: int) -> np.ndarray:
    reference = np.full((n, 7), np.nan)
    for tick in range(1, n):
        try:
            reference[tick] = _reference_torque(handle, recording.q[tick], recording.dq[tick], recording.q_d[tick - 1])
        except Exception:
            continue
    return reference


def law_check(recording: Recording, urdf_path: str, ee_frame: str, max_ticks: int) -> Dict[str, Any]:
    """Compare the recorded ``tau_computed`` against DROID's law."""
    try:
        handle = _load_model(urdf_path, ee_frame)
    except ImportError:
        return {"skipped": "pinocchio not installed"}
    except Exception as exc:
        return {"skipped": f"could not load URDF/frame: {exc}"}
    if handle["model"].nq != 7:
        return {"skipped": f"URDF has nq={handle['model'].nq}, expected 7"}
    if recording.tau_computed is None:
        return {"skipped": "recording has no tau_computed"}

    n = min(max_ticks, len(recording), 100_000)
    reference = _reference_torques(handle, recording, n)
    measured = np.asarray(recording.tau_computed[:n], dtype=np.float64)
    valid = np.all(np.isfinite(reference), axis=1) & np.all(np.isfinite(measured), axis=1)
    valid[0] = False
    if not np.any(valid):
        return {"skipped": "no valid samples (FK/RNEA failed)"}
    diff = reference[valid] - measured[valid]
    return {
        "urdf": urdf_path,
        "ee_frame": ee_frame,
        "samples": int(valid.sum()),
        "per_joint_rms_nm": np.sqrt(np.mean(np.square(diff), axis=0)).round(4).tolist(),
        "overall_rms_nm": round(float(np.sqrt(np.mean(np.square(diff)))), 4),
        "note": "recorded torque is pre-safety and sampled once per 15 Hz tick",
    }
