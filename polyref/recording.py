"""The on-disk recording format shared by the Polymetis and neodroid runs.

One session is one ``.npz`` (compressed arrays, no pickle) plus one
``.json`` (human-readable metadata).  Arrays are indexed by the 15 Hz tick;
the controller's 1 kHz samples are not recorded.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

SCHEMA_VERSION = 1
NDOF = 7

# npz column -> per-tick shape; None means a scalar column.
COLUMNS: Dict[str, Optional[Tuple[int, ...]]] = {
    "tick": None,
    "phase": None,
    "t_loop_ns": None,
    "q": (NDOF,),
    "dq": (NDOF,),
    "q_d": (NDOF,),
    "v_action": (NDOF,),
    "t_state_ns": None,
    "t_send_start_ns": None,
    "t_send_end_ns": None,
    "tau_computed": (NDOF,),
    "tau_safened": (NDOF,),
    "tau_measured": (NDOF,),
    "tau_external": (NDOF,),
    "latency_ms": None,
    "command_ok": None,
    "error_code": None,
    "gripper": None,
}

REQUIRED = ("tick", "phase", "t_loop_ns", "q", "dq", "q_d", "v_action")


@dataclass
class Recording:
    """A recorded session; every array has leading dimension ``n_ticks``."""

    tick: np.ndarray
    phase: np.ndarray
    t_loop_ns: np.ndarray
    q: np.ndarray
    dq: np.ndarray
    q_d: np.ndarray
    v_action: np.ndarray
    t_state_ns: Optional[np.ndarray] = None
    t_send_start_ns: Optional[np.ndarray] = None
    t_send_end_ns: Optional[np.ndarray] = None
    tau_computed: Optional[np.ndarray] = None
    tau_safened: Optional[np.ndarray] = None
    tau_measured: Optional[np.ndarray] = None
    tau_external: Optional[np.ndarray] = None
    latency_ms: Optional[np.ndarray] = None
    command_ok: Optional[np.ndarray] = None
    error_code: Optional[np.ndarray] = None
    gripper: Optional[np.ndarray] = None

    def __len__(self) -> int:
        return int(self.tick.shape[0])

    def arrays(self) -> Dict[str, np.ndarray]:
        """The non-``None`` columns, ready for ``np.savez_compressed``."""
        present = {}
        for name in COLUMNS:
            value = getattr(self, name)
            if value is not None:
                present[name] = np.asarray(value)
        return present


# ---------------------------------------------------------------------------
# Save / load
# ---------------------------------------------------------------------------


def save(path: Path, recording: Recording, metadata: Dict[str, Any]) -> Path:
    """Write ``<path>.npz`` and ``<path>.json``; return the npz path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(metadata)
    meta.update(schema_version=SCHEMA_VERSION, n_ticks=len(recording))
    arrays = recording.arrays()
    arrays["__meta__"] = np.array(json.dumps(meta, indent=2, sort_keys=True, default=str))
    npz_path = path.with_suffix(".npz")
    np.savez_compressed(npz_path, **arrays)  # ty: ignore[invalid-argument-type]
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2, sort_keys=True, default=str))
    return npz_path


def load(path: Path, *, check: bool = True) -> Tuple[Recording, Dict[str, Any]]:
    """Read a recording written by :func:`save`."""
    path = Path(path)
    if path.suffix != ".npz":
        path = path.with_suffix(".npz")
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files if key != "__meta__"}
        meta = json.loads(str(data["__meta__"]))
    recording = Recording(**arrays)
    if check:
        problems = validate(recording, meta)
        if problems:
            raise ValueError("invalid recording:\n  - " + "\n  - ".join(problems))
    return recording, meta


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _shape_problems(recording: Recording) -> List[str]:
    n = len(recording)
    problems: List[str] = []
    for name, tail in COLUMNS.items():
        value = getattr(recording, name)
        if value is None:
            if name in REQUIRED:
                problems.append(f"missing required array '{name}'")
            continue
        expected = (n,) if tail is None else (n, *tail)
        if np.asarray(value).shape != expected:
            problems.append(f"'{name}' has shape {np.asarray(value).shape}, expected {expected}")
    return problems


def _time_problems(recording: Recording) -> List[str]:
    if recording.tick.shape[0] == 0:
        return ["recording has zero ticks"]
    problems: List[str] = []
    if not np.all(np.diff(recording.tick) == 1):
        problems.append("tick is not a contiguous 0..N-1 range")
    if not np.all(np.diff(recording.t_loop_ns) >= 0):
        problems.append("t_loop_ns is not monotonic")
    return problems


def _value_problems(recording: Recording) -> List[str]:
    problems: List[str] = []
    for name in COLUMNS:
        value = getattr(recording, name)
        if value is None or name in ("gripper", "phase"):
            continue
        if not np.all(np.isfinite(np.asarray(value, dtype=np.float64))):
            problems.append(f"'{name}' contains non-finite values")
    q = np.asarray(recording.q, dtype=np.float64)
    low, high = np.full(7, -3.3), np.full(7, 3.9)
    if np.any(q < low) or np.any(q > high):
        problems.append("q contains values outside the hardware joint range")
    return problems


def validate(recording: Recording, metadata: Optional[Dict[str, Any]] = None) -> List[str]:
    """Return a list of human-readable problems; empty means valid."""
    problems = _shape_problems(recording) + _time_problems(recording) + _value_problems(recording)
    if metadata is not None:
        if metadata.get("schema_version") != SCHEMA_VERSION:
            problems.append(f"meta schema_version {metadata.get('schema_version')!r} != {SCHEMA_VERSION}")
        if metadata.get("n_ticks") not in (None, len(recording)):
            problems.append(f"meta n_ticks {metadata.get('n_ticks')} != {len(recording)}")
    return problems


# ---------------------------------------------------------------------------
# Summary statistics
# ---------------------------------------------------------------------------


def timing_stats(recording: Recording, skip: int = 0) -> Dict[str, float]:
    """Loop timing statistics from tick ``skip`` on (the default is all ticks)."""
    start = min(max(skip, 0), len(recording))
    ticks = recording.t_loop_ns[start:]
    n = int(ticks.shape[0])
    if n < 2:
        return {"n_ticks": float(n)}
    dt = np.diff(ticks).astype(np.float64) / 1e9
    median_dt = float(np.median(dt))
    return {
        "n_ticks": float(n),
        "duration_s": float((ticks[-1] - ticks[0]) / 1e9),
        "rate_hz": 1.0 / median_dt if median_dt > 0 else 0.0,
        "dt_median_ms": median_dt * 1e3,
        "dt_p95_ms": float(np.percentile(dt, 95) * 1e3),
        "dt_max_ms": float(np.max(dt) * 1e3),
        "dt_jitter_ms": float(np.std(dt) * 1e3),
    }


def summary(recording: Recording, metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Compact, JSON-serialisable description used after a session."""
    out: Dict[str, Any] = {
        "n_ticks": len(recording),
        "phases": sorted({str(p) for p in recording.phase}),
        "timing": timing_stats(recording),
        "q_min": np.min(recording.q, axis=0).round(4).tolist(),
        "q_max": np.max(recording.q, axis=0).round(4).tolist(),
        "target_step_max_rad": float(np.max(np.abs(recording.q_d - recording.q))),
        "action_abs_max": float(np.max(np.abs(recording.v_action))),
    }
    if recording.tau_computed is not None:
        out["tau_computed_abs_max"] = float(np.max(np.abs(recording.tau_computed)))
    if recording.error_code is not None:
        out["error_ticks"] = int(np.count_nonzero(np.asarray(recording.error_code)))
    if metadata is not None:
        out["mode"] = metadata.get("mode")
        out["aborted"] = bool(metadata.get("aborted", False))
        out["abort_reason"] = metadata.get("abort_reason")
    return out
