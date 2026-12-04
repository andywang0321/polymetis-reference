"""Replay a Polymetis reference recording on the neodroid station.

The core takes an injected clock and client, so it needs no station, socket or
real time; ``threepio`` is imported lazily by :func:`main` only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from . import droid, recording
from .recording import Recording

MODE = "replay-neodroid"
REFERENCE_KEYS = ("path", "sha256", "n_ticks", "mode", "created_at")
Q_KEY, DQ_KEY = "observation/joint_position", "observation/joint_velocity"
TICK_KEY, STATE_KEY = "neodroid/tick", "neodroid/t_capture_ns"
LATE_ACTION = "late_action"


@dataclass(frozen=True)
class ReferenceFault:
    message: str


@dataclass(frozen=True)
class ReplayConfig:
    reference_path: Union[str, Path]
    out: Union[str, Path]
    host: str = "127.0.0.1"
    port: int = 9090
    rate_hz: float = droid.CONTROL_HZ
    timeout_s: float = 30.0
    notes: str = ""


@dataclass(frozen=True)
class ReplayResult:
    recording: Recording
    metadata: Dict[str, Any]
    completed: int
    planned: int
    abort_reason: Optional[str] = None


def load_reference(path: Union[str, Path]) -> Union[Tuple[Recording, Dict[str, Any]], ReferenceFault]:
    """Load a reference recording plus its provenance; a fault is a value."""
    ref_path = Path(path)
    ref_path = ref_path if ref_path.suffix == ".npz" else ref_path.with_suffix(".npz")
    if not ref_path.is_file():
        return ReferenceFault(f"reference recording not found: {ref_path}")
    try:
        reference, meta = recording.load(ref_path)
    except Exception as exc:
        return ReferenceFault(f"could not read {ref_path}: {exc}")
    meta = dict(meta)
    sha = hashlib.sha256(ref_path.read_bytes()).hexdigest()
    meta.update(path=str(ref_path.resolve()), sha256=sha, n_ticks=len(reference))
    return reference, meta


def _gripper(reference: Recording, tick: int) -> float:
    """The commanded gripper value: finite reference value, else open (0.0)."""
    if reference.gripper is None:
        return 0.0
    value = float(reference.gripper[tick])
    return value if math.isfinite(value) else 0.0


def _observation(raw: object, expected_tick: int) -> Union[Tuple[np.ndarray, np.ndarray, int], str]:
    """Validate one station observation; a string is the abort reason."""
    if not isinstance(raw, Mapping):
        return f"bad observation: {type(raw).__name__}, expected a mapping"
    try:
        tick, t_state_ns = int(raw[TICK_KEY]), int(raw[STATE_KEY])
        q = np.asarray(raw[Q_KEY], dtype=np.float64)
        dq = np.asarray(raw[DQ_KEY], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as exc:
        return f"bad observation: {exc}"
    for name, value in (("q", q), ("dq", dq)):
        if value.shape != (recording.NDOF,) or not bool(np.all(np.isfinite(value))):
            return f"bad observation: {name} has shape {value.shape} or a non-finite value"
    if tick != expected_tick:
        return f"tick mismatch: station tick {tick}, expected {expected_tick}"
    return q, dq, t_state_ns


def _exchange(
    reference: Recording, tick: int, q_prev: np.ndarray, client: Any, clock: Callable[[], int]
) -> Union[Dict[str, Any], str]:
    """One reset (tick 0) or step exchange; a string is the abort reason."""
    velocity = np.asarray(reference.v_action[tick], dtype=np.float64)
    action = None if tick == 0 else [float(value) for value in velocity] + [_gripper(reference, tick)]
    t_start = clock()
    try:
        raw = client.reset() if tick == 0 else client.step(action)
    except Exception as exc:  # any client failure ends the session
        return f"tick {tick}: client failed: {type(exc).__name__}: {exc}"
    t_end = clock()
    observation = _observation(raw, tick)
    if isinstance(observation, str):
        return f"tick {tick}: {observation}"
    q, dq, t_state_ns = observation
    if tick == 0:
        v_action, q_d = np.zeros(recording.NDOF), np.array(q, copy=True)
    else:
        q_d = q_prev + droid.ACTION_SCALE * droid.normalize_velocity(velocity)
        v_action = velocity
    return {
        "tick": tick,
        "phase": str(reference.phase[tick]),
        "v_action": v_action,
        "q": q,
        "dq": dq,
        "q_d": q_d,
        "gripper": _gripper(reference, tick),
        "t_state_ns": t_state_ns,
        "t_send_start_ns": t_start,
        "t_send_end_ns": t_end,
    }


class _Recorder:
    """Accumulates per-tick rows, then truncates them to a ``Recording``."""

    def __init__(self) -> None:
        self.rows: List[Dict[str, Any]] = []

    def finish(self) -> Recording:
        rows, n, ndof = self.rows, len(self.rows), recording.NDOF

        def column(name: str, dtype: Any) -> np.ndarray:
            return np.asarray([row[name] for row in rows], dtype=dtype)

        def matrix(name: str) -> np.ndarray:
            return np.asarray([row[name] for row in rows], dtype=np.float64).reshape(n, ndof)

        return Recording(
            tick=column("tick", np.int64),
            phase=column("phase", "<U32"),
            t_loop_ns=column("t_send_start_ns", np.int64),
            t_state_ns=column("t_state_ns", np.int64),
            q=matrix("q"),
            dq=matrix("dq"),
            q_d=matrix("q_d"),
            v_action=matrix("v_action"),
            t_send_start_ns=column("t_send_start_ns", np.int64),
            t_send_end_ns=column("t_send_end_ns", np.int64),
            command_ok=np.ones(n, dtype=bool),
            error_code=np.zeros(n, dtype=np.int32),
            gripper=column("gripper", np.float64),
        )


def _run(
    reference: Recording, client: Any, clock: Callable[[], int], recorder: _Recorder
) -> Tuple[int, int, Optional[str]]:
    """Replay every tick; returns ``(completed, late_actions, abort_reason)``."""
    late_actions = 0
    q_prev = np.zeros(recording.NDOF)
    for tick in range(len(reference)):
        result = _exchange(reference, tick, q_prev, client, clock)
        if isinstance(result, str):
            return len(recorder.rows), late_actions, result
        recorder.rows.append(result)
        q_prev = result["q"]
        # One late action can arrive twice: as a status message and again in the
        # observation's warnings, so count at most one late action per exchange.
        codes = set(getattr(client, "last_warnings", ()) or ())
        fatal = sorted(codes - {LATE_ACTION})
        if fatal:
            return len(recorder.rows), late_actions, f"station warning: {fatal[0]}"
        late_actions += 1 if LATE_ACTION in codes else 0
    return len(recorder.rows), late_actions, None


def replay(
    reference: Recording,
    meta: Dict[str, Any],
    client: Any,
    clock: Callable[[], int] = time.monotonic_ns,
) -> ReplayResult:
    """Replay ``reference`` against ``client``; builds the metadata, saves nothing.

    ``meta`` is the driver metadata seed (mode, reference, station, rate_hz,
    notes); the outcome fields are filled in here.  The client needs ``reset()``,
    ``step(action)`` and, optionally, a drained ``last_warnings`` sequence.
    """
    recorder = _Recorder()
    completed, late_actions, abort = _run(reference, client, clock, recorder)
    meta = dict(meta)
    meta.update(
        n_ticks_planned=len(reference),
        n_ticks_completed=completed,
        aborted=abort is not None,
        abort_reason=abort,
        late_actions=late_actions,
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        environment={"python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform()},
    )
    return ReplayResult(recorder.finish(), meta, completed, len(reference), abort)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Replay a Polymetis reference stream on the neodroid station.")
    parser.add_argument("--ref", required=True, help="Reference recording (.npz; .json beside it optional).")
    parser.add_argument("--host", default="127.0.0.1", help="Station host.")
    parser.add_argument("--port", type=int, default=9090, help="Station port.")
    parser.add_argument("--out", required=True, help="Output prefix (writes <out>.npz + <out>.json).")
    parser.add_argument("--rate", type=float, default=droid.CONTROL_HZ, help="Client handshake rate [Hz].")
    parser.add_argument("--timeout", type=float, default=30.0, help="Client timeout [s].")
    parser.add_argument("--notes", default="", help="Free-form provenance stored in the metadata.")
    parser.add_argument("--yes", action="store_true", help="Skip the safety confirmation (the replay moves the arm).")
    return parser


def _confirm(config: ReplayConfig) -> bool:
    """Ask for the safety confirmation; everything goes to stderr."""
    print(f"Replay {config.reference_path} on {config.host}:{config.port} -> {config.out}", file=sys.stderr)
    print("This moves the arm: e-stop in hand, workspace clear, FCI active, no other FCI client.", file=sys.stderr)
    print("Type 'yes' to start the replay: ", end="", file=sys.stderr, flush=True)
    try:
        confirmed = input().strip().lower() == "yes"
    except EOFError:
        confirmed = False
    if not confirmed:
        print("replay cancelled", file=sys.stderr)
    return confirmed


def _connect(robot_class: Any, config: ReplayConfig) -> Tuple[Any, Optional[Tuple[int, str]]]:
    """Connect with the lazily imported client class; failures carry an exit code."""
    try:
        return robot_class(config.host, config.port, rate=config.rate_hz, timeout=config.timeout_s), None
    except Exception as exc:
        return None, (4, f"could not connect to {config.host}:{config.port}: {type(exc).__name__}: {exc}")


def _summary(result: ReplayResult, out: Path) -> Dict[str, Any]:
    if not result.completed:
        return {"out": str(out), "n_ticks": 0, "aborted": True, "abort_reason": result.abort_reason}
    return {"out": str(out), **recording.summary(result.recording, result.metadata)}


def _metadata_seed(config: ReplayConfig, reference_meta: Dict[str, Any]) -> Dict[str, Any]:
    """Driver-level metadata; :func:`replay` adds the outcome fields."""
    return {
        "mode": MODE,
        "reference": {key: reference_meta.get(key) for key in REFERENCE_KEYS},
        "station": {"host": config.host, "port": config.port},
        "rate_hz": config.rate_hz,
        "notes": config.notes,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point; returns 0 ok, 2 usage/config, 3 reference fault, 4 abort."""
    args = build_parser().parse_args(argv)
    config = ReplayConfig(args.ref, args.out, args.host, args.port, args.rate, args.timeout, args.notes)
    loaded = load_reference(config.reference_path)
    if isinstance(loaded, ReferenceFault):
        print(f"error: {loaded.message}", file=sys.stderr)
        return 3
    reference, reference_meta = loaded
    if not args.yes and not _confirm(config):
        return 0
    try:
        from threepio import Robot
    except ImportError as exc:
        print(f"error: threepio is unavailable ({exc}); run inside the neodroid venv", file=sys.stderr)
        return 2
    client, fault = _connect(Robot, config)
    if fault is not None:
        print(f"error: {fault[1]}", file=sys.stderr)
        return fault[0]
    with client:
        result = replay(reference, _metadata_seed(config, reference_meta), client)
    out = recording.save(Path(config.out), result.recording, result.metadata)
    print(json.dumps(_summary(result, out), indent=2, default=str))
    if result.abort_reason is not None:
        print(f"ABORTED: {result.abort_reason}", file=sys.stderr)
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
