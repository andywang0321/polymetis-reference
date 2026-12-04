"""The deterministic replay engine behind :mod:`polyref.neo_record`.

The engine takes an injected client and an injected clock (via the settings
object, which only needs ``align``, ``align_tolerance_rad``,
``max_align_ticks`` and ``clock``), so it needs no station, socket or real
time.  Expected failures -- client exceptions, bad observations, station
warnings, a start pose that cannot be reached -- come back as abort strings in
:class:`RunOutcome`, never as exceptions: whatever rows were recorded are
still returned.

M2.1 (frozen in ``neodroid/docs/m2.md``) replays the reference phase-correctly:
row ``k`` is the state *before* action ``k``, action ``k`` (including 0) is
sent right after row ``k``, and ``q_d[k]`` is reconstructed from that same
tick's observation.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from . import droid, recording
from .recording import Recording

Q_KEY, DQ_KEY = "observation/joint_position", "observation/joint_velocity"
TICK_KEY, STATE_KEY = "neodroid/tick", "neodroid/t_capture_ns"
LATE_ACTION = "late_action"
ALIGN_TOLERANCE_RAD = 0.005
MAX_ALIGN_TICKS = 60
TRACK_TARGET = "track-target"
VELOCITY_ACTION = "velocity-action"


@dataclass(frozen=True)
class RunOutcome:
    """What the engine produced: the (possibly partial) recording plus diagnosis."""

    recording: Recording
    completed: int
    late_actions: int
    abort: Optional[str]
    ticks_used: int = 0
    initial_error_rad: Optional[float] = None
    final_error_rad: Optional[float] = None


def target_tracking_metadata(reference: Recording, outcome: RunOutcome) -> Dict[str, Any]:
    """Compare reconstructed targets with the reference absolute targets."""
    n = min(len(reference), len(outcome.recording))
    if n == 0:
        return {"enabled": True, "max_target_error_rad": None}
    error = float(np.max(np.abs(outcome.recording.q_d[:n] - reference.q_d[:n])))
    return {"enabled": True, "max_target_error_rad": round(error, 6)}


@dataclass
class _State:
    """The observation the next row is recorded from."""

    tick: int
    q: np.ndarray
    dq: np.ndarray
    t_state_ns: int


def _error(q: np.ndarray, target: np.ndarray) -> float:
    return droid.joint_step_rad(q, target)


def _gripper(reference: Recording, tick: int) -> float:
    """The commanded gripper value: finite reference value, else open (0.0)."""
    if reference.gripper is None:
        return 0.0
    value = float(reference.gripper[tick])
    return value if math.isfinite(value) else 0.0


def _observation(raw: object, expected_tick: int) -> Union[Tuple[int, np.ndarray, np.ndarray, int], str]:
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
    return tick, q, dq, t_state_ns


def _drain_warnings(client: Any, context: str) -> Tuple[int, Optional[str]]:
    """Count this exchange's late action and name the first fatal warning.

    One late action can arrive twice (a status message plus the observation's
    warnings), so at most one is counted per exchange.
    """
    codes = set(getattr(client, "last_warnings", ()) or ())
    fatal = sorted(codes - {LATE_ACTION})
    if fatal:
        return 0, f"{context}: station warning: {fatal[0]}"
    return 1 if LATE_ACTION in codes else 0, None


def _align(
    reference: Recording, settings: Any, client: Any, state: _State, late_actions: int
) -> Tuple[Optional[str], int, int, float]:
    """Preposition to ``reference.q[0]``; returns ``(abort, late_actions, ticks, error)``."""
    target = np.asarray(reference.q[0], dtype=np.float64)
    error = _error(state.q, target)
    ticks = 0
    while ticks < settings.max_align_ticks and error > settings.align_tolerance_rad:
        velocity = np.clip((target - state.q) / droid.ACTION_SCALE, -1.0, 1.0)
        try:
            raw = client.step([float(value) for value in velocity] + [_gripper(reference, 0)])
        except Exception as exc:
            return f"align tick {ticks}: client failed: {type(exc).__name__}: {exc}", late_actions, ticks, error
        late, fatal = _drain_warnings(client, f"align tick {ticks}")
        if fatal is not None:
            return fatal, late_actions, ticks, error
        late_actions += late
        observation = _observation(raw, state.tick + 1)
        if isinstance(observation, str):
            return f"align tick {ticks}: {observation}", late_actions, ticks, error
        state.tick, state.q, state.dq, state.t_state_ns = observation
        ticks += 1
        error = _error(state.q, target)
    if error > settings.align_tolerance_rad:
        return (
            f"align failed: error {error:.6f} rad > tolerance {settings.align_tolerance_rad:.6f} rad "
            f"after {ticks} ticks",
            late_actions,
            ticks,
            error,
        )
    return None, late_actions, ticks, error


def _velocity_for_tick(reference: Recording, tick: int, q_measured: np.ndarray, track_target: bool) -> np.ndarray:
    """The action to send: the reference action, or a correction toward its absolute target."""
    if not track_target:
        return np.asarray(reference.v_action[tick], dtype=np.float64)
    target = np.asarray(reference.q_d[tick], dtype=np.float64)
    correction = (target - np.asarray(q_measured, dtype=np.float64)) / droid.ACTION_SCALE
    return np.clip(correction, -1.0, 1.0)


def _row(
    reference: Recording,
    tick: int,
    state: _State,
    velocity: np.ndarray,
    q_d: np.ndarray,
    t_start: int,
    t_end: int,
) -> Dict[str, Any]:
    """One recording row: the state before action ``tick`` plus that action's send window."""
    return {
        "tick": tick,
        "phase": str(reference.phase[tick]),
        "v_action": np.array(velocity, copy=True),
        "q": np.array(state.q, copy=True),
        "dq": np.array(state.dq, copy=True),
        "q_d": q_d,
        "gripper": _gripper(reference, tick),
        "t_state_ns": state.t_state_ns,
        "t_send_start_ns": t_start,
        "t_send_end_ns": t_end,
    }


def _record(
    reference: Recording, settings: Any, client: Any, state: _State, recorder: _Recorder, late_actions: int
) -> Tuple[Optional[str], int]:
    """Send every reference action after recording its before-state; returns ``(abort, late_actions)``."""
    clock = settings.clock
    for tick in range(len(reference)):
        velocity = _velocity_for_tick(reference, tick, state.q, settings.track_target)
        q_d = state.q + droid.ACTION_SCALE * droid.normalize_velocity(velocity)
        action = [float(value) for value in velocity] + [_gripper(reference, tick)]
        t_start = clock()
        try:
            raw = client.step(action)
        except Exception as exc:
            return f"tick {tick}: client failed: {type(exc).__name__}: {exc}", late_actions
        t_end = clock()
        recorder.rows.append(_row(reference, tick, state, velocity, q_d, t_start, t_end))
        late, fatal = _drain_warnings(client, f"tick {tick}")
        if fatal is not None:
            return fatal, late_actions
        late_actions += late
        observation = _observation(raw, state.tick + 1)
        if isinstance(observation, str):
            return f"tick {tick}: {observation}", late_actions
        state.tick, state.q, state.dq, state.t_state_ns = observation
    return None, late_actions


def _start_pose_problem(settings: Any, final: float) -> Optional[str]:
    if final <= settings.max_start_error_rad:
        return None
    return (
        f"start pose error {final:.6f} rad > {settings.max_start_error_rad:.6f} rad; "
        "restart the station with `--reset-joints <reference.q[0]>` and pass --no-align"
    )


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


def run(reference: Recording, settings: Any, client: Any) -> RunOutcome:
    """Reset, align, then replay; every failure comes back as an abort string."""
    target = np.asarray(reference.q[0], dtype=np.float64)
    empty = _Recorder().finish()
    try:
        raw = client.reset()
    except Exception as exc:
        return RunOutcome(empty, 0, 0, f"reset: client failed: {type(exc).__name__}: {exc}")
    observation = _observation(raw, 0)
    if isinstance(observation, str):
        return RunOutcome(empty, 0, 0, f"reset: {observation}")
    _late, fatal = _drain_warnings(client, "reset")
    if fatal is not None:
        return RunOutcome(empty, 0, 0, fatal)
    state = _State(*observation)
    initial = _error(state.q, target)
    ticks_used, final = 0, initial
    late_actions = 0
    if settings.align:
        abort, late_actions, ticks_used, final = _align(reference, settings, client, state, late_actions)
        if abort is not None:
            return RunOutcome(empty, 0, late_actions, abort, ticks_used, initial, final)
    problem = _start_pose_problem(settings, final)
    if problem is not None:
        return RunOutcome(empty, 0, late_actions, problem, ticks_used, initial, final)
    recorder = _Recorder()
    abort, late_actions = _record(reference, settings, client, state, recorder, late_actions)
    return RunOutcome(recorder.finish(), len(recorder.rows), late_actions, abort, ticks_used, initial, final)
