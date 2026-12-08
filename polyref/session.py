"""The 15 Hz recording session: reset, start the controller, tick, stop.

The loop owns no global state.  It takes an ``ArmPort``, a ``Clock``, a
stream factory bound to the arm's post-reset pose, and a config.  Expected
failures come back in ``SessionOutcome.abort_reason``; the recording is still
returned so a partial session is never lost.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import numpy as np

from . import droid
from .arm import ArmFault, ArmPort, JointSample
from .clock import Clock
from .recording import Recording
from .streams import Target, TargetStream


@dataclass(frozen=True)
class SafetyLimits:
    """Abort thresholds for a human-supervised session."""

    max_step_rad: float = 0.25
    joint_margin_rad: float = 0.05
    z_floor_m: Optional[float] = droid.DEFAULT_Z_FLOOR_M
    max_bad_commands: int = 5


@dataclass(frozen=True)
class SessionConfig:
    """Everything the session needs before the arm's pose is known."""

    rate_hz: float = droid.CONTROL_HZ
    n_ticks: int = 0
    reset_to_start: bool = True
    safety: SafetyLimits = field(default_factory=SafetyLimits)
    start_joints: Optional[np.ndarray] = None
    max_start_error_rad: float = 0.05


@dataclass(frozen=True)
class TickRecord:
    """One tick, exactly as appended to the recording."""

    tick: int
    target: Target
    sample: JointSample
    t_send_start_ns: int
    t_send_end_ns: int
    gripper_cmd: Optional[float] = None


@dataclass(frozen=True)
class SessionOutcome:
    """What happened, including a partial recording on abort."""

    recording: Recording
    completed: int
    abort_reason: Optional[str]
    warnings: Tuple[str, ...]
    overruns: int
    initial_q: Optional[np.ndarray] = None
    start_error_rad: Optional[float] = None


class RecordingBuilder:
    """Fixed-size buffer that becomes a ``Recording`` (truncated on abort)."""

    def __init__(self, n_ticks: int) -> None:
        n = int(n_ticks)
        self._completed = 0
        self.tick = np.zeros(n, dtype=np.int64)
        self.phase = np.empty(n, dtype="<U32")
        self.t_loop_ns = np.zeros(n, dtype=np.int64)
        self.q = np.full((n, 7), np.nan)
        self.dq = np.full((n, 7), np.nan)
        self.q_d = np.full((n, 7), np.nan)
        self.v_action = np.full((n, 7), np.nan)
        self.t_state_ns = np.zeros(n, dtype=np.int64)
        self.t_send_start_ns = np.zeros(n, dtype=np.int64)
        self.t_send_end_ns = np.zeros(n, dtype=np.int64)
        self.tau_computed = np.full((n, 7), np.nan)
        self.tau_safened = np.full((n, 7), np.nan)
        self.tau_measured = np.full((n, 7), np.nan)
        self.tau_external = np.full((n, 7), np.nan)
        self.latency_ms = np.zeros(n)
        self.command_ok = np.ones(n, dtype=bool)
        self.error_code = np.zeros(n, dtype=np.int32)
        self.gripper = np.full(n, np.nan)

    @property
    def completed(self) -> int:
        return self._completed

    def append(self, record: TickRecord) -> None:
        index = self._completed
        self.tick[index] = record.tick
        self.phase[index] = record.target.phase
        self.t_loop_ns[index] = record.t_send_start_ns
        self.q[index] = record.sample.q
        self.dq[index] = record.sample.dq
        self.q_d[index] = record.target.q_d
        self.v_action[index] = record.target.v_equiv
        self._append_sample(index, record)
        self._completed += 1

    def _append_sample(self, index: int, record: TickRecord) -> None:
        sample = record.sample
        self.t_state_ns[index] = sample.t_state_ns
        self.t_send_start_ns[index] = record.t_send_start_ns
        self.t_send_end_ns[index] = record.t_send_end_ns
        self.latency_ms[index] = sample.latency_ms
        self.command_ok[index] = sample.command_ok
        self.error_code[index] = sample.error_code
        self.tau_computed[index] = sample.tau_computed
        self.tau_safened[index] = sample.tau_safened
        self.tau_measured[index] = sample.tau_measured
        self.tau_external[index] = sample.tau_external
        if record.gripper_cmd is not None:
            self.gripper[index] = record.gripper_cmd

    def finish(self) -> Recording:
        n = self._completed
        return Recording(
            tick=self.tick[:n],
            phase=self.phase[:n],
            t_loop_ns=self.t_loop_ns[:n],
            q=self.q[:n],
            dq=self.dq[:n],
            q_d=self.q_d[:n],
            v_action=self.v_action[:n],
            t_state_ns=self.t_state_ns[:n],
            t_send_start_ns=self.t_send_start_ns[:n],
            t_send_end_ns=self.t_send_end_ns[:n],
            tau_computed=self.tau_computed[:n],
            tau_safened=self.tau_safened[:n],
            tau_measured=self.tau_measured[:n],
            tau_external=self.tau_external[:n],
            latency_ms=self.latency_ms[:n],
            command_ok=self.command_ok[:n],
            error_code=self.error_code[:n],
            gripper=self.gripper[:n],
        )


def _state_problem(sample: JointSample, bad_streak: int, max_bad: int) -> Tuple[int, Optional[str]]:
    if sample.error_code != 0:
        return bad_streak, f"robot error_code={sample.error_code} (clear the reflex / user-stop first)"
    if sample.command_ok:
        return 0, None
    streak = bad_streak + 1
    if streak >= max_bad:
        return streak, f"{streak} consecutive failed command packets"
    return streak, None


def _target_problem(
    sample: JointSample,
    target: Target,
    safety: SafetyLimits,
    ee: Optional[Tuple[np.ndarray, np.ndarray]],
) -> Optional[str]:
    step = droid.joint_step_rad(sample.q, target.q_d)
    if step > safety.max_step_rad:
        return f"target step {step:.3f} rad > {safety.max_step_rad:.3f} rad"
    for label, q in (("measured q", sample.q), ("target q_d", target.q_d)):
        if not droid.within_limits(q, safety.joint_margin_rad):
            return f"{label} outside the joint-limit margin"
    if safety.z_floor_m is None or ee is None:
        return None
    for label, position in zip(("measured", "target"), ee):
        if position[2] < safety.z_floor_m:
            return f"{label} flange z={position[2]:.3f} m below floor {safety.z_floor_m:.3f} m"
    return None


class Session:
    """Runs one 15 Hz recording session against an ``ArmPort``."""

    def __init__(
        self,
        arm: ArmPort,
        clock: Clock,
        factory: Callable[[np.ndarray], TargetStream],
        config: SessionConfig,
    ) -> None:
        self._arm = arm
        self._clock = clock
        self._factory = factory
        self._config = config
        self._stream: Optional[TargetStream] = None
        self._t0_ns = 0
        self._bad_streak = 0
        self._overruns = 0
        self._fk_disabled = False
        self._warnings: List[str] = []
        self._initial_q: Optional[np.ndarray] = None
        self._start_error: Optional[float] = None

    def run(self) -> SessionOutcome:
        builder = RecordingBuilder(self._config.n_ticks)
        self._initial_q, self._start_error = None, None
        reason = self._prepare()
        if reason is None:
            reason = self._loop(builder)
        self._arm.stop()
        return SessionOutcome(
            builder.finish(),
            builder.completed,
            reason,
            tuple(self._warnings),
            self._overruns,
            self._initial_q,
            self._start_error,
        )

    def _prepare(self) -> Optional[str]:
        self._arm.stop()
        target = droid.RESET_JOINTS if self._config.start_joints is None else self._config.start_joints
        if self._config.reset_to_start:
            fault = self._arm.reset_to(target)
            if fault is not None:
                return f"reset failed: {fault.message}"
        sample = self._arm.read()
        if isinstance(sample, ArmFault):
            return f"state read before the controller start failed: {sample.message}"
        self._initial_q = np.array(sample.q, dtype=np.float64, copy=True)
        self._start_error = droid.joint_step_rad(sample.q, target)
        if self._config.reset_to_start and self._start_error > self._config.max_start_error_rad:
            return f"start pose error {self._start_error:.6f} rad > {self._config.max_start_error_rad:.6f} rad"
        self._stream = self._factory(sample.q)
        fault = self._arm.start_impedance()
        if fault is not None:
            return f"could not start the impedance controller: {fault.message}"
        self._t0_ns = self._clock.now_ns()
        return None

    def _loop(self, builder: RecordingBuilder) -> Optional[str]:
        period_ns = int(round(1e9 / self._config.rate_hz))
        for tick in range(self._config.n_ticks):
            reason = self._tick(builder, tick)
            if reason is not None:
                return reason
            self._pace(self._t0_ns + tick * period_ns, period_ns, tick)
        return None

    def _tick(self, builder: RecordingBuilder, tick: int) -> Optional[str]:
        sample = self._arm.read()
        if isinstance(sample, ArmFault):
            return f"state read failed at tick {tick}: {sample.message}"
        self._bad_streak, problem = _state_problem(sample, self._bad_streak, self._config.safety.max_bad_commands)
        if problem is not None:
            return problem
        stream = self._stream
        if stream is None:
            return "target stream is not initialized"
        target = stream.target(tick, sample.q)
        problem = _target_problem(sample, target, self._config.safety, self._end_effectors(sample, target))
        if problem is not None:
            return f"{problem} at tick {tick}"
        send_start = self._clock.now_ns()
        fault = self._arm.send_target(target.q_d)
        send_end = self._clock.now_ns()
        if fault is not None:
            return f"target update failed at tick {tick}: {fault.message}"
        builder.append(TickRecord(tick, target, sample, send_start, send_end))
        return None

    def _end_effectors(self, sample: JointSample, target: Target) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        if self._config.safety.z_floor_m is None or self._fk_disabled:
            return None
        measured = self._arm.ee_position(sample.q)
        commanded = self._arm.ee_position(target.q_d)
        if measured is None or commanded is None:
            if not self._fk_disabled:
                self._fk_disabled = True
                self._warnings.append("FK unavailable; z-floor guard disabled")
            return None
        return measured, commanded

    def _pace(self, deadline_ns: int, period_ns: int, tick: int) -> None:
        now = self._clock.now_ns()
        remaining = deadline_ns - now
        if remaining >= 0:
            self._clock.sleep_ns(remaining)
            return
        self._overruns += 1
        if now - deadline_ns > 5 * period_ns:
            self._t0_ns = now - (tick + 1) * period_ns
            self._warnings.append(f"resynchronised at tick {tick} (behind > 5 periods)")
