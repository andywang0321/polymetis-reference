"""Turn a CLI request into a prepared target stream.

``prepare_stream`` is where expected failures become values: a missing
episode file or a malformed action stream returns ``StreamFault`` instead of
raising.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Union

import numpy as np

from . import droid
from .replay import ActionStream, ReplayStream, StreamFault, load_action_stream, scaled
from .smooth import SmoothStream
from .streams import HoldStream, StepConfig, StepStream, TargetStream, step_tick_count

MODES = ("hold", "step", "smooth", "replay")


@dataclass(frozen=True)
class StreamRequest:
    """What the user asked for; no robot access, no clock."""

    mode: str
    duration_s: float = 20.0
    n_ticks: Optional[int] = None
    episode_path: Optional[str] = None
    replay_scale: float = 1.0
    step_amplitude_rad: float = 0.05
    step_hold_ticks: int = 8
    step_settle_ticks: int = 8
    smooth_amplitude_scale: float = 1.0
    smooth_frequency_scale: float = 1.0
    seed: int = 0


@dataclass(frozen=True)
class PreparedStream:
    """A stream factory plus what we know before touching the arm."""

    request: StreamRequest
    n_ticks: int
    action_stream: Optional[ActionStream] = None
    info: Dict[str, Any] = field(default_factory=dict)

    def build(self, base: np.ndarray) -> TargetStream:
        """Bind the stream to the arm's actual starting pose."""
        if self.request.mode == "replay":
            assert self.action_stream is not None
            return ReplayStream(self.action_stream, max_ticks=self.n_ticks)
        if self.request.mode == "step":
            return StepStream(base, _step_config(self.request))
        if self.request.mode == "smooth":
            return SmoothStream(
                base,
                duration_s=self.n_ticks / droid.CONTROL_HZ,
                seed=self.request.seed,
                amplitude_scale=self.request.smooth_amplitude_scale,
                frequency_scale=self.request.smooth_frequency_scale,
            )
        return HoldStream(self.n_ticks)


def _step_config(request: StreamRequest) -> StepConfig:
    return StepConfig(
        amplitude_rad=request.step_amplitude_rad,
        hold_ticks=request.step_hold_ticks,
        settle_ticks=request.step_settle_ticks,
    )


def _n_ticks(request: StreamRequest) -> int:
    if request.mode == "step":
        natural = step_tick_count(_step_config(request))
        return natural if request.n_ticks is None else min(int(request.n_ticks), natural)
    if request.n_ticks is not None:
        return int(request.n_ticks)
    return int(round(request.duration_s * droid.CONTROL_HZ))


def _prepare_replay(request: StreamRequest) -> Union[PreparedStream, StreamFault]:
    if request.episode_path is None:
        return StreamFault("replay mode requires --episode")
    loaded = load_action_stream(request.episode_path)
    if isinstance(loaded, StreamFault):
        return loaded
    stream = scaled(loaded, request.replay_scale)
    available = len(stream.joint_velocity)
    n_ticks = available if request.n_ticks is None else min(request.n_ticks, available)
    info = dict(stream.info, n_frames=available)
    return PreparedStream(request, n_ticks, stream, info)


def _positive(value: float) -> bool:
    return bool(np.isfinite(value)) and float(value) > 0.0


def _request_problem(request: StreamRequest) -> Optional[str]:
    """Reject nonsensical stream options before a session plan is printed."""
    if request.step_amplitude_rad <= 0.0:
        return "--step-amplitude must be > 0"
    if request.step_hold_ticks <= 0 or request.step_settle_ticks < 0:
        return "--step-hold-ticks must be > 0 and --step-settle-ticks >= 0"
    if not _positive(request.smooth_amplitude_scale):
        return "--smooth-amplitude-scale must be a positive finite number"
    if not _positive(request.smooth_frequency_scale):
        return "--smooth-frequency-scale must be a positive finite number"
    if not _positive(request.duration_s):
        return "--duration must be a positive finite number"
    if request.n_ticks is not None and request.n_ticks <= 0:
        return "--ticks must be > 0"
    return None


def prepare_stream(request: StreamRequest) -> Union[PreparedStream, StreamFault]:
    """Validate the request and load anything it needs, without a robot."""
    if request.mode not in MODES:
        return StreamFault(f"unknown mode {request.mode!r}; choose one of {MODES}")
    if request.mode == "replay":
        return _prepare_replay(request)
    problem = _request_problem(request)
    if problem is not None:
        return StreamFault(problem)
    n_ticks = _n_ticks(request)
    if n_ticks <= 0:
        return StreamFault("the requested session has no ticks")
    return PreparedStream(request, n_ticks, info=stream_info(request))


def stream_info(request: StreamRequest) -> Dict[str, Any]:
    """The stream configuration stored in metadata (no robot needed)."""
    info: Dict[str, Any] = {"mode": request.mode, "seed": request.seed}
    if request.mode == "step":
        info.update(
            step_amplitude_rad=request.step_amplitude_rad,
            step_hold_ticks=request.step_hold_ticks,
            step_settle_ticks=request.step_settle_ticks,
        )
    elif request.mode == "smooth":
        info.update(
            duration_s=request.duration_s,
            amplitude_scale=request.smooth_amplitude_scale,
            frequency_scale=request.smooth_frequency_scale,
        )
    return info


def describe(prepared: PreparedStream) -> str:
    """One line for the session plan."""
    request = prepared.request
    if request.mode == "replay":
        return f"replay {prepared.n_ticks} ticks from {request.episode_path} (scale {request.replay_scale:g})"
    if request.mode == "step":
        return (
            f"step responses at {request.step_amplitude_rad:g} rad, "
            f"{request.step_hold_ticks} ticks/hold, {request.step_settle_ticks} settle"
        )
    if request.mode == "smooth":
        return (
            f"smooth {prepared.n_ticks} ticks ({prepared.n_ticks / droid.CONTROL_HZ:.1f} s) "
            f"at {request.smooth_amplitude_scale:g}x amplitude and "
            f"{request.smooth_frequency_scale:g}x frequency"
        )
    return f"hold {prepared.n_ticks} ticks ({prepared.n_ticks / droid.CONTROL_HZ:.1f} s)"


def episode_info(prepared: PreparedStream) -> Dict[str, Any]:
    """Provenance to store in the recording metadata."""
    if prepared.action_stream is None:
        return {}
    velocity = prepared.action_stream.joint_velocity
    return dict(
        prepared.info,
        n_frames=int(len(velocity)),
        v_abs_max=float(np.max(np.abs(velocity))),
    )
