"""Replay a Polymetis reference recording on the neodroid station.

The driver is a thin CLI over the deterministic engine in
:mod:`polyref.neo_replay`; ``threepio`` is imported lazily by :func:`main`,
so the toolkit still imports without a client installed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Tuple, Union

import numpy as np

from . import droid, neo_replay, recording
from .neo_replay import ALIGN_TOLERANCE_RAD, MAX_ALIGN_TICKS

MODE = "replay-neodroid"
REFERENCE_KEYS = ("path", "sha256", "n_ticks", "mode", "created_at")


@dataclass(frozen=True)
class ReplayConfig:
    """Everything a replay needs before the station is connected.

    ``clock`` is the test seam: the engine never reads real time itself.
    """

    reference_path: Union[str, Path]
    out: Union[str, Path]
    host: str = "127.0.0.1"
    port: int = 9090
    rate_hz: float = droid.CONTROL_HZ
    timeout_s: float = 30.0
    notes: str = ""
    align: bool = True
    align_tolerance_rad: float = ALIGN_TOLERANCE_RAD
    max_align_ticks: int = MAX_ALIGN_TICKS
    max_start_error_rad: float = 0.01
    clock: Callable[[], int] = time.monotonic_ns


@dataclass(frozen=True)
class Alignment:
    """Start-pose preposition outcome; :meth:`as_metadata` makes it JSON-ready."""

    enabled: bool
    target_q: np.ndarray
    tolerance_rad: float
    max_ticks: int
    ticks_used: int = 0
    initial_error_rad: Optional[float] = None
    final_error_rad: Optional[float] = None

    def as_metadata(self) -> Dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "target_q": [round(float(value), 6) for value in self.target_q],
            "tolerance_rad": round(float(self.tolerance_rad), 6),
            "max_ticks": int(self.max_ticks),
            "ticks_used": int(self.ticks_used),
            "initial_error_rad": _rounded(self.initial_error_rad),
            "final_error_rad": _rounded(self.final_error_rad),
        }


@dataclass(frozen=True)
class ReplayResult:
    """A replay outcome: the (possibly partial) recording plus provenance."""

    recording: recording.Recording
    metadata: Dict[str, Any]
    completed: int
    planned: int
    abort_reason: Optional[str] = None


@dataclass(frozen=True)
class ReferenceFault:
    """The reference recording could not be loaded."""

    message: str


def _rounded(value: Optional[float]) -> Optional[float]:
    return None if value is None else round(float(value), 6)


def load_reference(path: Union[str, Path]) -> Union[Tuple[recording.Recording, Dict[str, Any]], ReferenceFault]:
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


def _with_outcome(
    meta: Dict[str, Any], reference: recording.Recording, config: ReplayConfig, outcome: neo_replay.RunOutcome
) -> Dict[str, Any]:
    """Seed metadata plus the M2.1 outcome fields, including the ``align`` block."""
    alignment = Alignment(
        config.align,
        np.asarray(reference.q[0], dtype=np.float64),
        config.align_tolerance_rad,
        config.max_align_ticks,
        outcome.ticks_used,
        outcome.initial_error_rad,
        outcome.final_error_rad,
    )
    meta = dict(meta)
    meta.update(
        n_ticks_planned=len(reference),
        n_ticks_completed=outcome.completed,
        aborted=outcome.abort is not None,
        abort_reason=outcome.abort,
        late_actions=outcome.late_actions,
        align=alignment.as_metadata(),
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        environment={"python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform()},
    )
    return meta


def replay(
    reference: recording.Recording,
    meta: Dict[str, Any],
    client: Any,
    config: ReplayConfig,
) -> ReplayResult:
    """Replay ``reference`` against ``client``; builds the metadata, saves nothing.

    ``meta`` is the driver metadata seed (mode, reference, station, rate_hz,
    notes); the M2.1 outcome fields are filled in here.  The client needs
    ``reset()``, ``step(action)`` and, optionally, a drained ``last_warnings``
    sequence.
    """
    outcome = neo_replay.run(reference, config, client)
    meta = _with_outcome(meta, reference, config, outcome)
    return ReplayResult(outcome.recording, meta, outcome.completed, len(reference), outcome.abort)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Replay a Polymetis reference stream on the neodroid station.")
    parser.add_argument("--ref", required=True, help="Reference recording (.npz; .json beside it optional).")
    parser.add_argument("--host", default="127.0.0.1", help="Station host.")
    parser.add_argument("--port", type=int, default=9090, help="Station port.")
    parser.add_argument("--out", required=True, help="Output prefix (writes <out>.npz + <out>.json).")
    parser.add_argument("--rate", type=float, default=droid.CONTROL_HZ, help="Client handshake rate [Hz].")
    parser.add_argument("--timeout", type=float, default=30.0, help="Client timeout [s].")
    parser.add_argument("--notes", default="", help="Free-form provenance stored in the metadata.")
    parser.add_argument(
        "--no-align",
        dest="align",
        action="store_false",
        help="Skip the start-pose preposition to reference.q[0] (legacy replay).",
    )
    parser.add_argument(
        "--align-tolerance",
        type=float,
        default=ALIGN_TOLERANCE_RAD,
        help=f"Start-pose alignment tolerance [rad] (default {ALIGN_TOLERANCE_RAD}).",
    )
    _start_pose_args(parser)
    parser.add_argument("--yes", action="store_true", help="Skip the safety confirmation (the replay moves the arm).")
    return parser


def _start_pose_args(parser: argparse.ArgumentParser) -> None:
    """The alignment and start-pose gate flags."""
    parser.add_argument(
        "--max-align-ticks",
        type=int,
        default=MAX_ALIGN_TICKS,
        help=f"Start-pose alignment tick budget (default {MAX_ALIGN_TICKS}).",
    )
    parser.add_argument(
        "--max-start-error",
        type=float,
        default=0.01,
        help="Abort when the post-reset pose is farther than this from reference.q[0] [rad].",
    )


def _config_from_args(args: argparse.Namespace) -> ReplayConfig:
    """The CLI arguments as an engine config (``ReplayConfig.clock`` stays default)."""
    return ReplayConfig(
        reference_path=args.ref,
        out=args.out,
        host=args.host,
        port=args.port,
        rate_hz=args.rate,
        timeout_s=args.timeout,
        notes=args.notes,
        align=args.align,
        align_tolerance_rad=args.align_tolerance,
        max_align_ticks=args.max_align_ticks,
        max_start_error_rad=getattr(args, "max_start_error", 0.01),
    )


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


def _valid_usage(args: argparse.Namespace) -> bool:
    """Reject nonsensical alignment options before touching the filesystem."""
    if args.align_tolerance > 0.0 and args.max_align_ticks >= 0 and getattr(args, "max_start_error", 0.01) > 0.0:
        return True
    print(
        "error: --align-tolerance and --max-start-error must be > 0, --max-align-ticks >= 0",
        file=sys.stderr,
    )
    return False


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point; returns 0 ok, 2 usage/config, 3 reference fault, 4 abort."""
    args = build_parser().parse_args(argv)
    if not _valid_usage(args):
        return 2
    config = _config_from_args(args)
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
    with client as robot:
        result = replay(reference, _metadata_seed(config, reference_meta), robot, config)
    out = recording.save(Path(config.out), result.recording, result.metadata)
    print(json.dumps(_summary(result, out), indent=2, default=str))
    if result.abort_reason is not None:
        print(f"ABORTED: {result.abort_reason}", file=sys.stderr)
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
