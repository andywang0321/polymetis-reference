"""``polyref``: record a Polymetis reference session.  The composition root.

This module is the only place that constructs a real arm, a real clock, and
the file writer.  Everything below it is testable without a robot.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np

from . import droid, law, recording
from .arm import ArmPort
from .clock import SystemClock
from .fake_arm import FakeArm
from .polymetis_arm import PolymetisArm
from .preflight import run_preflight
from .session import SafetyLimits, Session, SessionConfig, SessionOutcome
from .stream_factory import PreparedStream, StreamFault, StreamRequest, describe, episode_info, prepare_stream

TOOL_VERSION = "1.0.0"


def _session_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--mode", choices=("hold", "step", "smooth", "replay"), required=True)
    parser.add_argument("--rate", type=float, default=droid.CONTROL_HZ, help="Loop rate [Hz].")
    parser.add_argument("--out", default=None, help="Output prefix (writes <out>.npz + <out>.json).")


def _stream_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--duration", type=float, default=20.0, help="Duration for hold/smooth [s].")
    parser.add_argument("--ticks", type=int, default=None, help="Override the tick count.")
    parser.add_argument("--episode", default=None, help="Action stream for replay (.npz or DROID .h5).")
    parser.add_argument("--replay-scale", type=float, default=1.0, help="Scale replay velocities.")
    parser.add_argument("--step-amplitude", type=float, default=0.05, help="Step size [rad].")
    parser.add_argument("--step-hold-ticks", type=int, default=8, help="Ticks to hold each step phase.")
    parser.add_argument("--step-settle-ticks", type=int, default=8, help="Settle ticks before the first step.")
    parser.add_argument("--smooth-amplitude-scale", type=float, default=1.0, help="Smooth amplitude multiplier.")
    parser.add_argument("--smooth-frequency-scale", type=float, default=1.0, help="Smooth frequency multiplier.")
    parser.add_argument("--seed", type=int, default=0, help="Seed for --mode smooth.")


def _safety_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--no-reset", action="store_true", help="Start from the current pose.")
    parser.add_argument("--start-joints", default=None, help="JSON 7-array or a JSON file: the reset target.")
    parser.add_argument("--max-start-error", type=float, default=0.05, help="Abort above this start-pose error [rad].")
    parser.add_argument("--max-step", type=float, default=0.25, help="Abort above this target step [rad].")
    parser.add_argument("--joint-margin", type=float, default=0.05, help="Joint-limit abort margin [rad].")
    parser.add_argument("--z-floor", type=float, default=droid.DEFAULT_Z_FLOOR_M, help="Flange-z abort floor [m].")
    parser.add_argument("--no-z-check", action="store_true", help="Disable the flange-z guard.")
    parser.add_argument("--max-bad-commands", type=int, default=5, help="Abort after N failed command ticks.")


def _io_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--ip", default="localhost", help="Polymetis robot client IP.")
    parser.add_argument("--port", type=int, default=50051, help="Polymetis robot client port.")
    parser.add_argument("--fake", action="store_true", help="Use an in-memory arm (no robot, for smoke tests).")
    parser.add_argument("--notes", default="", help="Free-form note stored in the metadata.")
    parser.add_argument("--skip-preflight", action="store_true", help="Skip the read-only preflight (not advised).")
    parser.add_argument("--yes", action="store_true", help="Skip the interactive confirmation.")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan and exit.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Record a Polymetis reference session for the DROID controller A/B.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    _session_args(parser)
    _stream_args(parser)
    _safety_args(parser)
    _io_args(parser)
    return parser


def _request_from(args: argparse.Namespace) -> StreamRequest:
    return StreamRequest(
        mode=args.mode,
        duration_s=args.duration,
        n_ticks=args.ticks,
        episode_path=args.episode,
        replay_scale=args.replay_scale,
        step_amplitude_rad=args.step_amplitude,
        step_hold_ticks=args.step_hold_ticks,
        step_settle_ticks=args.step_settle_ticks,
        smooth_amplitude_scale=args.smooth_amplitude_scale,
        smooth_frequency_scale=args.smooth_frequency_scale,
        seed=args.seed,
    )


def _text_value(value: str) -> str:
    path = Path(value)
    return path.read_text() if path.is_file() else value


def parse_start_joints(value: Optional[str]) -> Union[np.ndarray, str]:
    """A JSON 7-array (inline or file) as a pose, or a problem string."""
    if value is None:
        return np.array(droid.RESET_JOINTS, dtype=np.float64)
    try:
        parsed = json.loads(_text_value(value))
    except (OSError, ValueError) as exc:
        return f"--start-joints could not be read as JSON: {exc}"
    if not isinstance(parsed, list) or len(parsed) != 7:
        return "--start-joints must be a JSON array of 7 numbers"
    try:
        pose = np.asarray(parsed, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        return f"--start-joints contains non-numbers: {exc}"
    if not bool(np.all(np.isfinite(pose))) or not droid.within_limits(pose, 0.0):
        return "--start-joints must be finite and inside the Panda joint limits"
    return pose


def _safety_from(args: argparse.Namespace) -> SafetyLimits:
    return SafetyLimits(
        max_step_rad=args.max_step,
        joint_margin_rad=args.joint_margin,
        z_floor_m=None if args.no_z_check else args.z_floor,
        max_bad_commands=args.max_bad_commands,
    )


def _default_out(mode: str) -> str:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return str(Path("reference_recordings") / f"poly_{mode}_{stamp}")


def _print_plan(args: argparse.Namespace, prepared: PreparedStream) -> None:
    print("=" * 78)
    print(" Polymetis reference session (DROID controller A/B)")
    print("=" * 78)
    print(f"  stream          : {describe(prepared)}")
    print(f"  robot client    : {'in-memory fake' if args.fake else f'{args.ip}:{args.port}'}")
    print(f"  reset to        : {'no' if args.no_reset else 'configured start pose'}")
    print(f"  start pose      : {np.round(args.start_pose, 4).tolist()}")
    print(f"  start-pose gate : {args.max_start_error:.3f} rad")
    print(f"  max target step : {args.max_step:.3f} rad")
    print(f"  flange z floor  : {'disabled' if args.no_z_check else f'{args.z_floor:.3f} m'}")
    if args.rate != droid.CONTROL_HZ:
        print(f"  WARNING         : rate {args.rate:g} Hz differs from DROID's {droid.CONTROL_HZ:g} Hz")
    print("-" * 78)
    print("  Before continuing: FCI active, e-stop in hand, workspace clear,")
    print("  no other FCI client running, Desk end-effector load set to the DROID payload.")
    print("=" * 78)


def _confirm() -> bool:
    return input("Type 'yes' to start the session: ").strip().lower() == "yes"


def _make_arm(args: argparse.Namespace) -> ArmPort:
    return FakeArm() if args.fake else PolymetisArm(args.ip, args.port)


def _metadata(args: argparse.Namespace, prepared: PreparedStream) -> dict:
    return {
        "tool": "polyref",
        "tool_version": TOOL_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mode": args.mode,
        "args": {key: value for key, value in vars(args).items()},
        "station": "droid-panda",
        "control_rate_hz": args.rate,
        "n_ticks_planned": prepared.n_ticks,
        "stream": dict(prepared.info),
        "episode": episode_info(prepared),
        "start": {
            "commanded": np.round(np.asarray(args.start_pose), 6).tolist(),
            "max_error_rad": args.max_start_error,
            "measured_q0": None,
            "error_rad": None,
        },
        "controller": law.controller_metadata(),
        "safety": asdict(_safety_from(args)),
        "environment": {
            "hostname": socket.gethostname(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "cwd": os.getcwd(),
        },
        "notes": args.notes,
        "alignment_note": (
            "torques are sampled at the start of each tick, so tick k's torque "
            "reflects tick k-1's target; the comparator applies that shift"
        ),
    }


def _save(args: argparse.Namespace, prepared: PreparedStream, outcome: SessionOutcome) -> Path:
    metadata = _metadata(args, prepared)
    start = metadata["start"]
    if outcome.initial_q is not None:
        start["measured_q0"] = np.round(outcome.initial_q, 6).tolist()
        start["error_rad"] = None if outcome.start_error_rad is None else round(outcome.start_error_rad, 6)
    metadata.update(
        aborted=outcome.abort_reason is not None,
        abort_reason=outcome.abort_reason,
        completed_ticks=outcome.completed,
        overruns=outcome.overruns,
        warnings=list(outcome.warnings),
    )
    out = args.out or _default_out(args.mode)
    if outcome.completed == 0:
        json_path = Path(out).with_suffix(".json")
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(metadata, indent=2, sort_keys=True, default=str))
        print(f"No ticks recorded. Wrote {json_path}.")
        return json_path
    npz_path = recording.save(Path(out), outcome.recording, metadata)
    print(f"Saved {outcome.completed} ticks -> {npz_path}")
    print(json.dumps(recording.summary(outcome.recording, metadata), indent=2, default=str))
    return npz_path


def _record(args: argparse.Namespace, prepared: PreparedStream, arm: ArmPort) -> SessionOutcome:
    config = SessionConfig(
        rate_hz=args.rate,
        n_ticks=prepared.n_ticks,
        reset_to_start=not args.no_reset,
        safety=_safety_from(args),
        start_joints=np.asarray(args.start_pose, dtype=np.float64),
        max_start_error_rad=args.max_start_error,
    )
    session = Session(arm, SystemClock(), prepared.build, config)
    return session.run()


def _run(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    start = parse_start_joints(args.start_joints)
    if isinstance(start, str):
        print(f"error: {start}", file=sys.stderr)
        return 2
    args.start_pose = start
    prepared = prepare_stream(_request_from(args))
    if isinstance(prepared, StreamFault):
        print(f"error: {prepared.message}", file=sys.stderr)
        return 3
    _print_plan(args, prepared)
    if args.dry_run:
        print("Dry run: nothing was sent to the robot.")
        return 0
    if not args.yes and not _confirm():
        print("Aborted.")
        return 0
    arm = _make_arm(args)
    fault = arm.connect()
    if fault is not None:
        print(f"error: {fault.message}", file=sys.stderr)
        return 3
    if not args.fake and not args.skip_preflight:
        report = run_preflight(arm)
        print(report.render())
        if not report.ok:
            print("Refusing to record until the preflight passes (or pass --skip-preflight).", file=sys.stderr)
            return 3
    outcome = _record(args, prepared, arm)
    _save(args, prepared, outcome)
    if outcome.abort_reason is not None:
        print(f"ABORTED: {outcome.abort_reason}", file=sys.stderr)
        return 2
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point."""
    return _run(argv)


if __name__ == "__main__":
    raise SystemExit(main())
