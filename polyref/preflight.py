"""Preflight checks: fail before touching the arm, not during a rollout.

``polyref-preflight`` connects to the Polymetis robot client and checks the
things that most often turn a hardware session into a debugging session:
the controller gains, the loop rate, the robot error state, the joint
ranges, and whether a stale policy is already running.

The check is read-only.  It never moves the arm and never starts a policy.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

from . import droid
from .arm import ArmFault, ArmMetadata, ArmPort
from .polymetis_arm import PolymetisArm


@dataclass(frozen=True)
class Check:
    """One named pass/fail result."""

    name: str
    ok: bool
    detail: str


@dataclass(frozen=True)
class PreflightReport:
    """All checks, plus the metadata the client served."""

    checks: Tuple[Check, ...]
    metadata: Optional[ArmMetadata]
    state_q: Optional[np.ndarray] = None

    @property
    def ok(self) -> bool:
        return all(check.ok for check in self.checks)

    def failures(self) -> Tuple[Check, ...]:
        return tuple(check for check in self.checks if not check.ok)

    def render(self) -> str:
        lines = ["neodroid reference preflight", ""]
        for check in self.checks:
            lines.append(f"  [{'PASS' if check.ok else 'FAIL'}] {check.name}: {check.detail}")
        lines.append("")
        lines.append("PASS" if self.ok else "FAIL")
        return "\n".join(lines)


def _gain_check(metadata: Optional[ArmMetadata]) -> Check:
    if metadata is None:
        return Check("controller gains", False, "robot client served no metadata")
    expected = (
        ("Kq", droid.KQ, metadata.kq),
        ("Kqd", droid.KQD, metadata.kqd),
        ("Kx", np.diag(droid.KX), metadata.kx),
        ("Kxd", np.diag(droid.KXD), metadata.kxd),
    )
    for name, want, got in expected:
        got_array = np.asarray(got, dtype=float)
        want_array = np.asarray(want, dtype=float)
        if got_array.shape != want_array.shape or not np.allclose(got_array, want_array, atol=1e-6):
            return Check("controller gains", False, f"{name}={got} != DROID {want_array.tolist()}")
    return Check("controller gains", True, "Kq/Kqd/Kx/Kxd match DROID's config")


def _hz_check(metadata: Optional[ArmMetadata]) -> Check:
    if metadata is None:
        return Check("control rate", False, "no metadata")
    ok = abs(metadata.hz - 1000.0) < 1e-6
    return Check("control rate", ok, f"metadata hz={metadata.hz:g}")


def _state_check(arm: ArmPort) -> Tuple[Check, Optional[np.ndarray]]:
    sample = arm.read()
    if isinstance(sample, ArmFault):
        return Check("robot state", False, sample.message), None
    if sample.error_code != 0:
        return Check("robot state", False, f"error_code={sample.error_code}; clear the reflex"), None
    return Check("robot state", True, "state readable, error_code=0"), sample.q


def _range_check(q: Optional[np.ndarray]) -> Check:
    if q is None:
        return Check("joint range", False, "no state")
    if not droid.within_limits(q, 0.05):
        return Check("joint range", False, f"q={np.round(q, 3).tolist()} is at a joint limit")
    return Check("joint range", True, "all joints inside the hardware range")


def _idle_check(arm: ArmPort) -> Check:
    running = arm.policy_running()
    if running is None:
        return Check("controller idle", False, "could not query the running policy")
    if running:
        return Check("controller idle", False, "a policy is already running; stop it first")
    return Check("controller idle", True, "no policy running")


def _reset_check(q: Optional[np.ndarray]) -> Check:
    if q is None:
        return Check("reset distance", False, "no state")
    distance = droid.reset_distance_rad(q)
    return Check("reset distance", True, f"{distance:.2f} rad from the DROID reset pose")


def run_preflight(arm: ArmPort) -> PreflightReport:
    """Run every check; read-only."""
    metadata = arm.metadata()
    state_check, q = _state_check(arm)
    checks = (
        _gain_check(metadata),
        _hz_check(metadata),
        state_check,
        _range_check(q),
        _idle_check(arm),
        _reset_check(q),
    )
    return PreflightReport(checks, metadata, q)


def _env_report() -> str:
    import platform

    lines = [f"python {platform.python_version()}", f"numpy {np.__version__}"]
    for module_name in ("torch", "polymetis"):
        try:
            module = __import__(module_name)
            lines.append(f"{module_name} {getattr(module, '__version__', 'unknown')}")
        except Exception as exc:
            lines.append(f"{module_name} MISSING ({exc})")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Check the Polymetis reference session before touching the arm.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--ip", default="localhost", help="Polymetis robot client IP.")
    parser.add_argument("--port", type=int, default=50051, help="Polymetis robot client port.")
    parser.add_argument("--env", action="store_true", help="Print the Python/torch/polymetis versions.")
    parser.add_argument("--json", action="store_true", help="Print the report as JSON.")
    return parser


def entry(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.env:
        print(_env_report())
        return 0
    arm = PolymetisArm(args.ip, args.port)
    fault = arm.connect()
    if fault is not None:
        print(f"FAIL: {fault.message}", file=sys.stderr)
        return 2
    report = run_preflight(arm)
    print(
        json.dumps({"ok": report.ok, "checks": [c.__dict__ for c in report.checks]}, indent=2)
        if args.json
        else report.render()
    )
    return 0 if report.ok else 2


if __name__ == "__main__":
    raise SystemExit(entry())
