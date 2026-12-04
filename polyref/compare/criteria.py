"""M2 criteria: frozen defaults, JSON overrides, and the pass/fail verdict.

A bad override is a value, not an exception: :func:`load_criteria` returns the
problems so the CLI can report them and exit before writing a report.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union

if TYPE_CHECKING:
    from .stats import Comparison

TARGET_RATE_HZ = 15.0

DEFAULT_CRITERIA: Dict[str, Any] = {
    "max_abs_q_rad": 0.02,
    "rms_q_rad": 0.005,
    "max_abs_qd_rad": 0.02,
    "rate_tolerance_hz": 0.2,
    "max_late_actions": 0,
    "require_no_abort": True,
}


def _override_problem(key: str, value: Any) -> Optional[str]:
    if key not in DEFAULT_CRITERIA:
        return f"unknown criteria key '{key}'"
    if key == "require_no_abort":
        return None if isinstance(value, bool) else f"criteria '{key}' must be a boolean"
    if key == "max_late_actions":
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            return f"criteria '{key}' must be a non-negative integer"
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return f"criteria '{key}' must be a number"
    if not math.isfinite(float(value)) or float(value) <= 0:
        return f"criteria '{key}' must be a positive finite number"
    return None


def load_criteria(path: Optional[Union[str, Path]] = None) -> Tuple[Dict[str, Any], List[str]]:
    """Default criteria merged with a JSON override; problems are returned, never raised."""
    criteria = dict(DEFAULT_CRITERIA)
    if path is None:
        return criteria, []
    try:
        raw = json.loads(Path(path).read_text())
    except (OSError, ValueError) as exc:
        return criteria, [f"could not load criteria {path}: {exc}"]
    if not isinstance(raw, dict):
        return criteria, [f"criteria {path} must contain a JSON object"]
    problems = []
    for key, value in raw.items():
        problem = _override_problem(key, value)
        if problem is not None:
            problems.append(problem)
        else:
            criteria[key] = value
    return criteria, problems


def _at_most(value: Any, limit: float) -> Dict[str, Any]:
    number = float(value)
    return {"ok": number <= limit, "value": round(number, 6), "threshold": limit}


def _rate_error(timing: Dict[str, Any], tolerance: float) -> Dict[str, Any]:
    steady = timing.get("steady", {})
    error = max(
        abs(float(steady.get(side, {}).get("rate_hz", 0.0)) - TARGET_RATE_HZ) for side in ("reference", "replacement")
    )
    return {"ok": error <= tolerance, "value": round(error, 6), "threshold": tolerance}


def _late_actions(metadata: Dict[str, Any], limit: int) -> Dict[str, Any]:
    try:
        count = int(metadata.get("late_actions", 0) or 0)
    except (TypeError, ValueError):
        count = -1
    return {"ok": 0 <= count <= limit, "value": count, "threshold": limit}


def _no_abort(ref_meta: Dict[str, Any], new_meta: Dict[str, Any], required: bool) -> Dict[str, Any]:
    completed = not (bool(ref_meta.get("aborted")) or bool(new_meta.get("aborted")))
    return {"ok": completed or not required, "value": completed, "threshold": required}


def evaluate(comparison: Comparison, criteria: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Score a comparison against the criteria; pure and JSON-serialisable."""
    limits = dict(DEFAULT_CRITERIA)
    limits.update(criteria or {})
    checks = {
        "max_abs_q_rad": _at_most(comparison.divergence["max_rad"], limits["max_abs_q_rad"]),
        "rms_q_rad": _at_most(comparison.divergence["overall_rms_rad"], limits["rms_q_rad"]),
        "max_abs_qd_rad": _at_most(comparison.target["max_abs_rad"], limits["max_abs_qd_rad"]),
        "rate_tolerance_hz": _rate_error(comparison.timing, limits["rate_tolerance_hz"]),
        "max_late_actions": _late_actions(comparison.new_meta, limits["max_late_actions"]),
        "require_no_abort": _no_abort(comparison.ref_meta, comparison.new_meta, limits["require_no_abort"]),
    }
    return {"pass": all(check["ok"] for check in checks.values()), "checks": checks, "thresholds": limits}
