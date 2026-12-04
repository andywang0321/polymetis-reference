"""Pure comparison statistics between a reference and a replacement run."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..recording import Recording, timing_stats
from .criteria import evaluate


@dataclass(frozen=True)
class CompareOptions:
    """Everything a comparison needs beyond the two recordings."""

    horizon: int = 100
    skip: int = 0
    criteria: Optional[Dict[str, Any]] = None
    law_checks: Optional[Dict[str, Any]] = None
    ref_meta: Dict[str, Any] = field(default_factory=dict)
    new_meta: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Comparison:
    """All comparison sections, ready for a report."""

    n_ticks: int
    horizon: int
    skip: int
    timing: Dict[str, Any]
    target: Dict[str, Any]
    divergence: Dict[str, Any]
    torque: Optional[Dict[str, Any]]
    law: Optional[Dict[str, Any]]
    ref_meta: Dict[str, Any]
    new_meta: Dict[str, Any]
    verdict: Dict[str, Any]
    relative: Dict[str, Any] = field(default_factory=dict)


def _per_joint_rms(diff: np.ndarray) -> List[float]:
    return np.sqrt(np.mean(np.square(diff), axis=0)).round(6).tolist()


def _rms(diff: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(diff))))


def _first_exceed(series: np.ndarray, threshold: float, start: int = 0) -> Optional[int]:
    index = np.nonzero(series > threshold)[0]
    return int(index[0]) + start if index.size else None


def target_section(ref: Recording, new: Recording, n: int, start: int = 0) -> Dict[str, Any]:
    diff = np.abs(ref.q_d[start:n] - new.q_d[start:n])
    return {
        "max_abs_rad": float(np.max(diff)),
        "median_abs_rad": float(np.median(diff)),
        "identical": bool(np.max(diff) < 1e-6),
    }


_THRESHOLDS = (0.005, 0.01, 0.02, 0.05, 0.1)
_CHECKPOINTS = (10, 25, 50, 100)


def _diff_metrics(
    diff: np.ndarray, start: int = 0, thresholds: Optional[Tuple[float, ...]] = _THRESHOLDS
) -> Dict[str, Any]:
    """Shared absolute-difference summary used by both divergence sections."""
    worst = np.max(diff, axis=1)
    metrics: Dict[str, Any] = {
        "overall_rms_rad": round(_rms(diff), 6),
        "max_rad": round(float(np.max(diff)), 6),
        "per_joint_rms_rad": _per_joint_rms(diff),
        "worst_joint": int(np.argmax(np.max(diff, axis=0))) + 1,
    }
    if thresholds:
        metrics["first_exceed_rad"] = {str(t): _first_exceed(worst, t, start) for t in thresholds}
    metrics["checkpoints_rad"] = {str(t): round(float(worst[min(t, len(worst) - 1)]), 6) for t in _CHECKPOINTS}
    return metrics


def divergence_section(ref: Recording, new: Recording, n: int, start: int = 0) -> Dict[str, Any]:
    return _diff_metrics(np.abs(ref.q[start:n] - new.q[start:n]), start)


def _trend(diff: np.ndarray) -> Dict[str, Any]:
    """Split the divergence into thirds; a growing last/first ratio is a red flag."""
    n = len(diff)
    third = n // 3
    if third < 1:
        return {"window_rms_rad": [], "last_over_first": None}
    windows = [diff[i * third : (i + 1) * third] for i in range(3)]
    rms = [round(_rms(window), 6) for window in windows]
    first, last = rms[0], rms[-1]
    return {"window_rms_rad": rms, "last_over_first": None if first == 0.0 else round(last / first, 3)}


def relative_divergence_section(ref: Recording, new: Recording, n: int, start: int = 0) -> Dict[str, Any]:
    """Divergence after subtracting each recording's own pose at ``start`` (diagnostic only)."""
    motion = ref.q[start:n] - ref.q[start]
    diff = motion - (new.q[start:n] - new.q[start])
    metrics = _diff_metrics(np.abs(diff), start, thresholds=None)
    motion_rms = _rms(motion)
    metrics.update(
        motion_rms_rad=round(motion_rms, 6),
        rms_fraction=None if motion_rms == 0.0 else round(metrics["overall_rms_rad"] / motion_rms, 4),
        max_fraction=None if motion_rms == 0.0 else round(metrics["max_rad"] / motion_rms, 4),
        trend=_trend(diff),
    )
    return metrics


def _pearson(a: np.ndarray, b: np.ndarray) -> List[float]:
    a = a - a.mean(axis=0, keepdims=True)
    b = b - b.mean(axis=0, keepdims=True)
    denominator = np.sqrt((a * a).sum(axis=0) * (b * b).sum(axis=0))
    with np.errstate(invalid="ignore", divide="ignore"):
        values = np.where(denominator > 0, (a * b).sum(axis=0) / denominator, np.nan)
    return np.nan_to_num(values, nan=0.0).round(4).tolist()


def torque_section(ref: Recording, new: Recording, n: int) -> Optional[Dict[str, Any]]:
    """Compare commanded torques; tick k used tick k-1's target, so shift."""
    if ref.tau_computed is None or new.tau_computed is None:
        return None
    a, b = ref.tau_computed[1:n], new.tau_computed[1:n]
    if a.size == 0 or b.size == 0:
        return None
    diff = b - a
    return {
        "per_joint_rms_nm": np.sqrt(np.mean(np.square(diff), axis=0)).round(4).tolist(),
        "per_joint_max_abs_nm": np.max(np.abs(diff), axis=0).round(4).tolist(),
        "overall_rms_nm": round(_rms(diff), 4),
        "per_joint_correlation": _pearson(a, b),
    }


def _start_tick(skip: int, n_ticks: int) -> int:
    return min(max(skip, 0), max(n_ticks - 1, 0))


def compare(ref: Recording, new: Recording, options: Optional[CompareOptions] = None) -> Comparison:
    """Build every section for a report; pure, no I/O."""
    opts = options if options is not None else CompareOptions()
    n = min(len(ref), len(new))
    start = _start_tick(opts.skip, n)  # the first tick the verdict is allowed to see
    window = min(n, max(1, opts.horizon))
    steady = {"reference": timing_stats(ref, start), "replacement": timing_stats(new, start)}
    comparison = Comparison(
        n_ticks=n,
        horizon=window,
        skip=start,
        timing={"reference": timing_stats(ref), "replacement": timing_stats(new), "steady": steady},
        target=target_section(ref, new, n, start),
        divergence=divergence_section(ref, new, n, start),
        relative=relative_divergence_section(ref, new, n, start),
        torque=torque_section(ref, new, window),
        law=opts.law_checks,
        ref_meta=opts.ref_meta,
        new_meta=opts.new_meta,
        verdict={},
    )
    return dataclasses.replace(comparison, verdict=evaluate(comparison, opts.criteria))
