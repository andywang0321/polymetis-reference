"""Pure comparison statistics between a reference and a replacement run."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..recording import Recording, timing_stats


@dataclass(frozen=True)
class Comparison:
    """All comparison sections, ready for a report."""

    n_ticks: int
    horizon: int
    timing: Dict[str, Any]
    target: Dict[str, Any]
    divergence: Dict[str, Any]
    torque: Optional[Dict[str, Any]]
    law: Optional[Dict[str, Any]]
    ref_meta: Dict[str, Any]
    new_meta: Dict[str, Any]


def _per_joint_rms(diff: np.ndarray) -> List[float]:
    return np.sqrt(np.mean(np.square(diff), axis=0)).round(6).tolist()


def _rms(diff: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(diff))))


def _first_exceed(series: np.ndarray, threshold: float) -> Optional[int]:
    index = np.nonzero(series > threshold)[0]
    return int(index[0]) if index.size else None


def target_section(ref: Recording, new: Recording, n: int) -> Dict[str, Any]:
    diff = np.abs(ref.q_d[:n] - new.q_d[:n])
    return {
        "max_abs_rad": float(np.max(diff)),
        "median_abs_rad": float(np.median(diff)),
        "identical": bool(np.max(diff) < 1e-6),
    }


def divergence_section(ref: Recording, new: Recording, n: int) -> Dict[str, Any]:
    diff = np.abs(ref.q[:n] - new.q[:n])
    worst = np.max(diff, axis=1)
    return {
        "overall_rms_rad": round(_rms(diff), 6),
        "max_rad": round(float(np.max(diff)), 6),
        "per_joint_rms_rad": _per_joint_rms(diff),
        "worst_joint": int(np.argmax(np.max(diff, axis=0))) + 1,
        "first_exceed_rad": {
            str(threshold): _first_exceed(worst, threshold) for threshold in (0.005, 0.01, 0.02, 0.05, 0.1)
        },
        "checkpoints_rad": {str(t): round(float(worst[min(t, n - 1)]), 6) for t in (10, 25, 50, 100)},
    }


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


def compare(
    ref: Recording,
    new: Recording,
    horizon: int,
    law_checks: Optional[Dict[str, Any]] = None,
    metas: Optional[Tuple[Dict[str, Any], Dict[str, Any]]] = None,
) -> Comparison:
    """Build every section for a report; pure, no I/O."""
    n = min(len(ref), len(new))
    window = min(n, max(1, horizon))
    ref_meta, new_meta = metas or ({}, {})
    return Comparison(
        n_ticks=n,
        horizon=window,
        timing={"reference": timing_stats(ref), "replacement": timing_stats(new)},
        target=target_section(ref, new, n),
        divergence=divergence_section(ref, new, n),
        torque=torque_section(ref, new, window),
        law=law_checks,
        ref_meta=ref_meta,
        new_meta=new_meta,
    )
