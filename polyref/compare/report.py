"""Render a ``Comparison`` as Markdown, JSON, and (optionally) plots."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any, Dict, List

from ..recording import Recording
from .stats import Comparison


def _header(comparison: Comparison) -> List[str]:
    ref, new = comparison.ref_meta, comparison.new_meta
    return [
        "# neodroid A/B report",
        "",
        f"- reference: `{ref.get('source_path', 'unknown')}` (mode={ref.get('mode')}, {comparison.n_ticks} ticks)",
        f"- replacement: `{new.get('source_path', 'unknown')}` (mode={new.get('mode')})",
        f"- window: first {comparison.horizon} ticks (torque/law)",
        f"- skip: first {comparison.skip} ticks dropped from divergence, target, steady timing, and verdict",
        "",
    ]


def _display(value: Any) -> str:
    return f"{value:.6g}" if isinstance(value, float) else str(value)


def _verdict_lines(comparison: Comparison) -> List[str]:
    verdict = comparison.verdict
    checks = verdict["checks"]
    failed = [name for name, check in checks.items() if not check["ok"]]
    headline = "PASS" if verdict["pass"] else f"FAIL ({len(failed)} of {len(checks)} checks failed)"
    lines = ["## Verdict", "", f"**{headline}**", "", "| check | value | threshold | status |", "|---|---|---|---|"]
    for name, check in checks.items():
        status = "PASS" if check["ok"] else "FAIL"
        lines.append(f"| {name} | {_display(check['value'])} | {_display(check['threshold'])} | {status} |")
    return lines + [""]


def _metric(values: Dict[str, Any], key: str) -> str:
    value = values.get(key)
    return "n/a" if value is None else f"{value:.4f}"


def _timing_lines(comparison: Comparison) -> List[str]:
    timing = comparison.timing
    lines = ["## 1. Loop timing", "", "**Raw (all ticks)**", ""]
    lines += ["| metric | reference | replacement |", "|---|---|---|"]
    for key in ("rate_hz", "dt_median_ms", "dt_p95_ms", "dt_max_ms", "dt_jitter_ms"):
        ref = _metric(timing["reference"], key)
        new = _metric(timing["replacement"], key)
        lines.append(f"| {key} | {ref} | {new} |")
    steady = timing.get("steady", {})
    lines += [
        "",
        f"**Steady (ticks >= {comparison.skip})**",
        "",
        "| metric | reference | replacement |",
        "|---|---|---|",
    ]
    for key in ("n_ticks", "rate_hz", "dt_median_ms", "dt_p95_ms", "dt_max_ms", "dt_jitter_ms"):
        ref = _metric(steady.get("reference", {}), key)
        new = _metric(steady.get("replacement", {}), key)
        lines.append(f"| {key} | {ref} | {new} |")
    return lines + [""]


def _target_lines(comparison: Comparison) -> List[str]:
    target = comparison.target
    return [
        "## 2. Target stream",
        "",
        f"- max |q_d_ref - q_d_new|: **{target['max_abs_rad']:.2e} rad**",
        f"- identical streams: {target['identical']}",
        "",
    ]


def _divergence_summary(divergence: Dict[str, Any]) -> List[str]:
    return [
        f"- overall RMS: **{divergence['overall_rms_rad']:.4f} rad**; "
        f"max {divergence['max_rad']:.4f} rad; worst joint {divergence['worst_joint']}",
        f"- per-joint RMS: {divergence['per_joint_rms_rad']}",
    ]


def _divergence_lines(comparison: Comparison) -> List[str]:
    divergence = comparison.divergence
    lines = ["## 3. Trajectory divergence", ""] + _divergence_summary(divergence)
    for threshold, tick in divergence["first_exceed_rad"].items():
        lines.append(f"- first tick with max diff > {threshold} rad: {tick}")
    return lines + [""]


def _relative_lines(comparison: Comparison) -> List[str]:
    relative = comparison.relative
    checkpoints = ", ".join(f"{tick}: {value:.4f}" for tick, value in relative["checkpoints_rad"].items())
    lines = ["## Relative divergence (start pose removed)", ""] + _divergence_summary(relative)
    lines.append(f"- motion RMS: {relative.get('motion_rms_rad', 0.0):.4f} rad")
    lines.append(
        f"- divergence as a fraction of motion: RMS {relative.get('rms_fraction')}, max {relative.get('max_fraction')}"
    )
    trend = relative.get("trend", {})
    lines.append(f"- window RMS (thirds): {trend.get('window_rms_rad')}; last/first {trend.get('last_over_first')}")
    lines.append(f"- max |diff| checkpoints [rad]: {checkpoints}")
    return lines + [""]


def _torque_lines(comparison: Comparison) -> List[str]:
    lines = ["## 4. Torque agreement", ""]
    if comparison.torque is None:
        return lines + ["_not available (a recording lacks `tau_computed`)_", ""]
    torque = comparison.torque
    lines += [
        f"- overall RMS: **{torque['overall_rms_nm']:.4f} Nm**",
        f"- per-joint RMS: {torque['per_joint_rms_nm']}",
        f"- per-joint max |diff|: {torque['per_joint_max_abs_nm']}",
        f"- per-joint correlation: {torque['per_joint_correlation']}",
        "",
    ]
    return lines


def _law_lines(comparison: Comparison) -> List[str]:
    if comparison.law is None:
        return []
    lines = ["## 5. Offline law check", ""]
    for side, result in comparison.law.items():
        lines.append(f"### {side}")
        lines.append("")
        if "skipped" in result:
            lines.append(f"_skipped: {result['skipped']}_")
        else:
            lines.append(f"- URDF `{result['urdf']}`, frame `{result['ee_frame']}`, {result['samples']} samples")
            lines.append(f"- overall RMS vs commanded: **{result['overall_rms_nm']:.4f} Nm**")
            lines.append(f"- per-joint RMS: {result['per_joint_rms_nm']}")
        lines.append("")
    return lines


def _warning_lines(comparison: Comparison) -> List[str]:
    lines = ["## 6. Warnings and aborts", ""]
    for label, meta in (("reference", comparison.ref_meta), ("replacement", comparison.new_meta)):
        if meta.get("aborted"):
            lines.append(f"- **{label} aborted**: {meta.get('abort_reason')}")
        for warning in meta.get("warnings") or []:
            lines.append(f"- {label} warning: {warning}")
    return lines


def write_markdown(path: Path, comparison: Comparison) -> None:
    lines: List[str] = []
    for section in (
        _header,
        _verdict_lines,
        _timing_lines,
        _target_lines,
        _divergence_lines,
        _relative_lines,
        _torque_lines,
        _law_lines,
        _warning_lines,
    ):
        lines.extend(section(comparison))
    Path(path).write_text("\n".join(lines) + "\n")


def write_json(path: Path, comparison: Comparison) -> None:
    payload = dataclasses.asdict(comparison)
    payload["relative_divergence"] = payload.pop("relative")  # report-facing name for the diagnostic section
    Path(path).write_text(json.dumps(payload, indent=2, default=str))


def _plot_frame(reference: Recording, replacement: Recording, n: int) -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    time_s = range(n)
    for joint in range(7):
        axes[0].plot(time_s, reference.q[:n, joint] - replacement.q[:n, joint], label=f"j{joint + 1}")
    axes[0].set_ylabel("q_ref - q_new [rad]")
    axes[0].legend(ncol=4, fontsize=7)
    axes[2].hist([0.001 * x for x in _dt_ms(reference, n)], bins=40, alpha=0.6, label="reference")
    axes[2].hist([0.001 * x for x in _dt_ms(replacement, n)], bins=40, alpha=0.6, label="replacement")
    axes[2].set_xlabel("tick period [s]")
    axes[2].legend()
    figure.tight_layout()
    return figure


def _dt_ms(recording: Recording, n: int) -> Any:
    import numpy as np

    return (np.diff(recording.t_loop_ns[:n]) / 1e6).tolist()


def write_plots(path: Path, reference: Recording, replacement: Recording, n: int) -> None:
    try:
        figure = _plot_frame(reference, replacement, n)
    except Exception:
        return
    figure.savefig(Path(path).with_suffix(".png"), dpi=130)
    import matplotlib.pyplot as plt

    plt.close(figure)
