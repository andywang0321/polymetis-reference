"""Comparison statistics and CLI report tests."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from polyref import droid
from polyref.compare import CompareOptions, compare
from polyref.compare.cli import main
from polyref.compare.stats import (
    divergence_section,
    relative_divergence_section,
    target_section,
    torque_section,
)
from polyref.recording import Recording, save


def make_recording(n_ticks: int = 20, with_torque: bool = True) -> Recording:
    tick = np.arange(n_ticks, dtype=np.int64)
    q = np.tile(droid.RESET_JOINTS, (n_ticks, 1)) + 0.001 * tick[:, None]
    return Recording(
        tick=tick,
        phase=np.array(["test"] * n_ticks),
        t_loop_ns=tick * 66_666_667,
        q=q,
        dq=np.zeros((n_ticks, 7)),
        q_d=q + 0.01,
        v_action=np.zeros((n_ticks, 7)),
        tau_computed=np.zeros((n_ticks, 7)) if with_torque else None,
    )


def make_transient_recording(n_ticks: int = 4) -> Recording:
    """A recording whose first two intervals are the 3 ms + 63 ms startup transient."""
    recording = make_recording(n_ticks)
    periods_ns = np.concatenate(([3_000_000, 63_000_000], np.full(max(n_ticks - 2, 0), 66_666_667)))
    recording.t_loop_ns = np.concatenate(([0], np.cumsum(periods_ns)))[:n_ticks]
    return recording


class TestSections(unittest.TestCase):
    def test_identical_runs(self) -> None:
        reference, replacement = make_recording(), make_recording()
        self.assertTrue(target_section(reference, replacement, 20)["identical"])
        self.assertAlmostEqual(divergence_section(reference, replacement, 20)["overall_rms_rad"], 0.0)
        torque = torque_section(reference, replacement, 20)
        assert torque is not None
        self.assertAlmostEqual(torque["overall_rms_nm"], 0.0)

    def test_detects_trajectory_difference(self) -> None:
        reference, replacement = make_recording(), make_recording()
        replacement.q = replacement.q + 0.01
        divergence = divergence_section(reference, replacement, 20)
        self.assertAlmostEqual(divergence["overall_rms_rad"], 0.01, places=5)

    def test_torque_section_missing_when_absent(self) -> None:
        self.assertIsNone(torque_section(make_recording(with_torque=False), make_recording(), 20))

    def test_compare_has_all_sections(self) -> None:
        comparison = compare(make_recording(), make_recording(), CompareOptions(horizon=10))
        self.assertEqual(comparison.horizon, 10)
        self.assertEqual(comparison.timing["reference"]["n_ticks"], 20.0)
        self.assertIn("overall_rms_rad", comparison.relative)
        assert comparison.torque is not None


class TestRelativeDivergence(unittest.TestCase):
    def test_constant_start_offset_is_removed(self) -> None:
        reference, replacement = make_recording(), make_recording()
        replacement.q = replacement.q + 0.05
        self.assertGreater(divergence_section(reference, replacement, 20)["max_rad"], 0.04)
        relative = relative_divergence_section(reference, replacement, 20)
        self.assertAlmostEqual(relative["overall_rms_rad"], 0.0)
        self.assertAlmostEqual(relative["max_rad"], 0.0)
        self.assertEqual(len(relative["per_joint_rms_rad"]), 7)
        self.assertNotIn("first_exceed_rad", relative)

    def test_scaled_and_shifted_trajectory(self) -> None:
        reference, replacement = make_recording(), make_recording()
        replacement.q = reference.q + 0.05 + 2.0 * (reference.q - reference.q[0])
        comparison = compare(reference, replacement)
        self.assertAlmostEqual(comparison.relative["max_rad"], 0.038, places=6)
        self.assertAlmostEqual(comparison.relative["checkpoints_rad"]["10"], 0.02, places=6)
        self.assertLess(comparison.relative["max_rad"], comparison.divergence["max_rad"])
        self.assertIn(comparison.relative["worst_joint"], range(1, 8))


class TestSkip(unittest.TestCase):
    def test_skip_excludes_ticks_from_divergence_and_target(self) -> None:
        reference, replacement = make_recording(), make_recording()
        replacement.q = replacement.q.copy()
        replacement.q[0] += 0.5
        raw = compare(reference, replacement)
        self.assertGreater(raw.divergence["max_rad"], 0.4)
        skipped = compare(reference, replacement, CompareOptions(skip=1))
        self.assertEqual(skipped.skip, 1)
        self.assertAlmostEqual(skipped.divergence["max_rad"], 0.0)
        self.assertAlmostEqual(skipped.target["max_abs_rad"], 0.0)

    def test_first_exceed_tick_is_absolute(self) -> None:
        reference, replacement = make_recording(), make_recording()
        replacement.q = replacement.q.copy()
        replacement.q[5] += 0.1
        divergence = divergence_section(reference, replacement, 20, start=2)
        self.assertEqual(divergence["first_exceed_rad"]["0.05"], 5)
        self.assertEqual(divergence_section(reference, replacement, 20)["first_exceed_rad"]["0.05"], 5)

    def test_verdict_rate_uses_steady_timing(self) -> None:
        reference, replacement = make_transient_recording(4), make_transient_recording(4)
        raw = compare(reference, replacement)
        self.assertFalse(raw.verdict["checks"]["rate_tolerance_hz"]["ok"])
        steady = compare(reference, replacement, CompareOptions(skip=2))
        self.assertEqual(steady.timing["steady"]["reference"]["n_ticks"], 2.0)
        self.assertAlmostEqual(steady.timing["steady"]["reference"]["rate_hz"], 15.0, places=2)
        self.assertTrue(steady.verdict["pass"])

    def test_skip_is_clamped_to_last_tick(self) -> None:
        comparison = compare(make_recording(5), make_recording(5), CompareOptions(skip=99))
        self.assertEqual(comparison.skip, 4)

    def test_relative_uses_skip_as_its_start_pose(self) -> None:
        reference, replacement = make_recording(), make_recording()
        replacement.q = replacement.q.copy()
        replacement.q[1] += 0.1
        self.assertGreater(compare(reference, replacement).relative["max_rad"], 0.09)
        skipped = compare(reference, replacement, CompareOptions(skip=2))
        self.assertAlmostEqual(skipped.relative["max_rad"], 0.0)


def _save_pair(directory: Path, ref_meta=None, new_meta=None) -> tuple:
    reference, replacement = make_recording(), make_recording()
    reference_meta = {"mode": "reference", **(ref_meta or {})}
    replacement_meta = {"mode": "replay-neodroid", **(new_meta or {})}
    reference_path = save(directory / "ref", reference, reference_meta)
    replacement_path = save(directory / "neo", replacement, replacement_meta)
    return reference_path, replacement_path


def _run_cli(argv: list) -> tuple:
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = main(argv)
    return code, stdout.getvalue(), stderr.getvalue()


def _compare_report(directory: Path, reference: Recording, replacement: Recording, *extra: str) -> tuple:
    ref_path = save(directory / "ref", reference, {"mode": "reference"})
    new_path = save(directory / "neo", replacement, {"mode": "replay-neodroid"})
    out = directory / "ab"
    code, _, _ = _run_cli(["--ref", str(ref_path), "--new", str(new_path), "--out", str(out), *extra])
    return code, json.loads(out.with_suffix(".json").read_text()), out.with_suffix(".md").read_text()


class TestCliReports(unittest.TestCase):
    def test_report_contains_verdict_in_json_and_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            reference_path, replacement_path = _save_pair(directory)
            out = directory / "ab"
            code, _, _ = _run_cli(
                [
                    "--ref",
                    str(reference_path),
                    "--new",
                    str(replacement_path),
                    "--out",
                    str(out),
                    "--skip",
                    "2",
                ]
            )
            self.assertEqual(code, 0)
            report = json.loads(out.with_suffix(".json").read_text())
            self.assertTrue(report["verdict"]["pass"])
            self.assertEqual(set(report["verdict"]["checks"]), set(report["verdict"]["thresholds"]))
            markdown = out.with_suffix(".md").read_text()
            self.assertIn("## Verdict", markdown)
            self.assertIn("**PASS**", markdown)
            self.assertIn("| check | value | threshold | status |", markdown)
            self.assertIn("**Steady (ticks >= 2)**", markdown)

    def test_report_contains_relative_divergence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reference, replacement = make_recording(), make_recording()
            replacement.q = replacement.q + 0.05  # only the start pose differs
            code, report, markdown = _compare_report(Path(tmp), reference, replacement)
            self.assertEqual(code, 0)
            relative = report["relative_divergence"]
            self.assertEqual(
                set(relative),
                {
                    "overall_rms_rad",
                    "max_rad",
                    "per_joint_rms_rad",
                    "worst_joint",
                    "checkpoints_rad",
                    "motion_rms_rad",
                    "rms_fraction",
                    "max_fraction",
                    "trend",
                },
            )
            self.assertAlmostEqual(relative["overall_rms_rad"], 0.0)
            self.assertGreater(report["divergence"]["max_rad"], 0.04)
            self.assertEqual(len(report["verdict"]["checks"]), 6)
            self.assertIn("## Relative divergence (start pose removed)", markdown)
            self.assertIn("last/first", markdown)
            self.assertLess(
                markdown.index("## 3. Trajectory divergence"),
                markdown.index("## Relative divergence (start pose removed)"),
            )

    def test_aborted_replay_fails_the_verdict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            paths = _save_pair(directory, new_meta={"aborted": True, "abort_reason": "tick mismatch"})
            out = directory / "ab"
            code, _, _ = _run_cli(["--ref", str(paths[0]), "--new", str(paths[1]), "--out", str(out)])
            self.assertEqual(code, 0)
            report = json.loads(out.with_suffix(".json").read_text())
            self.assertFalse(report["verdict"]["pass"])
            self.assertFalse(report["verdict"]["checks"]["require_no_abort"]["ok"])
            self.assertIn("**FAIL (1 of 6 checks failed)**", out.with_suffix(".md").read_text())

    def test_late_actions_fail_the_verdict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = _save_pair(Path(tmp), new_meta={"late_actions": 2})
            code, _, _ = _run_cli(["--ref", str(paths[0]), "--new", str(paths[1]), "--out", str(Path(tmp) / "ab")])
            self.assertEqual(code, 0)
            report = json.loads((Path(tmp) / "ab.json").read_text())
            self.assertFalse(report["verdict"]["checks"]["max_late_actions"]["ok"])

    def test_bad_criteria_exits_nonzero_and_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            paths = _save_pair(directory)
            bad = directory / "bad.json"
            bad.write_text('{"max_abs_q": 1}')
            out = directory / "ab"
            code, _, stderr = _run_cli(
                ["--ref", str(paths[0]), "--new", str(paths[1]), "--out", str(out), "--criteria", str(bad)]
            )
            self.assertNotEqual(code, 0)
            self.assertIn("unknown criteria key", stderr)
            self.assertFalse(out.with_suffix(".json").exists())
            self.assertFalse(out.with_suffix(".md").exists())

    def test_bad_skip_exits_nonzero_and_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            paths = _save_pair(directory)
            out = directory / "ab"
            for skip in ("-1", "20"):
                code, _, stderr = _run_cli(
                    ["--ref", str(paths[0]), "--new", str(paths[1]), "--out", str(out), "--skip", skip]
                )
                self.assertNotEqual(code, 0)
                self.assertIn("error:", stderr)
                self.assertFalse(out.with_suffix(".json").exists())

    def test_non_integer_skip_is_an_argparse_error(self) -> None:
        with self.assertRaises(SystemExit) as context:
            main(["--ref", "ref.npz", "--new", "neo.npz", "--skip", "nope"])
        self.assertEqual(context.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
