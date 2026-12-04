"""Tests for the recording format."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from polyref import droid
from polyref.recording import Recording, load, save, timing_stats, validate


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


class TestRecordingIO(unittest.TestCase):
    def test_round_trip(self) -> None:
        recording = make_recording()
        with tempfile.TemporaryDirectory() as tmp:
            npz = save(Path(tmp) / "rec", recording, {"mode": "test"})
            loaded, metadata = load(npz)
            self.assertEqual(len(loaded), 20)
            self.assertEqual(metadata["mode"], "test")
            np.testing.assert_allclose(loaded.q_d, recording.q_d)

    def test_validation_catches_bad_shape(self) -> None:
        recording = make_recording(5)
        recording.q = recording.q[:4]
        problems = validate(recording, {"schema_version": 1, "n_ticks": 5})
        self.assertTrue(any("shape" in problem for problem in problems))

    def test_validation_catches_non_monotonic_clock(self) -> None:
        recording = make_recording(5)
        recording.t_loop_ns[2] = recording.t_loop_ns[1] - 1
        problems = validate(recording, {"schema_version": 1, "n_ticks": 5})
        self.assertTrue(any("monotonic" in problem for problem in problems))

    def test_timing_stats(self) -> None:
        stats = timing_stats(make_recording(11))
        self.assertAlmostEqual(stats["rate_hz"], 15.0, places=2)
        self.assertEqual(stats["n_ticks"], 11)

    def test_timing_stats_skips_the_startup_transient(self) -> None:
        recording = make_recording(11)
        periods_ns = np.concatenate(([3_000_000, 63_000_000], np.full(8, 66_666_667)))
        recording.t_loop_ns = np.concatenate(([0], np.cumsum(periods_ns)))
        raw = timing_stats(recording)
        steady = timing_stats(recording, skip=2)
        self.assertEqual(steady["n_ticks"], 9.0)
        self.assertAlmostEqual(steady["rate_hz"], 15.0, places=2)
        self.assertLess(steady["dt_jitter_ms"], raw["dt_jitter_ms"])
        self.assertAlmostEqual(steady["dt_max_ms"], 66.666667, places=3)


if __name__ == "__main__":
    unittest.main()
