"""Comparison statistics tests."""

from __future__ import annotations

import unittest

import numpy as np

from polyref import droid
from polyref.compare.stats import compare, divergence_section, target_section, torque_section
from polyref.recording import Recording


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
        comparison = compare(make_recording(), make_recording(), horizon=10)
        self.assertEqual(comparison.horizon, 10)
        self.assertEqual(comparison.timing["reference"]["n_ticks"], 20.0)
        assert comparison.torque is not None


if __name__ == "__main__":
    unittest.main()
