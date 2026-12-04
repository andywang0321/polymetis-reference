"""Tests for target streams and the stream factory."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from polyref import droid
from polyref.smooth import SmoothStream
from polyref.stream_factory import PreparedStream, StreamRequest, prepare_stream
from polyref.streams import HoldStream, StepConfig, StepStream


class TestHold(unittest.TestCase):
    def test_hold_is_zero_action(self) -> None:
        target = HoldStream(5).target(2, droid.RESET_JOINTS)
        np.testing.assert_allclose(target.q_d, droid.RESET_JOINTS)
        np.testing.assert_allclose(target.v_equiv, 0.0)


class TestStep(unittest.TestCase):
    def test_returns_to_base(self) -> None:
        stream = StepStream(droid.RESET_JOINTS, StepConfig(joints=(0,), hold_ticks=2, settle_ticks=2))
        self.assertEqual(len(stream), 10)
        np.testing.assert_allclose(stream.target(0, droid.RESET_JOINTS).q_d, droid.RESET_JOINTS)
        stepped = stream.target(2, droid.RESET_JOINTS)
        self.assertAlmostEqual(float(stepped.q_d[0] - droid.RESET_JOINTS[0]), 0.05)
        np.testing.assert_allclose(stream.target(4, droid.RESET_JOINTS).q_d, droid.RESET_JOINTS)


class TestFactory(unittest.TestCase):
    def test_hold_plan(self) -> None:
        prepared = prepare_stream(StreamRequest("hold", n_ticks=7))
        assert isinstance(prepared, PreparedStream)
        self.assertEqual(prepared.n_ticks, 7)
        self.assertEqual(len(prepared.build(droid.RESET_JOINTS)), 7)

    def test_step_plan_matches_stream_length(self) -> None:
        prepared = prepare_stream(StreamRequest("step"))
        assert isinstance(prepared, PreparedStream)
        self.assertEqual(prepared.n_ticks, len(prepared.build(droid.RESET_JOINTS)))

    def test_smooth_plan(self) -> None:
        prepared = prepare_stream(StreamRequest("smooth", duration_s=2.0))
        assert isinstance(prepared, PreparedStream)
        stream = prepared.build(droid.RESET_JOINTS)
        self.assertEqual(len(stream), 30)
        for tick in range(len(stream)):
            self.assertTrue(droid.within_limits(stream.target(tick, droid.RESET_JOINTS).q_d, 0.0))

    def test_smooth_scales_are_applied(self) -> None:
        small = prepare_stream(StreamRequest("smooth", duration_s=2.0))
        large = prepare_stream(
            StreamRequest("smooth", duration_s=2.0, smooth_amplitude_scale=4.0, smooth_frequency_scale=2.0)
        )
        assert isinstance(small, PreparedStream) and isinstance(large, PreparedStream)
        base = droid.RESET_JOINTS
        small_stream, large_stream = small.build(base), large.build(base)
        assert isinstance(small_stream, SmoothStream) and isinstance(large_stream, SmoothStream)
        small_offsets = [small_stream.offset(tick) for tick in range(30)]
        large_offsets = [large_stream.offset(tick) for tick in range(30)]
        self.assertGreater(np.max(np.abs(large_offsets)), 2.5 * np.max(np.abs(small_offsets)))
        self.assertEqual(large.info["amplitude_scale"], 4.0)
        self.assertEqual(large.info["frequency_scale"], 2.0)

    def test_step_phase_length_options(self) -> None:
        prepared = prepare_stream(StreamRequest("step", step_hold_ticks=3, step_settle_ticks=2))
        assert isinstance(prepared, PreparedStream)
        self.assertEqual(prepared.n_ticks, 2 + 6 * 2 * 2 * 3)
        self.assertEqual(prepared.info["step_hold_ticks"], 3)

    def test_bad_scales_are_a_fault(self) -> None:
        from polyref.replay import StreamFault

        self.assertIsInstance(prepare_stream(StreamRequest("smooth", smooth_amplitude_scale=0.0)), StreamFault)
        self.assertIsInstance(prepare_stream(StreamRequest("smooth", smooth_frequency_scale=-1.0)), StreamFault)
        self.assertIsInstance(prepare_stream(StreamRequest("step", step_hold_ticks=0)), StreamFault)

    def test_replay_plan(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ep.npz"
            np.savez(path, joint_velocity=np.zeros((9, 7)))
            prepared = prepare_stream(StreamRequest("replay", episode_path=str(path)))
        assert isinstance(prepared, PreparedStream)
        self.assertEqual(prepared.n_ticks, 9)
        target = prepared.build(droid.RESET_JOINTS).target(0, droid.RESET_JOINTS)
        np.testing.assert_allclose(target.q_d, droid.RESET_JOINTS)

    def test_bad_mode_is_a_fault(self) -> None:
        from polyref.replay import StreamFault

        self.assertIsInstance(prepare_stream(StreamRequest("wobble")), StreamFault)


if __name__ == "__main__":
    unittest.main()
