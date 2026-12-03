"""Tests for loading and replaying DROID action streams."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from polyref import droid
from polyref.replay import ActionStream, ReplayStream, StreamFault, load_action_stream, scaled


class TestLoading(unittest.TestCase):
    def test_npz_seven_columns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ep.npz"
            velocity = np.full((12, 7), 0.1)
            np.savez(path, joint_velocity=velocity)
            stream = load_action_stream(path)
        assert isinstance(stream, ActionStream)
        self.assertNotIsInstance(stream, StreamFault)
        self.assertEqual(len(stream.joint_velocity), 12)
        self.assertIsNone(stream.gripper)

    def test_npz_eight_columns_splits_gripper(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ep.npz"
            actions = np.zeros((4, 8))
            actions[:, 7] = 0.7
            np.savez(path, actions=actions)
            stream = load_action_stream(path)
        assert isinstance(stream, ActionStream)
        np.testing.assert_allclose(stream.joint_velocity, actions[:, :7])
        assert stream.gripper is not None
        np.testing.assert_allclose(stream.gripper, np.full(4, 0.7))

    def test_missing_file_is_a_fault(self) -> None:
        self.assertIsInstance(load_action_stream(Path("/nonexistent/ep.npz")), StreamFault)

    def test_missing_key_is_a_fault(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ep.npz"
            np.savez(path, something_else=np.zeros((2, 7)))
            stream = load_action_stream(path)
        assert isinstance(stream, StreamFault)


class TestReplay(unittest.TestCase):
    def test_replay_matches_droid_identity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ep.npz"
            velocity = np.zeros((5, 7))
            velocity[:, 0] = 0.5
            np.savez(path, joint_velocity=velocity)
            stream = load_action_stream(path)
        assert isinstance(stream, ActionStream)
        assert isinstance(stream, ActionStream)
        target = ReplayStream(stream).target(0, droid.RESET_JOINTS)
        expected = droid.RESET_JOINTS.copy()
        expected[0] += 0.1
        np.testing.assert_allclose(target.q_d, expected)

    def test_scaled_clips_to_unit_range(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ep.npz"
            np.savez(path, joint_velocity=np.full((3, 7), 2.0))
            stream = load_action_stream(path)
        assert isinstance(stream, ActionStream)
        assert isinstance(stream, ActionStream)
        clipped = scaled(stream, 10.0)
        self.assertLessEqual(float(np.max(np.abs(clipped.joint_velocity))), 1.0)


if __name__ == "__main__":
    unittest.main()
