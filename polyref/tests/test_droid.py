"""Tests for the DROID action convention and range helpers."""

from __future__ import annotations

import unittest

import numpy as np

from polyref import droid


class TestActionConvention(unittest.TestCase):
    def test_normalize_keeps_small_vectors(self) -> None:
        velocity = np.array([0.1, -0.2, 0.05, 0.0, 0.0, 0.0, 0.0])
        np.testing.assert_allclose(droid.normalize_velocity(velocity), velocity)

    def test_normalize_scales_by_max_component(self) -> None:
        velocity = np.array([2.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        normalized = droid.normalize_velocity(velocity)
        self.assertAlmostEqual(float(np.max(np.abs(normalized))), 1.0)
        self.assertAlmostEqual(float(normalized[1]), -0.5)

    def test_velocity_to_target_matches_droid_identity(self) -> None:
        q = droid.RESET_JOINTS.copy()
        velocity = np.zeros(7)
        velocity[0] = 1.0
        target = droid.velocity_to_target(q, velocity)
        self.assertAlmostEqual(float(target[0] - q[0]), 0.2)

    def test_velocity_to_target_clips_to_limits(self) -> None:
        q = droid.RESET_JOINTS.copy()
        q[0] = droid.JOINT_LIMITS[0, 1] - 0.01
        velocity = np.zeros(7)
        velocity[0] = 1.0
        target = droid.velocity_to_target(q, velocity, limits=droid.JOINT_LIMITS)
        self.assertLessEqual(float(target[0]), droid.JOINT_LIMITS[0, 1])

    def test_step_and_reset_distance(self) -> None:
        self.assertAlmostEqual(droid.joint_step_rad(droid.RESET_JOINTS, droid.RESET_JOINTS), 0.0)
        self.assertAlmostEqual(droid.reset_distance_rad(droid.RESET_JOINTS), 0.0)


class TestRangeHelpers(unittest.TestCase):
    def test_reset_pose_is_inside_limits(self) -> None:
        self.assertTrue(droid.within_limits(droid.RESET_JOINTS, 0.05))

    def test_extreme_pose_is_outside_limits(self) -> None:
        pose = droid.RESET_JOINTS.copy()
        pose[0] = droid.JOINT_LIMITS[0, 1]
        self.assertFalse(droid.within_limits(pose, 0.05))


if __name__ == "__main__":
    unittest.main()
