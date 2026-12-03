"""Tests for the offline DROID control law."""

from __future__ import annotations

import unittest

import numpy as np

from polyref import droid, law


class TestHybridLaw(unittest.TestCase):
    def test_gains_are_symmetric(self) -> None:
        jacobian = np.random.default_rng(0).normal(size=(6, 7))
        stiffness, damping = law.hybrid_gains(jacobian)
        self.assertEqual(stiffness.shape, (7, 7))
        self.assertEqual(damping.shape, (7, 7))
        np.testing.assert_allclose(stiffness, stiffness.T, atol=1e-12)
        np.testing.assert_allclose(damping, damping.T, atol=1e-12)

    def test_rejects_wrong_jacobian_shape(self) -> None:
        with self.assertRaises(ValueError):
            law.hybrid_gains(np.zeros((7, 6)))

    def test_zero_torque_at_target(self) -> None:
        jacobian = np.hstack([np.eye(6), np.zeros((6, 1))])
        torque = law.hybrid_torque(droid.RESET_JOINTS, np.zeros(7), droid.RESET_JOINTS, jacobian)
        np.testing.assert_allclose(torque, 0.0, atol=1e-12)

    def test_coriolis_is_added(self) -> None:
        jacobian = np.hstack([np.eye(6), np.zeros((6, 1))])
        coriolis = np.linspace(-1.0, 1.0, 7)
        torque = law.hybrid_torque(droid.RESET_JOINTS, np.zeros(7), droid.RESET_JOINTS, jacobian, coriolis)
        np.testing.assert_allclose(torque, coriolis)

    def test_metadata_lists_droid_constants(self) -> None:
        meta = law.controller_metadata()
        self.assertEqual(meta["Kq"], droid.KQ.tolist())
        self.assertEqual(meta["control_hz"], 15.0)


if __name__ == "__main__":
    unittest.main()
