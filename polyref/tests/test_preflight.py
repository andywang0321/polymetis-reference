"""Preflight check tests."""

from __future__ import annotations

import unittest

from polyref import droid
from polyref.arm import ArmFault, ArmMetadata, JointSample
from polyref.fake_arm import FakeArm
from polyref.preflight import run_preflight


class TestPreflight(unittest.TestCase):
    def test_healthy_fake_arm_passes(self) -> None:
        report = run_preflight(FakeArm())
        self.assertTrue(report.ok, report.render())

    def test_wrong_gains_fail(self) -> None:
        bad = ArmMetadata(
            kq=(0.0,) * 7,
            kqd=tuple(droid.KQD),
            kx=tuple(droid.KX.diagonal()),
            kxd=tuple(droid.KXD.diagonal()),
            hz=1000.0,
            ee_link=droid.EE_LINK_NAME,
        )
        report = run_preflight(FakeArm(metadata=bad))
        self.assertFalse(report.ok)
        self.assertTrue(any("gains" in check.name for check in report.failures()))

    def test_wrong_rate_fails(self) -> None:
        bad = ArmMetadata(
            kq=tuple(droid.KQ),
            kqd=tuple(droid.KQD),
            kx=tuple(droid.KX.diagonal()),
            kxd=tuple(droid.KXD.diagonal()),
            hz=500.0,
            ee_link=droid.EE_LINK_NAME,
        )
        report = run_preflight(FakeArm(metadata=bad))
        self.assertTrue(any("control rate" in check.name for check in report.failures()))


class ErrorArm(FakeArm):
    def read(self):
        sample = super().read()
        if isinstance(sample, ArmFault):
            return sample
        return JointSample(
            q=sample.q,
            dq=sample.dq,
            tau_computed=sample.tau_computed,
            tau_safened=sample.tau_safened,
            tau_measured=sample.tau_measured,
            tau_external=sample.tau_external,
            t_state_ns=sample.t_state_ns,
            latency_ms=sample.latency_ms,
            command_ok=True,
            error_code=1,
        )


class BusyArm(FakeArm):
    def policy_running(self):
        return True


class TestPreflightState(unittest.TestCase):
    def test_error_state_fails(self) -> None:
        report = run_preflight(ErrorArm())
        self.assertFalse(report.ok)
        self.assertTrue(any("error_code" in check.detail for check in report.failures()))

    def test_running_policy_fails(self) -> None:
        report = run_preflight(BusyArm())
        self.assertTrue(any("already running" in check.detail for check in report.failures()))


if __name__ == "__main__":
    unittest.main()
