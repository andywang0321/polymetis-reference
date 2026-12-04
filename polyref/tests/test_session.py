"""Session loop tests with an in-memory arm and a deterministic clock."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from polyref import droid
from polyref.arm import ArmFault, JointSample
from polyref.clock import FakeClock
from polyref.fake_arm import FakeArm
from polyref.recording import timing_stats
from polyref.session import SafetyLimits, Session, SessionConfig
from polyref.stream_factory import PreparedStream, StreamRequest, prepare_stream


def run_session(
    arm: FakeArm,
    request: StreamRequest,
    reset: bool = False,
    safety: SafetyLimits | None = None,
    start_joints: np.ndarray | None = None,
    max_start_error: float = 0.05,
):
    prepared = prepare_stream(request)
    assert isinstance(prepared, PreparedStream)
    config = SessionConfig(
        rate_hz=droid.CONTROL_HZ,
        n_ticks=prepared.n_ticks,
        reset_to_start=reset,
        safety=safety or SafetyLimits(z_floor_m=None),
        start_joints=start_joints,
        max_start_error_rad=max_start_error,
    )
    return Session(arm, FakeClock(), prepared.build, config).run()


class TestSession(unittest.TestCase):
    def test_hold_records_zero_action(self) -> None:
        outcome = run_session(FakeArm(), StreamRequest("hold", n_ticks=5))
        self.assertIsNone(outcome.abort_reason)
        self.assertEqual(outcome.completed, 5)
        np.testing.assert_allclose(outcome.recording.q_d, outcome.recording.q)

    def test_loop_runs_at_requested_rate(self) -> None:
        outcome = run_session(FakeArm(), StreamRequest("hold", n_ticks=31))
        self.assertAlmostEqual(timing_stats(outcome.recording)["rate_hz"], 15.0, places=2)

    def test_step_session_runs_to_completion(self) -> None:
        outcome = run_session(FakeArm(), StreamRequest("step"))
        self.assertIsNone(outcome.abort_reason)
        self.assertEqual(outcome.completed, 200)

    def test_replay_uses_velocity_identity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ep.npz"
            velocity = np.zeros((4, 7))
            velocity[:, 0] = 0.5
            np.savez(path, joint_velocity=velocity)
            outcome = run_session(FakeArm(), StreamRequest("replay", episode_path=str(path)))
        self.assertIsNone(outcome.abort_reason)
        np.testing.assert_allclose(outcome.recording.q_d[0, 0] - outcome.recording.q[0, 0], 0.1)

    def test_aborts_on_large_target_step(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ep.npz"
            velocity = np.ones((4, 7))
            np.savez(path, joint_velocity=velocity)
            outcome = run_session(
                FakeArm(), StreamRequest("replay", episode_path=str(path)), safety=SafetyLimits(max_step_rad=0.01)
            )
        self.assertEqual(outcome.completed, 0)
        self.assertIn("target step", outcome.abort_reason)

    def test_aborts_on_read_fault(self) -> None:
        outcome = run_session(FakeArm(fault_at_read=1), StreamRequest("hold", n_ticks=5))
        self.assertEqual(outcome.completed, 0)
        self.assertIn("state read failed", outcome.abort_reason)

    def test_reset_moves_to_droid_pose(self) -> None:
        arm = FakeArm(q0=droid.RESET_JOINTS + 0.3)
        outcome = run_session(arm, StreamRequest("hold", n_ticks=2), reset=True)
        self.assertIsNone(outcome.abort_reason)
        np.testing.assert_allclose(arm.q, droid.RESET_JOINTS, atol=1e-12)
        np.testing.assert_allclose(outcome.recording.q[0], droid.RESET_JOINTS)
        self.assertAlmostEqual(outcome.start_error_rad, 0.0)

    def test_reset_moves_to_the_configured_start_pose(self) -> None:
        pose = droid.RESET_JOINTS + np.array([0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        outcome = run_session(FakeArm(), StreamRequest("hold", n_ticks=2), reset=True, start_joints=pose)
        self.assertIsNone(outcome.abort_reason)
        np.testing.assert_allclose(outcome.initial_q, pose, atol=1e-12)
        self.assertAlmostEqual(outcome.start_error_rad, 0.0)

    def test_aborts_when_the_start_pose_is_wrong(self) -> None:
        arm = StuckResetArm(q0=droid.RESET_JOINTS + 0.2)
        outcome = run_session(arm, StreamRequest("hold", n_ticks=2), reset=True, max_start_error=0.01)
        self.assertEqual(outcome.completed, 0)
        self.assertIn("start pose error", outcome.abort_reason)
        self.assertAlmostEqual(outcome.start_error_rad, 0.2)


class StuckResetArm(FakeArm):
    """A reset that does not move the arm: the start-pose gate must catch it."""

    def reset_to(self, q):
        return None


class BadCommandArm(FakeArm):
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
            command_ok=False,
            error_code=0,
        )


class TestCommandFaults(unittest.TestCase):
    def test_aborts_after_repeated_failed_commands(self) -> None:
        safety = SafetyLimits(z_floor_m=None, max_bad_commands=2)
        outcome = run_session(BadCommandArm(), StreamRequest("hold", n_ticks=5), safety=safety)
        self.assertEqual(outcome.completed, 1)
        self.assertIn("failed command", outcome.abort_reason)


if __name__ == "__main__":
    unittest.main()
