"""Tests for the M2.1 replay core: start-pose alignment and phase-correct rows.

Uses the fakes from ``test_neo_record``: scripted/law fake station, injected
clock, synthetic reference.  No threepio, no station, no real time.
"""

from __future__ import annotations

import json

import numpy as np

from polyref import droid, recording
from polyref.tests.test_neo_record import (
    N_TICKS,
    START_POSE,
    FakeClient,
    NeoRecordTestCase,
)

TARGET = droid.RESET_JOINTS


def align_action(q: np.ndarray) -> np.ndarray:
    """The M2.1 proportional preposition action toward ``reference.q[0]``."""
    return np.clip((TARGET - np.asarray(q, dtype=np.float64)) / droid.ACTION_SCALE, -1.0, 1.0)


def step_of(velocity: np.ndarray) -> np.ndarray:
    return droid.ACTION_SCALE * droid.normalize_velocity(velocity)


class TestAlignmentSuccess(NeoRecordTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.client = FakeClient(law=True, q0=START_POSE)
        self.result = self.replay(self.client)
        self.rec = self.result.recording

    def test_completed_without_abort(self) -> None:
        self.assertEqual((self.result.completed, self.result.planned), (N_TICKS, N_TICKS))
        self.assertIsNone(self.result.abort_reason)
        self.assertFalse(self.result.metadata["aborted"])
        self.assertEqual(self.result.metadata["late_actions"], 0)

    def test_align_block(self) -> None:
        align = self.result.metadata["align"]
        self.assertEqual(
            set(align),
            {"enabled", "target_q", "tolerance_rad", "max_ticks", "ticks_used", "initial_error_rad", "final_error_rad"},
        )
        self.assertTrue(align["enabled"])
        np.testing.assert_allclose(align["target_q"], TARGET, atol=1e-6)
        self.assertEqual((align["tolerance_rad"], align["max_ticks"]), (0.005, 60))
        self.assertEqual(align["ticks_used"], 1)
        self.assertAlmostEqual(align["initial_error_rad"], 0.03, places=5)
        self.assertLessEqual(align["final_error_rad"], align["tolerance_rad"])

    def test_preposition_is_sent_after_reset(self) -> None:
        self.assertIsNone(self.client.calls[0])
        np.testing.assert_allclose(self.client.actions[0][:7], align_action(START_POSE), atol=1e-6)
        self.assertEqual(self.client.actions[0][7], 0.0)

    def test_actions_sent_and_gripper(self) -> None:
        self.assertEqual(len(self.client.actions), N_TICKS + 1)  # one preposition + n replay actions
        for tick in range(N_TICKS):
            np.testing.assert_allclose(self.client.actions[tick + 1][:7], self.reference.v_action[tick])
        self.assertEqual(self.client.actions[1][7], 0.0)  # action 0: nan reference gripper -> open
        self.assertEqual(self.client.actions[2][7], 0.5)  # action 1 keeps the reference gripper

    def test_row_zero_is_the_aligned_before_state(self) -> None:
        np.testing.assert_allclose(self.rec.q[0], TARGET, atol=1e-6)
        np.testing.assert_allclose(self.rec.v_action[0], self.reference.v_action[0])
        np.testing.assert_allclose(self.rec.q_d[0], self.rec.q[0] + step_of(self.rec.v_action[0]), atol=1e-9)

    def test_station_tick_advances_through_align_and_replay(self) -> None:
        np.testing.assert_array_equal(self.rec.tick, np.arange(N_TICKS))
        expected = 5_000 + 1 + np.arange(N_TICKS)  # reset tick 0, preposition tick 1, row k tick 1 + k
        np.testing.assert_array_equal(self.rec.t_state_ns, expected)
        np.testing.assert_array_equal(self.rec.t_loop_ns, self.rec.t_send_start_ns)
        self.assertTrue(bool(np.all(np.diff(self.rec.t_send_end_ns) > 0)))

    def test_schema_columns(self) -> None:
        self.assertTrue(bool(np.all(self.rec.command_ok)))
        np.testing.assert_array_equal(self.rec.error_code, np.zeros(N_TICKS, dtype=np.int32))
        self.assertIsNone(self.rec.tau_computed)
        self.assertIsNone(self.rec.tau_measured)
        self.assertIsNone(self.rec.latency_ms)


class TestPhaseCorrectRecording(NeoRecordTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.client = FakeClient(law=True)  # starts exactly at the reference q[0]
        self.result = self.replay(self.client, align=False)
        self.rec = self.result.recording

    def test_action_zero_is_replayed(self) -> None:
        self.assertEqual(self.client.calls[0], None)
        self.assertEqual(len(self.client.actions), N_TICKS)
        np.testing.assert_allclose(self.client.actions[0][:7], self.reference.v_action[0])
        np.testing.assert_allclose(self.rec.v_action[0], self.reference.v_action[0])

    def test_rows_are_states_before_their_actions(self) -> None:
        np.testing.assert_allclose(self.rec.q[0], TARGET, atol=1e-6)
        for tick in range(1, N_TICKS):
            expected = self.rec.q[tick - 1] + step_of(self.reference.v_action[tick - 1])
            np.testing.assert_allclose(self.rec.q[tick], expected, rtol=0, atol=1e-6)

    def test_q_d_uses_the_same_tick_observation(self) -> None:
        for tick in range(N_TICKS):
            expected = self.rec.q[tick] + step_of(self.rec.v_action[tick])
            np.testing.assert_allclose(self.rec.q_d[tick], expected, atol=1e-9)
        for tick in range(N_TICKS - 1):
            np.testing.assert_allclose(self.rec.q_d[tick], self.rec.q[tick + 1], rtol=0, atol=1e-6)

    def test_align_disabled_metadata(self) -> None:
        align = self.result.metadata["align"]
        self.assertFalse(align["enabled"])
        self.assertEqual((align["ticks_used"], align["max_ticks"]), (0, 60))
        self.assertAlmostEqual(align["initial_error_rad"], 0.0, places=6)
        self.assertAlmostEqual(align["final_error_rad"], 0.0, places=6)
        self.assertEqual(len(self.client.actions), N_TICKS)  # no preposition action

    def test_metadata_round_trip_keeps_align_block(self) -> None:
        npz = recording.save(self.tmp / "neo", self.rec, self.result.metadata)
        loaded, meta = recording.load(npz)
        align = meta["align"]
        self.assertEqual(meta["n_ticks"], N_TICKS)
        self.assertEqual(meta["abort_reason"], None)
        self.assertEqual(align["ticks_used"], 0)
        self.assertTrue(all(isinstance(value, float) for value in align["target_q"]))
        error_keys = ("tolerance_rad", "initial_error_rad", "final_error_rad")
        self.assertTrue(all(isinstance(align[key], float) for key in error_keys))
        np.testing.assert_allclose(loaded.q_d, self.rec.q_d)


class TestStartPoseCheck(NeoRecordTestCase):
    def test_no_align_rejects_a_wrong_start_pose(self) -> None:
        client = FakeClient(law=True, q0=START_POSE)
        result = self.replay(client, align=False, max_start_error_rad=0.01)
        self.assertEqual(result.completed, 0)
        self.assertIsNotNone(result.abort_reason)
        assert result.abort_reason is not None
        self.assertIn("start pose error", result.abort_reason)
        self.assertEqual(len(client.actions), 0)

    def test_no_align_accepts_an_aligned_start_pose(self) -> None:
        client = FakeClient(law=True, q0=TARGET)
        result = self.replay(client, align=False, max_start_error_rad=0.01)
        self.assertIsNone(result.abort_reason)
        self.assertEqual(result.completed, N_TICKS)


class TestAlignmentFailure(NeoRecordTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.client = FakeClient(positions=[START_POSE] * 10)  # never moves
        self.result = self.replay(self.client, max_align_ticks=4)
        self.rec = self.result.recording

    def test_abort_is_a_value_with_zero_rows(self) -> None:
        self.assertEqual(self.result.completed, 0)
        self.assertIn("align failed", self.result.abort_reason or "")
        self.assertTrue(self.result.metadata["aborted"])
        self.assertEqual(self.result.metadata["abort_reason"], self.result.abort_reason)
        self.assertEqual(self.result.metadata["n_ticks_planned"], N_TICKS)
        self.assertEqual(self.result.metadata["n_ticks_completed"], 0)
        self.assertEqual((len(self.rec), self.rec.q.shape), (0, (0, 7)))

    def test_align_block_records_the_failure(self) -> None:
        align = self.result.metadata["align"]
        self.assertEqual((align["ticks_used"], align["max_ticks"]), (4, 4))
        self.assertAlmostEqual(align["initial_error_rad"], 0.03, places=5)
        self.assertAlmostEqual(align["final_error_rad"], 0.03, places=5)
        self.assertGreater(align["final_error_rad"], align["tolerance_rad"])

    def test_only_preposition_actions_were_sent(self) -> None:
        self.assertEqual(len(self.client.actions), 4)
        for action in self.client.actions:
            np.testing.assert_allclose(action[:7], align_action(START_POSE), atol=1e-6)
            self.assertEqual(action[7], 0.0)

    def test_partial_recording_is_saved(self) -> None:
        out = recording.save(self.tmp / "failed", self.rec, self.result.metadata)
        meta = json.loads(out.with_suffix(".json").read_text())
        self.assertEqual(meta["n_ticks"], 0)
        self.assertTrue(meta["aborted"])
        self.assertEqual(meta["align"]["ticks_used"], 4)


class TestResetAborts(NeoRecordTestCase):
    def test_reset_client_exception(self) -> None:
        result = self.replay(FakeClient(law=True, fail_call=0))
        self.assertEqual(result.completed, 0)
        self.assertIn("reset: client failed", result.abort_reason or "")
        self.assertIn("RuntimeError", result.abort_reason or "")
        align = result.metadata["align"]
        self.assertEqual(align["ticks_used"], 0)
        self.assertIsNone(align["initial_error_rad"])

    def test_reset_tick_mismatch(self) -> None:
        result = self.replay(FakeClient(law=True, tick_offset=1))
        self.assertEqual(result.completed, 0)
        self.assertIn("reset: tick mismatch", result.abort_reason or "")
        self.assertEqual(len(result.recording), 0)

    def test_reset_non_finite_observation(self) -> None:
        bad = TARGET.copy()
        bad[2] = np.nan
        result = self.replay(FakeClient(positions=[bad]))
        self.assertEqual(result.completed, 0)
        self.assertIn("non-finite", result.abort_reason or "")

    def test_reset_station_warning_aborts(self) -> None:
        result = self.replay(FakeClient(law=True, warnings=[["reflex"]]))
        self.assertEqual(result.completed, 0)
        self.assertIn("reset: station warning: reflex", result.abort_reason or "")


class TestReplayAborts(NeoRecordTestCase):
    def test_tick_mismatch_mid_replay_keeps_prior_rows(self) -> None:
        client = FakeClient(law=True, tick_shift={1: 1})  # action 0's response reports tick 2, not 1
        result = self.replay(client, align=False)
        self.assertEqual(result.completed, 1)
        self.assertIn("tick 0: tick mismatch", result.abort_reason or "")
        np.testing.assert_array_equal(result.recording.tick, np.array([0]))

    def test_client_exception_mid_replay(self) -> None:
        result = self.replay(FakeClient(law=True, fail_call=3), align=False)
        self.assertEqual(result.completed, 2)
        self.assertIn("tick 2: client failed", result.abort_reason or "")
        out = recording.save(self.tmp / "partial", result.recording, result.metadata)
        loaded, meta = recording.load(out)
        self.assertEqual(len(loaded), 2)
        self.assertTrue(meta["aborted"])
        self.assertIn("tick 2: client failed", meta["abort_reason"])

    def test_non_finite_observation_mid_replay(self) -> None:
        bad = TARGET.copy()
        bad[4] = np.inf
        result = self.replay(FakeClient(positions=[TARGET, bad]), align=False)
        self.assertEqual(result.completed, 1)
        self.assertIn("tick 0: bad observation", result.abort_reason or "")

    def test_late_actions_counted_once_per_sent_action(self) -> None:
        client = FakeClient(law=True, warnings=[[], ["late_action", "late_action"], [], []])
        result = self.replay(client, align=False)
        self.assertEqual(result.completed, N_TICKS)
        self.assertEqual(result.metadata["late_actions"], 1)
        self.assertFalse(result.metadata["aborted"])

    def test_late_action_during_align_is_counted(self) -> None:
        client = FakeClient(law=True, q0=START_POSE, warnings=[[], ["late_action"]])
        result = self.replay(client)
        self.assertEqual(result.completed, N_TICKS)
        self.assertEqual(result.metadata["late_actions"], 1)

    def test_fatal_warning_mid_replay_aborts(self) -> None:
        result = self.replay(FakeClient(law=True, warnings=[[], ["reflex"]]), align=False)
        self.assertEqual(result.completed, 1)
        self.assertIn("tick 0: station warning: reflex", result.abort_reason or "")

    def test_fatal_warning_during_align_aborts(self) -> None:
        result = self.replay(FakeClient(law=True, q0=START_POSE, warnings=[[], ["reflex"]]))
        self.assertEqual(result.completed, 0)
        self.assertIn("align tick 0: station warning: reflex", result.abort_reason or "")
        self.assertEqual(result.metadata["align"]["ticks_used"], 0)


class TestTrackTarget(NeoRecordTestCase):
    """``--track-target`` sends a correction toward the reference absolute q_d."""

    def setUp(self) -> None:
        super().setUp()
        self.client = FakeClient(law=True)  # starts exactly at reference.q[0]
        self.result = self.replay(self.client, align=False, track_target=True)
        self.rec = self.result.recording

    def test_first_action_corrects_toward_the_reference_target(self) -> None:
        expected = (self.reference.q_d[0] - TARGET) / droid.ACTION_SCALE
        np.testing.assert_allclose(self.client.actions[0][:7], expected, atol=1e-6)
        np.testing.assert_allclose(self.rec.q_d[0], self.reference.q_d[0], atol=1e-6)

    def test_target_is_tracked_when_the_plant_follows_commands(self) -> None:
        np.testing.assert_allclose(self.rec.q_d, self.reference.q_d, atol=1e-6)
        self.assertLessEqual(self.result.metadata["target_tracking"]["max_target_error_rad"], 1e-6)

    def test_metadata_names_the_mode(self) -> None:
        self.assertEqual(self.result.metadata["replay_mode"], "track-target")
        self.assertFalse(self.result.metadata["aborted"])

    def test_target_tracking_does_not_change_velocity_replay_metadata(self) -> None:
        default = self.replay(FakeClient(law=True), align=False)
        self.assertEqual(default.metadata["replay_mode"], "velocity-action")
        self.assertNotIn("target_tracking", default.metadata)
