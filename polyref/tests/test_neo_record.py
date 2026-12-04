"""Tests for the neodroid replay recorder (``polyref.neo_record``).

Everything here runs against a synthetic reference recording, a scripted fake
client and an injected clock: no threepio, no station, no real time.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from polyref import droid, neo_record, recording

N_TICKS = 4
REFERENCE_META = {"mode": "hold", "created_at": "2026-12-03T00:00:00+00:00", "notes": "synthetic"}


def make_reference(n_ticks: int = N_TICKS) -> recording.Recording:
    """A synthetic reference: known velocities, phase ``hold``, a nan gripper tick."""
    tick = np.arange(n_ticks, dtype=np.int64)
    velocity = np.zeros((n_ticks, 7))
    velocity[:, 0] = 0.1 * (tick + 1)
    velocity[0, 1] = 0.9  # never replayed: tick 0 is the reset target
    q = np.tile(droid.RESET_JOINTS, (n_ticks, 1))
    gripper = np.full(n_ticks, np.nan)
    if n_ticks > 1:
        gripper[1] = 0.5
    return recording.Recording(
        tick=tick,
        phase=np.array(["hold"] * n_ticks),
        t_loop_ns=tick * 66_666_667,
        q=q,
        dq=np.zeros((n_ticks, 7)),
        q_d=q + 0.01,
        v_action=velocity,
        gripper=gripper,
    )


def save_reference(directory: Path, reference: recording.Recording) -> Path:
    return recording.save(directory / "reference", reference, dict(REFERENCE_META))


def seed_meta(reference_meta: Dict[str, Any]) -> Dict[str, Any]:
    return neo_record._metadata_seed(neo_record.ReplayConfig("reference.npz", "neo"), reference_meta)


class StepClock:
    """Deterministic clock: every call advances by a fixed step."""

    def __init__(self, step_ns: int = 1_000_000) -> None:
        self.now_ns, self.step_ns = 1_000_000_000, step_ns

    def __call__(self) -> int:
        self.now_ns += self.step_ns
        return self.now_ns


def observation(tick: int, q: np.ndarray) -> Dict[str, Any]:
    return {
        "observation/joint_position": np.asarray(q, dtype=np.float32),
        "observation/joint_velocity": np.full(7, 0.01 * tick, dtype=np.float32),
        "neodroid/tick": tick,
        "neodroid/t_capture_ns": 5_000 + tick,
    }


class FakeClient:
    """A scripted neodroid client: ``reset`` plus one ``step`` per call."""

    def __init__(self, q: np.ndarray, warnings: Optional[Sequence[Sequence[str]]] = None) -> None:
        self.q = np.asarray(q, dtype=np.float64)
        self.calls: List[Optional[List[float]]] = []
        self.scripted_warnings = [list(codes) for codes in (warnings or [])]
        self._warnings: List[str] = []
        self.fail_tick: Optional[int] = None
        self.tick_offset = 0

    @property
    def last_warnings(self) -> List[str]:
        warnings, self._warnings = self._warnings, []
        return warnings

    def reset(self) -> Dict[str, Any]:
        self.calls.append(None)
        return self._next(0)

    def step(self, action: Any) -> Dict[str, Any]:
        self.calls.append([float(value) for value in action])
        return self._next(len(self.calls) - 1)

    def _next(self, tick: int) -> Dict[str, Any]:
        if self.fail_tick == tick:
            raise RuntimeError(f"station lost at tick {tick}")
        if tick < len(self.scripted_warnings):
            self._warnings.extend(self.scripted_warnings[tick])
        return observation(tick + self.tick_offset, self.q[tick])


class NeoRecordTestCase(unittest.TestCase):
    """Base: a ``reference.npz`` in a temporary directory, loaded as the driver does."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.reference = make_reference()
        save_reference(self.tmp, self.reference)
        loaded = neo_record.load_reference(self.tmp / "reference.npz")
        assert not isinstance(loaded, neo_record.ReferenceFault)
        self.loaded_reference, self.reference_meta = loaded

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def replay(self, client: FakeClient) -> neo_record.ReplayResult:
        return neo_record.replay(self.loaded_reference, seed_meta(self.reference_meta), client, StepClock())


class TestLoadReference(NeoRecordTestCase):
    def test_round_trip_and_provenance(self) -> None:
        meta = self.reference_meta
        self.assertEqual(len(self.loaded_reference), N_TICKS)
        np.testing.assert_allclose(self.loaded_reference.v_action, self.reference.v_action)
        self.assertEqual(meta["mode"], "hold")
        self.assertEqual(meta["created_at"], REFERENCE_META["created_at"])
        self.assertEqual(meta["n_ticks"], N_TICKS)
        self.assertTrue(str(meta["path"]).endswith("reference.npz"))
        self.assertEqual(meta["sha256"], hashlib.sha256((self.tmp / "reference.npz").read_bytes()).hexdigest())

    def test_missing_file_is_a_fault(self) -> None:
        self.assertIsInstance(neo_record.load_reference(self.tmp / "absent.npz"), neo_record.ReferenceFault)


class TestReplayCompleted(NeoRecordTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.q = np.tile(droid.RESET_JOINTS, (N_TICKS, 1)) + 0.01 * np.arange(N_TICKS)[:, None]
        self.client = FakeClient(self.q)
        self.result = self.replay(self.client)
        self.rec = self.result.recording

    def test_outcome_is_complete(self) -> None:
        self.assertEqual(self.result.completed, N_TICKS)
        self.assertEqual(self.result.planned, N_TICKS)
        self.assertIsNone(self.result.abort_reason)
        self.assertFalse(self.result.metadata["aborted"])
        self.assertEqual(self.result.metadata["n_ticks_completed"], N_TICKS)
        self.assertEqual(self.result.metadata["late_actions"], 0)

    def test_tick_zero_alignment(self) -> None:
        self.assertIsNone(self.client.calls[0])
        np.testing.assert_array_equal(self.rec.tick, np.arange(N_TICKS))
        np.testing.assert_allclose(self.rec.v_action[0], np.zeros(7))
        np.testing.assert_array_equal(self.rec.phase, np.array(["hold"] * N_TICKS))
        np.testing.assert_allclose(self.rec.q[0], self.q[0])
        np.testing.assert_allclose(self.rec.q_d[0], self.q[0])

    def test_actions_use_reference_velocities_and_gripper(self) -> None:
        actions = {tick: call for tick, call in enumerate(self.client.calls) if call is not None}
        for tick in range(1, N_TICKS):
            np.testing.assert_allclose(actions[tick][:7], self.reference.v_action[tick])
        self.assertEqual(actions[1][7], 0.5)
        for tick in (2, 3):
            self.assertEqual(actions[tick][7], 0.0)  # nan freed by the reference

    def test_target_derivation(self) -> None:
        for tick in range(1, N_TICKS):
            expected = self.q[tick - 1] + droid.ACTION_SCALE * droid.normalize_velocity(self.reference.v_action[tick])
            np.testing.assert_allclose(self.rec.q_d[tick], expected)

    def test_columns_and_omitted_torques(self) -> None:
        np.testing.assert_allclose(self.rec.q, self.q)
        assert self.rec.t_send_start_ns is not None
        np.testing.assert_allclose(self.rec.t_loop_ns, self.rec.t_send_start_ns)
        self.assertTrue(bool(np.all(np.diff(self.rec.t_send_end_ns) > 0)))
        self.assertTrue(bool(np.all(self.rec.command_ok)))
        np.testing.assert_array_equal(self.rec.error_code, np.zeros(N_TICKS, dtype=np.int32))
        self.assertIsNone(self.rec.tau_computed)
        self.assertIsNone(self.rec.latency_ms)
        self.assertIsNone(self.rec.tau_measured)

    def test_metadata_and_schema_round_trip(self) -> None:
        out = self.tmp / "neo"
        npz = recording.save(out, self.rec, self.result.metadata)
        loaded, meta = recording.load(npz)
        self.assertEqual(meta["schema_version"], 1)
        self.assertEqual(meta["n_ticks"], N_TICKS)
        self.assertEqual(meta["mode"], "replay-neodroid")
        self.assertEqual(meta["station"], {"host": "127.0.0.1", "port": 9090})
        self.assertEqual(meta["rate_hz"], droid.CONTROL_HZ)
        self.assertEqual(meta["n_ticks_planned"], N_TICKS)
        self.assertFalse(meta["aborted"])
        self.assertIsNone(meta["abort_reason"])
        self.assertEqual(meta["reference"]["mode"], "hold")
        self.assertEqual(meta["reference"]["sha256"], self.reference_meta["sha256"])
        self.assertEqual(set(meta["environment"]), {"python", "numpy", "platform"})
        self.assertIsInstance(meta["created_at"], str)
        np.testing.assert_allclose(loaded.q_d, self.rec.q_d)


class TestReplayAborts(NeoRecordTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.q = np.tile(droid.RESET_JOINTS, (N_TICKS, 1))

    def test_client_exception_saves_partial_recording(self) -> None:
        client = FakeClient(self.q)
        client.fail_tick = 1
        result = self.replay(client)
        self.assertEqual(result.completed, 1)
        self.assertIn("client failed", result.abort_reason or "")
        self.assertIn("RuntimeError", result.abort_reason or "")
        self.assertTrue(result.metadata["aborted"])
        self.assertEqual(result.metadata["n_ticks_planned"], N_TICKS)
        out = recording.save(self.tmp / "partial", result.recording, result.metadata)
        loaded, meta = recording.load(out)
        self.assertEqual(len(loaded), 1)
        self.assertTrue(meta["aborted"])
        self.assertIn("client failed", meta["abort_reason"])

    def test_tick_mismatch_aborts(self) -> None:
        client = FakeClient(self.q)
        client.tick_offset = 1
        result = self.replay(client)
        self.assertEqual(result.completed, 0)
        self.assertIn("tick mismatch", result.abort_reason or "")
        self.assertEqual(len(result.recording), 0)
        self.assertEqual(result.recording.q.shape, (0, 7))
        self.assertEqual(result.metadata["abort_reason"], result.abort_reason)

    def test_non_finite_observation_aborts(self) -> None:
        q = self.q.copy()
        q[0, 2] = np.nan
        result = self.replay(FakeClient(q))
        self.assertEqual(result.completed, 0)
        self.assertIn("non-finite", result.abort_reason or "")
        self.assertTrue(result.metadata["aborted"])

    def test_late_actions_are_counted_not_fatal(self) -> None:
        client = FakeClient(self.q, warnings=[[], ["late_action", "late_action"], [], []])
        result = self.replay(client)
        self.assertEqual(result.completed, N_TICKS)
        self.assertIsNone(result.abort_reason)
        self.assertEqual(result.metadata["late_actions"], 1)
        self.assertFalse(result.metadata["aborted"])

    def test_other_station_warning_aborts(self) -> None:
        client = FakeClient(self.q, warnings=[[], [], ["reflex"], []])
        result = self.replay(client)
        self.assertEqual(result.completed, 3)
        self.assertIn("reflex", result.abort_reason or "")
        self.assertTrue(result.metadata["aborted"])


class TestConfigAndCli(unittest.TestCase):
    def test_config_defaults(self) -> None:
        config = neo_record.ReplayConfig("ref.npz", "out")
        self.assertEqual((config.host, config.port), ("127.0.0.1", 9090))
        self.assertEqual(config.rate_hz, droid.CONTROL_HZ)
        self.assertEqual((config.timeout_s, config.notes), (30.0, ""))

    def test_no_threepio_import_at_module_import(self) -> None:
        self.assertNotIn("threepio", sys.modules)
        self.assertNotIn("threepio", vars(neo_record))

    def test_missing_reference_returns_three(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()) as stderr:
            code = neo_record.main(["--ref", str(Path(tmp) / "absent.npz"), "--out", str(Path(tmp) / "out")])
        self.assertEqual(code, 3)
        self.assertIn("not found", stderr.getvalue())

    def test_usage_error_exits_two(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
            neo_record.main(["--out", "out"])
        self.assertEqual(raised.exception.code, 2)

    @unittest.skipIf(importlib.util.find_spec("threepio") is not None, "threepio is installed")
    def test_missing_threepio_returns_two(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            save_reference(Path(tmp), make_reference())
            with contextlib.redirect_stderr(io.StringIO()) as stderr:
                code = neo_record.main(
                    ["--ref", str(Path(tmp) / "reference.npz"), "--out", str(Path(tmp) / "out"), "--yes"]
                )
        self.assertEqual(code, 2)
        self.assertIn("threepio", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
