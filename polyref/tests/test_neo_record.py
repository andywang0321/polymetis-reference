"""Tests for the neodroid replay driver and the shared replay fakes.

Everything runs against a synthetic reference recording, a fake client and an
injected clock: no threepio, no station, no real time.  The replay-core tests
live in ``test_neo_replay.py`` and import the fakes defined here.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
from unittest import mock

import numpy as np

from polyref import droid, neo_record, recording

N_TICKS = 4
START_POSE = droid.RESET_JOINTS + np.array([0.03, -0.03, 0.0, 0.0, 0.0, 0.0, 0.0])
REFERENCE_META = {"mode": "hold", "created_at": "2026-12-03T00:00:00+00:00", "notes": "synthetic"}


def make_reference(n_ticks: int = N_TICKS) -> recording.Recording:
    """A synthetic reference: known velocities, phase ``hold``, a nan gripper tick.

    Tick 0 carries a velocity too: M2.1 replays action 0, it is not skipped.
    """
    tick = np.arange(n_ticks, dtype=np.int64)
    velocity = np.zeros((n_ticks, 7))
    velocity[:, 0] = 0.1 * (tick + 1)
    velocity[0, 1] = 0.9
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
        "observation/joint_velocity": np.full(7, 0.001 * tick, dtype=np.float32),
        "neodroid/tick": tick,
        "neodroid/t_capture_ns": 5_000 + tick,
    }


class FakeClient:
    """A fake station: scripted ``positions[i]`` per call, or the real DROID law.

    ``calls`` records each exchange: ``None`` for ``reset()``, the 8-wide
    action for a ``step()``.  ``tick_shift`` shifts the reported station tick
    for a chosen call index (to script a mismatch); ``fail_call`` raises there.
    """

    def __init__(
        self,
        positions: Sequence[np.ndarray] = (),
        q0: Optional[np.ndarray] = None,
        law: bool = False,
        warnings: Optional[Sequence[Sequence[str]]] = None,
        fail_call: Optional[int] = None,
        tick_offset: int = 0,
        tick_shift: Optional[Dict[int, int]] = None,
    ) -> None:
        self.positions = [np.asarray(position, dtype=np.float64) for position in positions]
        self.q = np.asarray(droid.RESET_JOINTS if q0 is None else q0, dtype=np.float64)
        self.law = law
        self.calls: List[Optional[List[float]]] = []
        self.scripted_warnings = [list(codes) for codes in (warnings or [])]
        self.fail_call = fail_call
        self.tick_offset = tick_offset
        self.tick_shift = dict(tick_shift or {})
        self._warnings: List[str] = []

    def __enter__(self) -> FakeClient:
        return self

    def __exit__(self, *exc_info: Any) -> None:
        return None

    @property
    def last_warnings(self) -> List[str]:
        warnings, self._warnings = self._warnings, []
        return warnings

    @property
    def actions(self) -> List[List[float]]:
        return [call for call in self.calls if call is not None]

    def reset(self) -> Dict[str, Any]:
        self.calls.append(None)
        return self._next()

    def step(self, action: Any) -> Dict[str, Any]:
        self.calls.append([float(value) for value in action])
        if self.law:
            self.q = self.q + droid.ACTION_SCALE * droid.normalize_velocity(np.asarray(action[:7]))
        return self._next()

    def _next(self) -> Dict[str, Any]:
        index = len(self.calls) - 1
        if self.fail_call == index:
            raise RuntimeError(f"station lost at call {index}")
        if index < len(self.scripted_warnings):
            self._warnings.extend(self.scripted_warnings[index])
        tick = index + self.tick_offset + self.tick_shift.get(index, 0)
        return observation(tick, self.q if self.law else self.positions[index])


class _Robot:
    """The fake ``threepio.Robot``: hands the scripted client to ``main``."""

    client: Optional[FakeClient] = None

    def __init__(self, host: str, port: int, rate: float = 0.0, timeout: float = 0.0) -> None:
        self.args = (host, port, rate, timeout)

    def __enter__(self) -> FakeClient:
        client = type(self).client
        assert client is not None
        return client

    def __exit__(self, *exc_info: Any) -> None:
        return None


def install_threepio(client: FakeClient) -> Any:
    """Patch a fake ``threepio`` module in for one CLI run."""
    module = types.ModuleType("threepio")
    vars(module)["Robot"] = type("Robot", (_Robot,), {"client": client})
    return mock.patch.dict(sys.modules, {"threepio": module})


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

    def config(self, **overrides: Any) -> neo_record.ReplayConfig:
        values: Dict[str, Any] = {"reference_path": "reference.npz", "out": "neo", "clock": StepClock()}
        values.update(overrides)
        return neo_record.ReplayConfig(**values)

    def replay(self, client: FakeClient, **overrides: Any) -> neo_record.ReplayResult:
        config = self.config(**overrides)
        meta = neo_record._metadata_seed(config, self.reference_meta)
        return neo_record.replay(self.loaded_reference, meta, client, config)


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


class TestConfigAndCli(unittest.TestCase):
    def test_config_defaults(self) -> None:
        config = neo_record.ReplayConfig("ref.npz", "out")
        self.assertEqual((config.host, config.port), ("127.0.0.1", 9090))
        self.assertEqual(config.rate_hz, droid.CONTROL_HZ)
        self.assertEqual((config.timeout_s, config.notes), (30.0, ""))
        self.assertEqual((config.align, config.align_tolerance_rad, config.max_align_ticks), (True, 0.005, 60))
        self.assertIsInstance(config.clock(), int)

    def test_parser_maps_flags_to_config(self) -> None:
        parser = neo_record.build_parser()
        defaults = neo_record._config_from_args(parser.parse_args(["--ref", "r.npz", "--out", "o"]))
        self.assertEqual((defaults.align, defaults.align_tolerance_rad, defaults.max_align_ticks), (True, 0.005, 60))
        custom = neo_record._config_from_args(
            parser.parse_args(
                [
                    "--ref",
                    "r.npz",
                    "--out",
                    "o",
                    "--no-align",
                    "--align-tolerance",
                    "0.01",
                    "--max-align-ticks",
                    "7",
                    "--track-target",
                ]
            )
        )
        self.assertEqual((custom.align, custom.align_tolerance_rad, custom.max_align_ticks), (False, 0.01, 7))
        self.assertTrue(custom.track_target)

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

    def test_bad_align_options_exit_two(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()) as stderr:
            code = neo_record.main(["--ref", "r.npz", "--out", "o", "--align-tolerance", "0"])
        self.assertEqual(code, 2)
        self.assertIn("--align-tolerance", stderr.getvalue())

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

    def test_cli_aligns_then_replays(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            save_reference(Path(tmp), make_reference())
            client = FakeClient(law=True, q0=START_POSE)
            out = Path(tmp) / "neo"
            with install_threepio(client), contextlib.redirect_stdout(io.StringIO()):
                code = neo_record.main(["--ref", str(Path(tmp) / "reference.npz"), "--out", str(out), "--yes"])
            self.assertEqual(code, 0)
            loaded, meta = recording.load(out)
        self.assertEqual(len(loaded), N_TICKS)
        self.assertEqual(meta["align"]["ticks_used"], 1)
        self.assertFalse(meta["aborted"])

    def test_cli_align_failure_exits_four(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            save_reference(Path(tmp), make_reference())
            client = FakeClient(positions=[START_POSE] * 10)
            out = Path(tmp) / "neo"
            with install_threepio(client), contextlib.redirect_stdout(io.StringIO()):
                code = neo_record.main(
                    ["--ref", str(Path(tmp) / "reference.npz"), "--out", str(out), "--yes", "--max-align-ticks", "3"]
                )
            self.assertEqual(code, 4)
            meta = json.loads((Path(tmp) / "neo.json").read_text())
        self.assertTrue(meta["aborted"])
        self.assertIn("align failed", meta["abort_reason"])
        self.assertEqual(meta["n_ticks"], 0)
        self.assertEqual(meta["align"]["ticks_used"], 3)
