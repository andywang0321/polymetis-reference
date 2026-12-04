"""Criteria defaults, JSON overrides, and verdict evaluation tests."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from polyref import droid
from polyref.compare import DEFAULT_CRITERIA, CompareOptions, compare, evaluate, load_criteria
from polyref.recording import Recording


def make_recording(n_ticks: int = 20) -> Recording:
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
        tau_computed=np.zeros((n_ticks, 7)),
    )


class TestDefaults(unittest.TestCase):
    def test_default_criteria_are_the_six_frozen_keys(self) -> None:
        self.assertEqual(
            DEFAULT_CRITERIA,
            {
                "max_abs_q_rad": 0.02,
                "rms_q_rad": 0.005,
                "max_abs_qd_rad": 0.02,
                "rate_tolerance_hz": 0.2,
                "max_late_actions": 0,
                "require_no_abort": True,
            },
        )

    def test_no_override_returns_a_copy_without_problems(self) -> None:
        criteria, problems = load_criteria()
        self.assertEqual(problems, [])
        self.assertEqual(criteria, DEFAULT_CRITERIA)
        self.assertIsNot(criteria, DEFAULT_CRITERIA)


class TestLoadCriteria(unittest.TestCase):
    def _load(self, payload) -> tuple:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "criteria.json"
            path.write_text(payload if isinstance(payload, str) else json.dumps(payload))
            return load_criteria(path)

    def test_valid_override_merges_over_defaults(self) -> None:
        criteria, problems = self._load({"rms_q_rad": 0.02, "require_no_abort": False})
        self.assertEqual(problems, [])
        self.assertEqual(criteria["rms_q_rad"], 0.02)
        self.assertFalse(criteria["require_no_abort"])
        self.assertEqual(criteria["max_abs_q_rad"], DEFAULT_CRITERIA["max_abs_q_rad"])

    def test_malformed_json_is_a_problem(self) -> None:
        criteria, problems = self._load("{oops")
        self.assertEqual(len(problems), 1)
        self.assertIn("could not load criteria", problems[0])
        self.assertEqual(criteria, DEFAULT_CRITERIA)

    def test_non_object_root_is_a_problem(self) -> None:
        _, problems = self._load([0.1, 0.2])
        self.assertEqual(len(problems), 1)
        self.assertIn("must contain a JSON object", problems[0])

    def test_unknown_key_is_a_problem(self) -> None:
        criteria, problems = self._load({"max_abs_q": 0.02})
        self.assertEqual(len(problems), 1)
        self.assertIn("unknown criteria key", problems[0])
        self.assertEqual(criteria, DEFAULT_CRITERIA)

    def test_bad_thresholds_are_problems(self) -> None:
        _, problems = self._load(
            {"rms_q_rad": "small", "max_abs_qd_rad": -1, "max_late_actions": 1.5, "require_no_abort": 1}
        )
        self.assertEqual(len(problems), 4)
        self.assertTrue(any("must be a number" in problem for problem in problems))
        self.assertTrue(any("positive finite" in problem for problem in problems))
        self.assertTrue(any("non-negative integer" in problem for problem in problems))
        self.assertTrue(any("must be a boolean" in problem for problem in problems))

    def test_non_finite_threshold_is_a_problem(self) -> None:
        _, problems = self._load('{"rate_tolerance_hz": NaN}')
        self.assertEqual(len(problems), 1)
        self.assertIn("positive finite", problems[0])

    def test_missing_file_is_a_problem(self) -> None:
        criteria, problems = load_criteria("/nonexistent/criteria.json")
        self.assertEqual(len(problems), 1)
        self.assertIn("could not load criteria", problems[0])
        self.assertEqual(criteria, DEFAULT_CRITERIA)


class TestEvaluate(unittest.TestCase):
    def test_passing_pair(self) -> None:
        verdict = evaluate(compare(make_recording(), make_recording()))
        self.assertTrue(verdict["pass"])
        self.assertEqual(set(verdict["checks"]), set(DEFAULT_CRITERIA))
        for check in verdict["checks"].values():
            self.assertEqual(set(check), {"ok", "value", "threshold"})
        json.dumps(verdict)  # must be JSON-serialisable

    def test_divergence_failure(self) -> None:
        replacement = make_recording()
        replacement.q = replacement.q + 0.01
        verdict = evaluate(compare(make_recording(), replacement))
        self.assertFalse(verdict["pass"])
        self.assertFalse(verdict["checks"]["rms_q_rad"]["ok"])
        self.assertTrue(verdict["checks"]["max_abs_q_rad"]["ok"])

    def test_value_at_threshold_is_marginal_pass(self) -> None:
        replacement = make_recording()
        replacement.q = replacement.q.copy()
        replacement.q[5, 0] += 0.02
        verdict = evaluate(compare(make_recording(), replacement))
        self.assertTrue(verdict["checks"]["max_abs_q_rad"]["ok"])
        self.assertEqual(verdict["checks"]["max_abs_q_rad"]["value"], 0.02)
        self.assertTrue(verdict["pass"])

    def test_value_just_above_threshold_fails(self) -> None:
        replacement = make_recording()
        replacement.q = replacement.q.copy()
        replacement.q[5, 0] += 0.0201
        verdict = evaluate(compare(make_recording(), replacement))
        self.assertFalse(verdict["checks"]["max_abs_q_rad"]["ok"])
        self.assertFalse(verdict["pass"])

    def test_partial_override_relaxes_a_check(self) -> None:
        replacement = make_recording()
        replacement.q = replacement.q.copy()
        replacement.q[5, 0] += 0.03
        comparison = compare(make_recording(), replacement)
        self.assertFalse(evaluate(comparison)["checks"]["max_abs_q_rad"]["ok"])
        relaxed = evaluate(comparison, {"max_abs_q_rad": 0.5})
        self.assertTrue(relaxed["checks"]["max_abs_q_rad"]["ok"])
        self.assertEqual(relaxed["thresholds"]["max_abs_q_rad"], 0.5)
        self.assertEqual(relaxed["thresholds"]["rms_q_rad"], DEFAULT_CRITERIA["rms_q_rad"])

    def test_abort_fails_only_when_required(self) -> None:
        aborted = CompareOptions(ref_meta={"aborted": True, "abort_reason": "tick mismatch"})
        verdict = evaluate(compare(make_recording(), make_recording(), aborted))
        self.assertFalse(verdict["checks"]["require_no_abort"]["ok"])
        self.assertFalse(verdict["pass"])
        lenient = evaluate(compare(make_recording(), make_recording(), aborted), {"require_no_abort": False})
        self.assertTrue(lenient["checks"]["require_no_abort"]["ok"])

    def test_late_actions_use_replacement_metadata(self) -> None:
        late = CompareOptions(new_meta={"late_actions": 2})
        verdict = evaluate(compare(make_recording(), make_recording(), late))
        self.assertFalse(verdict["checks"]["max_late_actions"]["ok"])
        self.assertEqual(verdict["checks"]["max_late_actions"]["value"], 2)
        missing = evaluate(compare(make_recording(), make_recording()))
        self.assertTrue(missing["checks"]["max_late_actions"]["ok"])
        self.assertEqual(missing["checks"]["max_late_actions"]["value"], 0)

    def test_no_torque_checks(self) -> None:
        verdict = evaluate(compare(make_recording(), make_recording()))
        self.assertEqual(set(verdict["checks"]), set(DEFAULT_CRITERIA))


if __name__ == "__main__":
    unittest.main()
