"""Tests for the reference recorder's CLI-only helpers."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from polyref import cli, droid


class TestStartJoints(unittest.TestCase):
    def test_default_is_the_droid_reset_pose(self) -> None:
        pose = cli.parse_start_joints(None)
        assert isinstance(pose, np.ndarray)
        np.testing.assert_allclose(pose, droid.RESET_JOINTS)

    def test_inline_json(self) -> None:
        pose = cli.parse_start_joints(json.dumps(droid.RESET_JOINTS.tolist()))
        assert isinstance(pose, np.ndarray)
        np.testing.assert_allclose(pose, droid.RESET_JOINTS)

    def test_json_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "start.json"
            path.write_text(json.dumps(droid.RESET_JOINTS.tolist()))
            pose = cli.parse_start_joints(str(path))
        assert isinstance(pose, np.ndarray)
        np.testing.assert_allclose(pose, droid.RESET_JOINTS)

    def test_bad_values_are_problem_strings(self) -> None:
        self.assertIsInstance(cli.parse_start_joints("[1, 2]"), str)
        self.assertIsInstance(cli.parse_start_joints("[0, 0, 0, 0, 0, 0, 0]"), str)
        self.assertIsInstance(cli.parse_start_joints("not json"), str)


class TestParser(unittest.TestCase):
    def test_large_stream_flags_reach_the_prepared_stream(self) -> None:
        args = cli.build_parser().parse_args(
            [
                "--mode",
                "smooth",
                "--duration",
                "30",
                "--smooth-amplitude-scale",
                "4",
                "--smooth-frequency-scale",
                "2",
                "--step-amplitude",
                "0.2",
            ]
        )
        request = cli._request_from(args)
        self.assertEqual((request.smooth_amplitude_scale, request.smooth_frequency_scale), (4.0, 2.0))
        self.assertEqual(request.step_amplitude_rad, 0.2)


if __name__ == "__main__":
    unittest.main()
