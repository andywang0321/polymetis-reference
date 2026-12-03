"""Architecture tests: the budgets and boundaries the code claims to keep.

A convention that is not a test is a suggestion.  These tests enforce the
file/function budgets and the purity of the modules that must stay testable
without a clock or a robot.
"""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
MAX_FILE_LINES = 300
MAX_FUNCTION_LINES = 30
PURE_MODULES = ("droid.py", "law.py", "streams.py", "smooth.py", "replay.py", "stream_factory.py")
FORBIDDEN_IN_PURE = {"time", "random", "socket", "subprocess"}


def python_files() -> list:
    return sorted(path for path in PACKAGE.rglob("*.py") if "__pycache__" not in path.parts)


class TestFileBudget(unittest.TestCase):
    def test_files_stay_within_budget(self) -> None:
        for path in python_files():
            lines = len(path.read_text().splitlines())
            self.assertLessEqual(lines, MAX_FILE_LINES, f"{path.relative_to(PACKAGE)} has {lines} lines")


class TestFunctionBudget(unittest.TestCase):
    def test_public_functions_stay_within_budget(self) -> None:
        for path in python_files():
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                if node.name.startswith("_"):
                    continue
                assert node.end_lineno is not None
                size = node.end_lineno - node.lineno + 1
                self.assertLessEqual(size, MAX_FUNCTION_LINES, f"{path.name}:{node.name} has {size} lines")


class TestPurity(unittest.TestCase):
    def test_pure_modules_do_not_import_entropy(self) -> None:
        for name in PURE_MODULES:
            tree = ast.parse((PACKAGE / name).read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imported = {alias.name.split(".")[0] for alias in node.names}
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imported = {node.module.split(".")[0]}
                else:
                    continue
                self.assertFalse(
                    imported & FORBIDDEN_IN_PURE,
                    f"{name} imports {imported & FORBIDDEN_IN_PURE}; keep it pure and pass it in",
                )


if __name__ == "__main__":
    unittest.main()
