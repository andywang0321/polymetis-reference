#!/usr/bin/env bash
# The proving command for this toolkit. Run from anywhere in the project.
set -euo pipefail
cd "$(dirname "$0")/.."

uv run ruff check polyref
uv run ruff format --check polyref
uv run ty check polyref
uv run python -m unittest discover -s polyref/tests -t .
