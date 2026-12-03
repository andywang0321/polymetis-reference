"""A clock boundary, so the session loop can be tested without sleeping.

The session takes a ``Clock`` instead of calling ``time`` directly.  The
production implementation reads the monotonic clock and sleeps; the test
implementation advances a counter, so a 20 s recording runs in microseconds
and the recorded timestamps are exact.
"""

from __future__ import annotations

import time
from typing import Protocol


class Clock(Protocol):
    def now_ns(self) -> int:
        """Monotonic time in nanoseconds."""
        ...

    def sleep_ns(self, duration_ns: int) -> None:
        """Sleep for a non-negative duration."""
        ...


class SystemClock:
    """Wall-clock implementation used on the robot."""

    def now_ns(self) -> int:
        return time.monotonic_ns()

    def sleep_ns(self, duration_ns: int) -> None:
        if duration_ns > 0:
            time.sleep(duration_ns / 1e9)


class FakeClock:
    """Deterministic clock for tests: sleeping advances time exactly."""

    def __init__(self, start_ns: int = 0) -> None:
        self._now_ns = start_ns

    def now_ns(self) -> int:
        return self._now_ns

    def sleep_ns(self, duration_ns: int) -> None:
        if duration_ns > 0:
            self._now_ns += duration_ns

    def advance_ns(self, duration_ns: int) -> None:
        self._now_ns += duration_ns
