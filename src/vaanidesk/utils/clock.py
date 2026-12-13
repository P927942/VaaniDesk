"""Clocks. Wall-clock is injectable so evals are deterministic ("today" is fixed)."""

from __future__ import annotations

import time
from datetime import datetime
from zoneinfo import ZoneInfo


def mono_ms() -> float:
    """Monotonic milliseconds - use for all latency measurement."""
    return time.perf_counter() * 1000.0


class Clock:
    def __init__(self, tz: str = "Asia/Kolkata"):
        self.tz = ZoneInfo(tz)

    def now(self) -> datetime:
        return datetime.now(self.tz)


class FixedClock(Clock):
    def __init__(self, fixed: datetime, tz: str = "Asia/Kolkata"):
        super().__init__(tz)
        # Express the fixed instant in the business timezone (accepts naive or offset datetimes).
        self._fixed = fixed.replace(tzinfo=self.tz) if fixed.tzinfo is None else fixed.astimezone(self.tz)

    def now(self) -> datetime:
        return self._fixed
