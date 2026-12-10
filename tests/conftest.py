import math
import os

os.environ.setdefault("SENTRY_AGENT_HINTS", "0")

import pytest

from rattle.readings import ReadingStore


class FakeClock:
    def __init__(self, now: float = 1_000_000.0):
        self.now = now

    def __call__(self) -> float:
        return self.now


def vib_rows(seconds: float = 5, freq_hz: float = 12.0, rate_hz: float = 60.0, start_ms: float = 0.0):
    n = int(seconds * rate_hz)
    return [
        [start_ms + i * 1000 / rate_hz, 0.0, 0.0, 9.8 + 0.3 * math.sin(2 * math.pi * freq_hz * i / rate_hz), 0.0, 0.0, 9.8]
        for i in range(n)
    ]


async def no_sleep(_seconds: float) -> None:
    return None


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def store(clock):
    s = ReadingStore(clock)
    s.push_accel(vib_rows())
    s.set_placement()
    return s
