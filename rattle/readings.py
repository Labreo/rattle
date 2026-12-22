from collections import deque
from typing import Callable

import numpy as np

from rattle import config
from rattle.features import drift_deg
from rattle.models import AccelWindow, EmptyWindow, Reading, SoundFeatures

GRAVITY_AVG_ROWS = 30


class ReadingStore:
    """Live buffers from the phone plus every reading the agent has taken.

    Ages and connection state use the Mac clock (injected); the phone's own
    timestamps are used only to measure the sample rate and pick windows.
    """

    def __init__(self, clock: Callable[[], float]):
        self._clock = clock
        self._accel: deque[list[float]] = deque(maxlen=config.ACCEL_BUFFER_S * 200)
        self._last_accel_ms: float | None = None
        # The phone sends sound features every 500 ms; keep more than MAX_READ_S of them.
        self._sounds: deque[SoundFeatures] = deque(maxlen=(config.MAX_READ_S + 2) * 2)
        self._last_msg_ms: float | None = None
        self._ref_gravity: tuple[float, float, float] | None = None
        self._moved_flag = False
        self._readings: dict[str, Reading] = {}
        self.placement_epoch = 0

    def push_accel(self, rows: list[list[float]]) -> None:
        if not rows:
            return
        if self._accel and rows[0][0] < self._accel[-1][0]:
            # The phone page reloaded and its clock restarted: old rows can't share a window.
            self._accel.clear()
            self.placement_epoch += 1
        self._accel.extend(rows)
        self._last_accel_ms = self._clock()
        newest = self._accel[-1][0]
        while self._accel and self._accel[0][0] < newest - config.ACCEL_BUFFER_S * 1000:
            self._accel.popleft()
        self._last_msg_ms = self._clock()
        if self.moved() and not self._moved_flag:
            self._moved_flag = True
            self.placement_epoch += 1

    def push_sound(self, f: SoundFeatures) -> None:
        self._sounds.append(f)
        self._last_msg_ms = self._clock()

    def current_gravity(self) -> tuple[float, float, float]:
        if not self._accel:
            raise EmptyWindow("no accelerometer samples")
        tail = np.asarray([r[4:7] for r in list(self._accel)[-GRAVITY_AVG_ROWS:]], dtype=float)
        g = tail.mean(axis=0)
        return (float(g[0]), float(g[1]), float(g[2]))

    def set_placement(self) -> None:
        self._ref_gravity = self.current_gravity()
        self._moved_flag = False
        self.placement_epoch += 1

    def placed(self) -> bool:
        return self._ref_gravity is not None

    def drift_deg(self) -> float:
        if self._ref_gravity is None or not self._accel:
            return 0.0
        return drift_deg(self._ref_gravity, self.current_gravity())

    def moved(self) -> bool:
        return self.drift_deg() > config.MOVED_DEG

    def window(self, seconds: float) -> AccelWindow:
        if not self._accel:
            raise EmptyWindow("no accelerometer samples")
        rows = list(self._accel)
        newest = rows[-1][0]
        rows = [r for r in rows if r[0] >= newest - seconds * 1000]
        # Keep only the latest contiguous run: a gap means the page was throttled.
        start = 0
        for i in range(1, len(rows)):
            if rows[i][0] - rows[i - 1][0] > config.GAP_MS:
                start = i
        rows = rows[start:]
        if len(rows) < 4:
            raise EmptyWindow("too few contiguous samples")
        return AccelWindow(
            t_ms=[r[0] for r in rows],
            x=[r[1] for r in rows],
            y=[r[2] for r in rows],
            z=[r[3] for r in rows],
            gravity=self.current_gravity(),
        )

    def latest_sound(self, max_age_ms: float) -> SoundFeatures:
        if not self._sounds:
            raise EmptyWindow("no sound features")
        latest = self._sounds[-1]
        if self._clock() - latest.received_ms > max_age_ms:
            raise EmptyWindow("sound features too old")
        return latest

    def loudest_sound(self, seconds: float) -> SoundFeatures:
        """The loudest sound update received in the last `seconds`, by the Mac clock.

        A read covers its whole window: a beep that ends before the last update still counts.
        Falls back to the latest update (with a second of slack) when none arrived in the window.
        """
        cutoff = self._clock() - seconds * 1000
        in_window = [f for f in self._sounds if f.received_ms >= cutoff]
        if not in_window:
            return self.latest_sound(max_age_ms=seconds * 1000 + 1000)
        return max(in_window, key=lambda f: f.level_dbfs)

    def connected(self) -> bool:
        return self._last_msg_ms is not None and self._clock() - self._last_msg_ms <= config.DISCONNECTED_MS

    def last_accel_ms(self) -> float | None:
        return self._last_accel_ms

    def accel_age_ms(self) -> float | None:
        return None if self._last_accel_ms is None else self._clock() - self._last_accel_ms

    def last_message_ms(self) -> float | None:
        return self._last_msg_ms

    def now_ms(self) -> float:
        return self._clock()

    def record(self, r: Reading) -> None:
        self._readings[r.reading_id] = r

    def readings(self, conversation_id: str) -> list[Reading]:
        return [r for r in self._readings.values() if r.conversation_id == conversation_id]

    def get(self, reading_id: str) -> Reading | None:
        return self._readings.get(reading_id)
