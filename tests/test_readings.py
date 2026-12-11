import math

import pytest

from rattle.models import EmptyWindow, SoundFeatures
from rattle.readings import ReadingStore
from tests.conftest import FakeClock


def rows(n: int, start_ms: float = 0.0, gravity=(0.0, 0.0, 9.8)) -> list[list[float]]:
    gx, gy, gz = gravity
    return [[start_ms + i * 1000 / 60, 0.0, 0.0, 9.8, gx, gy, gz] for i in range(n)]


def test_window_returns_last_n_seconds():
    clock = FakeClock()
    store = ReadingStore(clock)
    store.push_accel(rows(600))  # 10 s at 60 Hz
    w = store.window(2)
    assert 110 <= len(w.t_ms) <= 130


def test_window_empty_raises():
    store = ReadingStore(FakeClock())
    with pytest.raises(EmptyWindow):
        store.window(2)


def test_moved_after_tilt():
    clock = FakeClock()
    store = ReadingStore(clock)
    store.push_accel(rows(60))
    store.set_placement()
    epoch = store.placement_epoch
    g = 9.8
    tilt = (g * math.sin(math.radians(30)), 0.0, g * math.cos(math.radians(30)))
    store.push_accel(rows(60, start_ms=1000, gravity=tilt))
    assert store.moved()
    store.push_accel(rows(60, start_ms=2000, gravity=tilt))
    assert store.placement_epoch == epoch + 1


def test_sound_too_old_raises():
    clock = FakeClock()
    store = ReadingStore(clock)
    store.push_sound(SoundFeatures(peaks=[(50.0, 1.0)], level_dbfs=-30.0, received_ms=clock.now))
    clock.now += 5_000
    with pytest.raises(EmptyWindow):
        store.latest_sound(max_age_ms=2_000)


def test_disconnected_after_2s():
    clock = FakeClock()
    store = ReadingStore(clock)
    store.push_accel(rows(10))
    assert store.connected()
    clock.now += 2_500
    assert not store.connected()


def test_window_keeps_latest_contiguous_run():
    store = ReadingStore(FakeClock())
    store.push_accel(rows(60))  # 0..~983 ms
    store.push_accel(rows(60, start_ms=1500))  # 500 ms gap (throttled page)
    w = store.window(5)
    assert len(w.t_ms) == 60
    assert w.t_ms[0] >= 1500


def test_window_gap_check_is_what_splits(monkeypatch):
    from rattle import config

    monkeypatch.setattr(config, "GAP_MS", 10_000)
    store = ReadingStore(FakeClock())
    store.push_accel(rows(60))
    store.push_accel(rows(60, start_ms=1500))
    assert len(store.window(5).t_ms) == 120


def test_phone_reload_resets_buffer():
    clock = FakeClock()
    store = ReadingStore(clock)
    store.push_accel(rows(1800, start_ms=600_000))  # 30 s from the old page
    epoch = store.placement_epoch
    store.push_accel(rows(120, start_ms=1_000))  # page reloaded: clock restarted
    w = store.window(3)
    assert max(w.t_ms) < 10_000 and min(w.t_ms) >= 1_000
    assert store.placement_epoch == epoch + 1
