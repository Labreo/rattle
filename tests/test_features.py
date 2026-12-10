import math
import random

import pytest

from rattle.features import drift_deg, measured_rate_hz, spectral_peaks, vibration_features
from rattle.models import AccelWindow, EmptyWindow


def sine(freq_hz: float, rate_hz: float, seconds: float, amp: float = 1.0) -> list[float]:
    n = int(rate_hz * seconds)
    return [amp * math.sin(2 * math.pi * freq_hz * i / rate_hz) for i in range(n)]


def stamps(rate_hz: float, n: int, jitter_ms: float = 0.0, seed: int = 1) -> list[float]:
    rng = random.Random(seed)
    return [i * 1000.0 / rate_hz + rng.uniform(-jitter_ms, jitter_ms) for i in range(n)]


def test_rate_from_jittered_timestamps():
    assert abs(measured_rate_hz(stamps(60, 300, jitter_ms=2)) - 60) < 1


def test_rate_ignores_gap():
    t = stamps(60, 300)
    t = t[:150] + [x + 500 for x in t[150:]]
    assert abs(measured_rate_hz(t) - 60) < 1


def test_peak_12hz():
    peaks = spectral_peaks(sine(12, 60, 5), 60)
    assert abs(peaks[0][0] - 12) < 0.5


def test_50hz_aliases_to_10hz_at_60hz():
    peaks = spectral_peaks(sine(50, 60, 5), 60)
    assert abs(peaks[0][0] - 10) < 0.5


def test_nyquist_is_half_measured_rate():
    z = [9.8 + v for v in sine(12, 60, 5, amp=0.3)]
    n = len(z)
    w = AccelWindow(t_ms=stamps(60, n, jitter_ms=1), x=[0.0] * n, y=[0.0] * n, z=z, gravity=(0.0, 0.0, 9.8))
    f = vibration_features(w)
    assert f.nyquist_hz == f.rate_hz / 2
    assert abs(f.peaks[0][0] - 12) < 0.5


def test_drift():
    assert drift_deg((0, 0, 9.8), (0, 0, 9.8)) < 0.5
    assert abs(drift_deg((0, 0, 9.8), (9.8, 0, 0)) - 90) < 0.5


def test_empty_window_raises():
    w = AccelWindow(t_ms=[], x=[], y=[], z=[], gravity=(0.0, 0.0, 9.8))
    with pytest.raises(EmptyWindow):
        vibration_features(w)
