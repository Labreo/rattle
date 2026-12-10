import math

import numpy as np

from rattle.models import AccelWindow, EmptyWindow, VibrationFeatures


def measured_rate_hz(t_ms: list[float]) -> float:
    """Sample rate from timestamps: 1000 / median interval, so gaps don't skew it."""
    if len(t_ms) < 2:
        raise EmptyWindow("need at least two timestamps")
    intervals = np.diff(np.asarray(t_ms, dtype=float))
    intervals = intervals[intervals > 0]
    if intervals.size == 0:
        raise EmptyWindow("timestamps do not advance")
    return 1000.0 / float(np.median(intervals))


def _spectrum(samples: np.ndarray, rate_hz: float) -> tuple[np.ndarray, np.ndarray]:
    centred = samples - samples.mean()
    mags = np.abs(np.fft.rfft(centred * np.hanning(len(centred))))
    freqs = np.fft.rfftfreq(len(centred), d=1.0 / rate_hz)
    return freqs, mags


def _top_peaks(freqs: np.ndarray, mags: np.ndarray, k: int) -> list[tuple[float, float]]:
    found = [
        (float(freqs[i]), float(mags[i]))
        for i in range(1, len(mags))  # skip the DC bin
        if mags[i] >= mags[i - 1] and (i + 1 == len(mags) or mags[i] >= mags[i + 1]) and mags[i] > 0
    ]
    return sorted(found, key=lambda p: p[1], reverse=True)[:k]


def spectral_peaks(samples: list[float], rate_hz: float, k: int = 3) -> list[tuple[float, float]]:
    if len(samples) < 4:
        raise EmptyWindow("too few samples for a spectrum")
    freqs, mags = _spectrum(np.asarray(samples, dtype=float), rate_hz)
    return _top_peaks(freqs, mags, k)


def vibration_features(w: AccelWindow) -> VibrationFeatures:
    if len(w.t_ms) < 4:
        raise EmptyWindow("too few accelerometer samples")
    rate = measured_rate_hz(w.t_ms)
    axes = [np.asarray(a, dtype=float) - g for a, g in zip((w.x, w.y, w.z), w.gravity)]
    # Sum per-axis spectra: the magnitude |v - g| would double every frequency.
    freqs, total = _spectrum(axes[0], rate)
    for a in axes[1:]:
        total = total + _spectrum(a, rate)[1]
    rms = tuple(float(np.sqrt(np.mean((a - a.mean()) ** 2))) for a in axes)
    dominant = axes[int(np.argmax(rms))]
    dominant = dominant - dominant.mean()
    dom_rms = float(np.sqrt(np.mean(dominant**2)))
    crest = float(np.max(np.abs(dominant)) / dom_rms) if dom_rms > 0 else 0.0
    return VibrationFeatures(
        rate_hz=rate,
        nyquist_hz=rate / 2,
        peaks=_top_peaks(freqs, total, 3),
        rms=rms,  # type: ignore[arg-type]
        crest=crest,
        n=len(w.t_ms),
    )


def drift_deg(ref: tuple[float, float, float], now: tuple[float, float, float]) -> float:
    a, b = np.asarray(ref, dtype=float), np.asarray(now, dtype=float)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    cos = float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))
    return math.degrees(math.acos(cos))
