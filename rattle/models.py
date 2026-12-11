from dataclasses import dataclass, field
from typing import Literal


class EmptyWindow(Exception):
    """No samples available for the requested window."""


@dataclass(frozen=True)
class AccelWindow:
    t_ms: list[float]
    x: list[float]
    y: list[float]
    z: list[float]
    gravity: tuple[float, float, float]


@dataclass(frozen=True)
class VibrationFeatures:
    rate_hz: float
    nyquist_hz: float
    peaks: list[tuple[float, float]]
    rms: tuple[float, float, float]
    crest: float
    n: int


@dataclass(frozen=True)
class SoundFeatures:
    peaks: list[tuple[float, float]]
    level_dbfs: float
    received_ms: float
    bin_hz: float = 0.0  # width of one FFT bin on the phone; peaks are only this precise


@dataclass(frozen=True)
class Reading:
    reading_id: str
    kind: Literal["vibration", "sound"]
    taken_ms: float
    placement_epoch: int
    conversation_id: str
    features: dict = field(default_factory=dict)
