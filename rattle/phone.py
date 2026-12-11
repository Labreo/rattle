"""Applies one message from the phone page to the reading store."""

from rattle.models import EmptyWindow, SoundFeatures
from rattle.readings import ReadingStore


def _numbers(row, n: int) -> list[float]:
    if not isinstance(row, (list, tuple)) or len(row) != n:
        raise ValueError(f"expected a list of {n} numbers")
    out = [float(v) for v in row]  # raises on non-numbers
    return out


def handle_message(msg: dict, store: ReadingStore) -> None:
    """Raises ValueError on a malformed message; the caller skips it."""
    if not isinstance(msg, dict):
        raise ValueError("message must be an object")
    kind = msg.get("type")
    if kind == "accel":
        rows = msg.get("rows")
        if not isinstance(rows, list):
            raise ValueError("rows must be a list")
        store.push_accel([_numbers(r, 7) for r in rows])
    elif kind == "sound":
        peaks = msg.get("peaks")
        if not isinstance(peaks, list):
            raise ValueError("peaks must be a list")
        store.push_sound(
            SoundFeatures(
                peaks=[tuple(_numbers(p, 2)) for p in peaks],  # type: ignore[misc]
                level_dbfs=float(msg.get("level_dbfs")),
                received_ms=store.now_ms(),
                bin_hz=float(msg.get("bin_hz") or 0.0),
            )
        )
    elif kind == "place":
        try:
            store.set_placement()
        except EmptyWindow as e:
            raise ValueError("cannot place before any accelerometer samples") from e
    else:
        raise ValueError(f"unknown message type {kind!r}")
