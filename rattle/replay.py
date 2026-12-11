"""Record phone messages to JSONL and play them back (demo fallback, repeatable runs)."""

import asyncio
import copy
import json
import time
from pathlib import Path
from typing import Awaitable, Callable

from rattle.phone import handle_message
from rattle.readings import ReadingStore


class Recorder:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, msg: dict, at_ms: float | None = None) -> None:
        at = time.time() * 1000 if at_ms is None else at_ms
        with self.path.open("a") as f:
            f.write(json.dumps({"at_ms": at, "msg": msg}) + "\n")


def _accel_span(entries: list[dict]) -> float:
    t = [r[0] for e in entries if e["msg"].get("type") == "accel" for r in e["msg"]["rows"]]
    if len(t) < 2:
        return 0.0
    step = (t[-1] - t[0]) / (len(t) - 1)
    return t[-1] - t[0] + step


async def play(
    path: Path,
    store: ReadingStore,
    speed: float = 1.0,
    loops: int = 1,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> None:
    """Feed recorded messages into the store with their original spacing.

    On later loops, accelerometer timestamps are shifted so they keep increasing.
    """
    entries = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if not entries:
        return
    span = _accel_span(entries)
    for k in range(loops):
        prev = entries[0]["at_ms"]
        for e in entries:
            await sleep(max(0.0, (e["at_ms"] - prev) / 1000 / speed))
            prev = e["at_ms"]
            msg = e["msg"]
            if k and msg.get("type") == "place":
                continue  # the phone was placed once; replaying it would invalidate readings
            if k and msg.get("type") == "accel":
                msg = copy.deepcopy(msg)
                for r in msg["rows"]:
                    r[0] += k * span
            try:
                handle_message(msg, store)
            except ValueError:
                continue  # same rule as the live socket: skip malformed messages
