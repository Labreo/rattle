"""Replays the caught microwave trace's read_sound window through the sound tool, old and new.

The read_sound span in the Sentry trace ran from 8.52 s to 13.52 s after the question. The phone's
recording from the same evening is played into a store up to the end of that span, then:
- old: the last sound update the phone sent (what read_sound returned before the fix)
- new: read_sound as it is now, the loudest update in its 5-second window
No model is involved, so the result doesn't vary between runs. This is a replay, not a new run.

    uv run python -m eval.sound_window_replay
Needs runs/microwave-after.jsonl (git-ignored, not in the public repo).
"""

import asyncio
import json
import tempfile
from pathlib import Path

from eval.replay_session import Playback
from rattle.tools import Tools

RECORDING = Path("runs/microwave-after.jsonl")
T0_S = 1797859826.872781  # question start, from the Sentry trace (same as docs/post/visuals.py)
SPAN_START_S, SPAN_END_S = 8.52, 13.52
OUT = Path("eval/results/sound-window-replay-2026-12-22.json")


async def no_sleep(_s: float) -> None:
    return None


def summary(level: float, peaks: list) -> dict:
    return {"level_dbfs": level, "top_peak_hz": peaks[0][0] if peaks else None}


async def main() -> None:
    entries = [json.loads(line) for line in RECORDING.open()]
    end_ms = (T0_S + SPAN_END_S) * 1000
    pb = Playback(entries, end_ms, monotonic=lambda: 0.0)
    store = pb.store
    window = [
        {"t_s": round(f.received_ms / 1000 - T0_S, 2), "level_dbfs": f.level_dbfs,
         "top_peak_hz": f.peaks[0][0] if f.peaks else None}
        for f in store._sounds if f.received_ms >= (T0_S + SPAN_START_S) * 1000
    ]
    old = store.latest_sound(max_age_ms=6_000)
    with tempfile.TemporaryDirectory() as d:
        tools = Tools(store, mode="v2", baselines_path=Path(d) / "b.json", sleep=no_sleep)
        new = await tools.run("read_sound", {"seconds": 5}, "replay", "replay")
    result = {
        "recording": str(RECORDING), "span_s": [SPAN_START_S, SPAN_END_S],
        "updates_in_window": window,
        "old_last_update": summary(old.level_dbfs, [list(p) for p in old.peaks]),
        "new_loudest_in_window": summary(new["level_dbfs"], new["peaks_hz"]),
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
