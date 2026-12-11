import json

from rattle.readings import ReadingStore
from rattle.replay import Recorder, play
from tests.conftest import no_sleep, vib_rows


def test_replay_roundtrip(clock, tmp_path):
    path = tmp_path / "run.jsonl"
    rec = Recorder(path)
    rows = vib_rows(seconds=3)
    rec.write({"type": "accel", "rows": rows[:60]}, at_ms=0)
    rec.write({"type": "accel", "rows": rows[60:]}, at_ms=1000)
    rec.write({"type": "place"}, at_ms=1500)

    store = ReadingStore(clock)
    import asyncio

    asyncio.run(play(path, store, speed=100))
    w = store.window(10)
    assert w.t_ms == [r[0] for r in rows]
    assert store.placed()


async def test_replay_keeps_original_spacing(clock, tmp_path):
    path = tmp_path / "run.jsonl"
    rec = Recorder(path)
    rec.write({"type": "place"}, at_ms=0)
    rec.write({"type": "place"}, at_ms=2000)
    waits = []

    async def spy(s):
        waits.append(s)

    await play(path, ReadingStore(clock), speed=2.0, sleep=spy)
    assert waits == [0.0, 1.0]


async def test_replay_loop_shifts_timestamps(clock, tmp_path):
    path = tmp_path / "run.jsonl"
    rows = vib_rows(seconds=1)
    Recorder(path).write({"type": "accel", "rows": rows}, at_ms=0)
    store = ReadingStore(clock)
    await play(path, store, loops=2, sleep=no_sleep)
    t = store.window(10).t_ms
    assert len(t) == 2 * len(rows)
    assert all(b > a for a, b in zip(t, t[1:]))


async def test_replay_loop_does_not_replace_phone(clock, tmp_path):
    path = tmp_path / "run.jsonl"
    rec = Recorder(path)
    rec.write({"type": "accel", "rows": vib_rows(seconds=1)}, at_ms=0)
    rec.write({"type": "place"}, at_ms=100)
    store = ReadingStore(clock)
    await play(path, store, loops=3, sleep=no_sleep)
    assert store.placement_epoch == 1
