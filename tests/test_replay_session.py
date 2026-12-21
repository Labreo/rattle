from eval.replay_session import Playback


def _accel(at, x):
    return {"at_ms": at, "msg": {"type": "accel", "rows": [[at + i * 17, x, 0, 0, 0, 0, 9.8] for i in range(5)]}}


def test_store_holds_only_what_the_phone_had_sent_by_then_and_then_plays_on():
    entries = [_accel(1000, 1.0), _accel(2000, 2.0), _accel(3000, 3.0)]
    now = [50.0]
    p = Playback(entries, 2500, monotonic=lambda: now[0])
    assert p.store.now_ms() == 2500
    assert max(p.store.window(10).x) == 2.0
    p.advance(3100)
    assert max(p.store.window(10).x) == 3.0
    assert p.store.now_ms() == 3100
