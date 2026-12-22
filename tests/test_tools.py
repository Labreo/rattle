import pytest
from rattle import config
from rattle.models import SoundFeatures
from rattle.readings import ReadingStore
from rattle.tools import TOOL_SCHEMAS, Tools
from tests.conftest import no_sleep


def make(store, mode, tmp_path):
    return Tools(store, mode=mode, baselines_path=tmp_path / "baselines.json", sleep=no_sleep)


async def test_v2_returns_features_not_samples(store, tmp_path):
    r = await make(store, "v2", tmp_path).run("read_vibration", {"seconds": 3}, "r1", "c1")
    assert "samples" not in r
    assert abs(r["peaks_hz"][0][0] - 12) < 0.5
    assert r["nyquist_hz"] == r["sample_rate_hz"] / 2


async def test_vibration_result_names_the_machine_frequency(store, tmp_path):
    # Live run: gemma4:e2b reported "rate_hz" (the phone's sample rate) as the machine's
    # vibration rate. The result now names both plainly.
    for mode in ("v1", "v2"):
        r = await make(store, mode, tmp_path).run("read_vibration", {"seconds": 3}, "r1", "c1")
        assert "rate_hz" not in r and "sample_rate_hz" in r
    assert abs(r["top_peak_hz"] - 12) < 0.5
    status = await make(store, "v2", tmp_path).run("phone_status", {}, "r2", "c1")
    assert "rate_hz" not in status and "sample_rate_hz" in status


async def test_v1_returns_samples(store, tmp_path):
    r = await make(store, "v1", tmp_path).run("read_vibration", {"seconds": 3}, "r1", "c1")
    assert len(r["samples"]) > 100
    assert "peaks_hz" not in r


async def test_seconds_coerced_and_clamped(store, tmp_path):
    t = make(store, "v2", tmp_path)
    assert "error" not in await t.run("read_vibration", {"seconds": "5"}, "r1", "c1")
    seen = []

    async def spy(s):
        seen.append(s)

    t2 = Tools(store, mode="v2", baselines_path=tmp_path / "b.json", sleep=spy)
    await t2.run("read_vibration", {"seconds": 600}, "r2", "c1")
    assert seen == [config.MAX_READ_S]
    bad = await t.run("read_vibration", {"seconds": "five"}, "r3", "c1")
    assert bad["error"] == "bad_arguments"


async def test_no_samples_returns_error(clock, tmp_path):
    t = make(ReadingStore(clock), "v2", tmp_path)
    r = await t.run("read_vibration", {"seconds": 2}, "r1", "c1")
    assert r["error"] == "no_samples"


async def test_unknown_tool(store, tmp_path):
    r = await make(store, "v2", tmp_path).run("read_temperature", {}, "r1", "c1")
    assert r["error"] == "unknown_tool"


async def test_baseline_roundtrip(store, tmp_path):
    t = make(store, "v2", tmp_path)
    assert "error" not in await t.run("save_baseline", {"label": "fan low"}, "r1", "c1")
    r = await t.run("compare_to_baseline", {"label": "fan low"}, "r2", "c1")
    assert all(abs(v - 1.0) < 0.05 for v in r["ratios"].values())
    missing = await t.run("compare_to_baseline", {"label": "washer"}, "r3", "c1")
    assert missing["error"] == "no_baseline"


async def test_missing_baseline_error_names_saved_ones(store, tmp_path):
    # Seen in Sentry: both versions asked for baselines that were never saved ("previous_state",
    # "fan running"). The error now says which ones exist, or that none do.
    t = make(store, "v2", tmp_path)
    none = await t.run("compare_to_baseline", {"label": "previous_state"}, "r1", "c1")
    assert none["saved_baselines"] == []
    await t.run("save_baseline", {"label": "fan off"}, "r2", "c1")
    one = await t.run("compare_to_baseline", {"label": "fan running"}, "r3", "c1")
    assert (one["error"], one["saved_baselines"]) == ("no_baseline", ["fan off"])


async def test_reading_recorded_with_id(store, clock, tmp_path):
    store.push_sound(SoundFeatures(peaks=[(100.0, 2.0)], level_dbfs=-30.0, received_ms=clock.now))
    t = make(store, "v1", tmp_path)
    await t.run("read_vibration", {"seconds": 2}, "rv", "c9")
    await t.run("read_sound", {"seconds": 1}, "rs", "c9")
    rv, rs = store.get("rv"), store.get("rs")
    assert rv.kind == "vibration" and rv.conversation_id == "c9" and "peaks_hz" in rv.features
    assert rs.kind == "sound" and rs.features["peaks_hz"][0][0] == 100.0


def test_schemas_cover_tools():
    names = {s["function"]["name"] for s in TOOL_SCHEMAS}
    assert names == {"read_vibration", "read_sound", "phone_status", "save_baseline", "compare_to_baseline"}


# --- final review fixes ---

async def test_old_data_after_phone_goes_quiet_is_an_error(store, clock, tmp_path):
    clock.now += 600_000  # phone silent for 10 minutes
    t = make(store, "v2", tmp_path)
    r = await t.run("read_vibration", {"seconds": 3}, "r1", "c1")
    assert r["error"] == "no_samples"
    assert (await t.run("save_baseline", {"label": "x"}, "r2", "c1"))["error"] == "no_samples"


async def test_reading_time_is_when_data_arrived(store, clock, tmp_path):
    arrived = clock.now
    clock.now += 1_500
    await make(store, "v2", tmp_path).run("read_vibration", {"seconds": 1}, "r1", "c1")
    assert store.get("r1").taken_ms == arrived


async def test_infinite_seconds_is_bad_arguments(store, tmp_path):
    t = make(store, "v2", tmp_path)
    for raw in ("Infinity", 1e999, "nan"):
        assert (await t.run("read_vibration", {"seconds": raw}, "r", "c1"))["error"] == "bad_arguments"


async def test_reading_while_moved_is_marked(store, tmp_path):
    import math as m
    from tests.conftest import vib_rows

    rows = vib_rows(seconds=2, start_ms=6000)
    g = (9.8 * m.sin(m.radians(30)), 0.0, 9.8 * m.cos(m.radians(30)))
    for r in rows:
        r[4:7] = g
    store.push_accel(rows)
    await make(store, "v2", tmp_path).run("read_vibration", {"seconds": 1}, "r1", "c1")
    assert store.get("r1").features["phone_moved"] is True


async def test_compare_records_baseline_values(clock, tmp_path):
    from rattle.models import SoundFeatures
    from rattle.readings import ReadingStore
    from tests.conftest import vib_rows

    s = ReadingStore(clock)
    s.push_accel(vib_rows(seconds=5, freq_hz=12))
    s.set_placement()
    s.push_sound(SoundFeatures(peaks=[(100.0, 1.0)], level_dbfs=-40.0, received_ms=clock.now))
    t = make(s, "v2", tmp_path)
    await t.run("save_baseline", {"label": "fan"}, "b", "c1")
    s.push_accel(vib_rows(seconds=6, freq_hz=20, start_ms=5000))
    s.push_sound(SoundFeatures(peaks=[(100.0, 1.0)], level_dbfs=-35.0, received_ms=clock.now))
    await t.run("compare_to_baseline", {"label": "fan"}, "r", "c1")
    f = s.get("r").features
    assert f["level_change_db"] == 5.0
    assert f["peaks_hz_baseline"][0][0] == pytest.approx(12, abs=0.5)


def _still_store(clock, flicker_every=0):
    # Chrome rounds motion to 0.1 m/s² steps, so a still phone reads a constant value with,
    # at most, an occasional one-step flicker.
    rows = []
    for i in range(300):
        z = 9.8 + (0.1 if flicker_every and i % flicker_every == 0 else 0.0)
        rows.append([i * 1000 / 60, 0.0, 0.0, z, 0.0, 0.0, 9.8])
    s = ReadingStore(clock)
    s.push_accel(rows)
    s.set_placement()
    return s


async def test_v2_says_whether_vibration_was_detected(store, clock, tmp_path):
    # Treadmill run, tm-01/tm-02: v2 had the RMS but answered "I cannot determine if the
    # treadmill is running" both when it was off and at 3 km/h. The code now makes that call.
    running = await make(store, "v2", tmp_path).run("read_vibration", {"seconds": 3}, "r1", "c1")
    assert running["vibration_detected"] is True
    still = await make(_still_store(clock), "v2", tmp_path).run("read_vibration", {"seconds": 3}, "r2", "c1")
    assert still["vibration_detected"] is False
    flicker = await make(_still_store(clock, flicker_every=60), "v2", tmp_path).run("read_vibration", {"seconds": 3}, "r3", "c1")
    assert flicker["vibration_detected"] is False


async def test_v1_gets_no_vibration_verdict(store, tmp_path):
    r = await make(store, "v1", tmp_path).run("read_vibration", {"seconds": 3}, "r1", "c1")
    assert "vibration_detected" not in r


async def test_read_sound_keeps_the_loudest_update_in_its_window(clock, tmp_path):
    # Seen in a Sentry trace lined up with the phone recording: the microwave's 2,048 Hz beep
    # filled most of a 5-second read_sound window, but the tool returned only the last update,
    # sent after the beep had ended, and reported a quiet kitchen.
    s = ReadingStore(clock)
    s.push_sound(SoundFeatures(peaks=[(60.0, 9.0)], level_dbfs=-10.0, received_ms=clock.now - 6_000))
    s.push_sound(SoundFeatures(peaks=[(2048.0, 5.0)], level_dbfs=-20.0, received_ms=clock.now - 4_000))
    s.push_sound(SoundFeatures(peaks=[(2048.0, 4.0)], level_dbfs=-22.0, received_ms=clock.now - 3_500))
    s.push_sound(SoundFeatures(peaks=[(300.0, 0.1)], level_dbfs=-50.0, received_ms=clock.now - 500))
    s.push_sound(SoundFeatures(peaks=[(310.0, 0.1)], level_dbfs=-49.6, received_ms=clock.now))
    r = await make(s, "v2", tmp_path).run("read_sound", {"seconds": 5}, "rs", "c1")
    # The -10 dBFS update is older than the window and must not count.
    assert r["level_dbfs"] == -20.0
    assert r["peaks_hz"][0][0] == 2048.0
    assert s.get("rs").features["level_dbfs"] == -20.0
