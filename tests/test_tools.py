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
    assert r["nyquist_hz"] == r["rate_hz"] / 2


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
