import json

import pytest

from rattle.claims import Answer, Claim, check, parse_answer
from rattle.models import Reading

VIB = {
    "rate_hz": 60.0,
    "nyquist_hz": 30.0,
    "peaks_hz": [[12.0, 5.0], [24.0, 1.0], [10.0, 0.5]],
    "rms": [0.01, 0.02, 0.21],
    "crest": 1.41,
    "n": 300,
}


def put(store, rid="r1", conv="c1", kind="vibration", features=None, taken_ms=None, epoch=None):
    store.record(
        Reading(
            reading_id=rid,
            kind=kind,
            taken_ms=store.now_ms() if taken_ms is None else taken_ms,
            placement_epoch=store.placement_epoch if epoch is None else epoch,
            conversation_id=conv,
            features=VIB if features is None else features,
        )
    )


def verdict(store, text, rid="r1", conv="c1"):
    ans = Answer(answer="x", claims=[Claim(text=text, reading_id=rid)], parse_error=None)
    return check(ans, store, conv, store.now_ms())[0]


def test_parse_fenced_json():
    raw = "Here you go:\n```json\n" + json.dumps(
        {"answer": "Fan is on.", "claims": [{"text": "Peak at 12 Hz", "reading_id": "r1"}, {"text": "uncited"}]}
    ) + "\n```"
    a = parse_answer(raw)
    assert a.parse_error is None
    assert a.answer == "Fan is on."
    assert a.claims == [Claim("Peak at 12 Hz", "r1"), Claim("uncited", None)]


def test_parse_garbage_sets_error():
    a = parse_answer("The fan is probably fine.")
    assert a.parse_error is not None
    assert a.claims == []
    assert a.answer == "The fan is probably fine."


def test_missing_id_no_evidence(store):
    v = verdict(store, "Peak at 12 Hz", rid=None)
    assert (v.kept, v.reason) == (False, "no_evidence")


def test_unknown_id_no_evidence(store):
    v = verdict(store, "Peak at 12 Hz", rid="nope")
    assert (v.kept, v.reason) == (False, "no_evidence")


def test_other_conversation_no_evidence(store):
    put(store, conv="other")
    v = verdict(store, "Peak at 12 Hz")
    assert (v.kept, v.reason) == (False, "no_evidence")


def test_stale(store):
    put(store, taken_ms=store.now_ms() - 25_000)
    v = verdict(store, "Peak at 12 Hz")
    assert (v.kept, v.reason) == (False, "stale")


def test_moved(store):
    put(store, epoch=store.placement_epoch - 1)
    v = verdict(store, "Peak at 12 Hz")
    assert (v.kept, v.reason) == (False, "moved")


def test_hz_mismatch(store):
    put(store)
    v = verdict(store, "The motor hums at 17 Hz")
    assert (v.kept, v.reason) == (False, "number_mismatch")


def test_hz_match_kept(store):
    put(store)
    v = verdict(store, "Strongest vibration at 12.4 Hz")
    assert (v.kept, v.reason) == (True, "ok")


def test_plain_number_tolerance(store):
    put(store)
    assert verdict(store, "Crest factor is 1.5").reason == "ok"  # within 15% of 1.41
    assert verdict(store, "Crest factor is 2.5").reason == "number_mismatch"


def test_above_nyquist(store):
    peaks = [[25.0, 3.0], [12.0, 1.0]]
    put(store, features={**VIB, "peaks_hz": peaks})
    assert verdict(store, "Peak at 25 Hz").kept
    v = verdict(store, "Peak at 35 Hz")
    assert (v.kept, v.reason) == (False, "above_nyquist")


def test_possibly_aliased(store):
    put(store, rid="rv")
    put(store, rid="rs", kind="sound", features={"peaks_hz": [[50.0, 4.0]], "level_dbfs": -30.0})
    v = verdict(store, "The machine vibrates at 10 Hz", rid="rv")
    assert (v.kept, v.reason) == (True, "possibly_aliased")


def test_not_aliased_without_sound(store):
    put(store, rid="rv")
    assert verdict(store, "The machine vibrates at 10 Hz", rid="rv").reason == "ok"
