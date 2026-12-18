import json

import pytest

from rattle.claims import Answer, Claim, check, parse_answer
from rattle.models import Reading

VIB = {
    "sample_rate_hz": 60.0,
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


def test_reading_taken_while_answering_is_fresh(store):
    # Seen in a Sentry trace: v2 read the fan at 7.8 s, took 31.6 s to answer, and its own
    # check removed the 11.91 Hz peak as stale. A reading taken after the question was asked
    # answers that question, however long the model then takes.
    asked = store.now_ms() - 30_000
    put(store, taken_ms=store.now_ms() - 24_000)
    ans = Answer(answer="x", claims=[Claim(text="Peak at 12 Hz", reading_id="r1")], parse_error=None)
    v = check(ans, store, "c1", asked)[0]
    assert (v.kept, v.reason) == (True, "ok")


def test_reading_from_before_the_question_still_goes_stale(store):
    asked = store.now_ms() - 10_000
    put(store, taken_ms=asked - 21_000)
    ans = Answer(answer="x", claims=[Claim(text="Peak at 12 Hz", reading_id="r1")], parse_error=None)
    v = check(ans, store, "c1", asked)[0]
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


# --- final review fixes ---

@pytest.mark.parametrize(
    "text",
    [
        "The 3 strongest peaks are near 12 Hz",
        "Vibration between 10-12 Hz",
        "The 2nd peak is at 24 Hz",
        "Sample rate is 60 Hz",
        "Nyquist is 30 Hz",
        "Sample rate 60 Hz shows a peak at 12 Hz",
        "Measured for 5 seconds",
        "Level is -38 dBFS",
    ],
)
def test_true_claims_are_kept(store, text):
    put(store, features={**VIB, "seconds": 5, "level_dbfs": -38.0})
    assert verdict(store, text).reason == "ok"


@pytest.mark.parametrize("text", ["Crest factor is 5", "RMS is 300"])
def test_number_must_match_the_field_it_names(store, text):
    put(store)
    assert verdict(store, text).reason == "number_mismatch"


def test_vibration_rate_is_not_the_sample_rate(store):
    # Live run: the model called the 60 Hz sample rate the "vibration rate".
    put(store)
    assert verdict(store, "Vibration rate was 60 Hz").reason == "above_nyquist"


def test_percent_matches_ratio(store):
    put(store, features={**VIB, "ratios": {"rms_z": 1.5}})
    assert verdict(store, "Vibration is 50% stronger than baseline").reason == "ok"
    assert verdict(store, "Vibration is 90% stronger than baseline").reason == "number_mismatch"


def test_reading_id_in_text_is_ignored(store):
    put(store, rid="9f3a21")
    assert verdict(store, "Reading 9f3a21 shows a peak at 12 Hz", rid="9f3a21").reason == "ok"


def test_baseline_peaks_can_be_cited(store):
    put(store, features={**VIB, "peaks_hz_baseline": [[18.0, 2.0]]})
    assert verdict(store, "The baseline peak was 18 Hz").reason == "ok"


def test_reading_taken_while_moved_is_removed(store):
    put(store, features={**VIB, "phone_moved": True})
    v = verdict(store, "Peak at 12 Hz")
    assert (v.kept, v.reason) == (False, "moved")


def test_aliasing_uses_mic_bin_width(store):
    put(store, rid="rv")
    put(store, rid="rs", kind="sound", features={"peaks_hz": [[46.9, 4.0]], "level_dbfs": -30.0, "bin_hz": 11.72})
    assert verdict(store, "The machine vibrates at 10 Hz", rid="rv").reason == "possibly_aliased"
