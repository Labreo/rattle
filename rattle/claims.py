import json
import re
from dataclasses import dataclass
from typing import Literal

from rattle import config
from rattle.models import Reading
from rattle.readings import ReadingStore

Reason = Literal["ok", "no_evidence", "stale", "moved", "number_mismatch", "above_nyquist", "possibly_aliased"]

_NUMBER = r"-?\d+(?:\.\d+)?"
# A whole number: not part of a word or id like "9f3a21", not glued to another number.
_TOKEN = re.compile(rf"(?<![\w.\-])({_NUMBER})(st|nd|rd|th|%)?(?![\w.])", re.IGNORECASE)
_RANGE = re.compile(rf"(?<![\w.])({_NUMBER})\s*(?:-|–|to)\s*({_NUMBER})\s*hz\b", re.IGNORECASE)
_AFTER_UNIT = re.compile(r"\s*(hz|dbfs|db|samples?|seconds?|secs?|s)\b", re.IGNORECASE)
_WORD_AFTER = re.compile(r"\s+[a-z]", re.IGNORECASE)
# Only the phone's sampling counts as rate context; "vibration rate" is a claim about the machine.
_RATE_WORDS = re.compile(r"\b(sample[sd]?|sampling)\b", re.IGNORECASE)
_NYQUIST_WORD = re.compile(r"\bnyquist\b", re.IGNORECASE)
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class Claim:
    text: str
    reading_id: str | None


@dataclass(frozen=True)
class Answer:
    answer: str
    claims: list[Claim]
    parse_error: str | None


@dataclass(frozen=True)
class Verdict:
    claim: Claim
    kept: bool
    reason: Reason


def parse_answer(raw: str) -> Answer:
    text = raw or ""
    fenced = _FENCE.search(text)
    body = fenced.group(1) if fenced else text
    start, end = body.find("{"), body.rfind("}")
    try:
        if start == -1 or end <= start:
            raise ValueError("no JSON object found")
        data = json.loads(body[start : end + 1])
        if not isinstance(data, dict) or not isinstance(data.get("answer"), str):
            raise ValueError("missing string field 'answer'")
        raw_claims = data.get("claims", [])
        if not isinstance(raw_claims, list):
            raise ValueError("'claims' must be a list")
        claims = []
        for c in raw_claims:
            if not isinstance(c, dict) or not isinstance(c.get("text"), str):
                raise ValueError("each claim needs a string 'text'")
            rid = c.get("reading_id")
            claims.append(Claim(text=c["text"], reading_id=rid if isinstance(rid, str) and rid else None))
        return Answer(answer=data["answer"], claims=claims, parse_error=None)
    except (ValueError, json.JSONDecodeError) as e:
        return Answer(answer=text, claims=[], parse_error=str(e))


def _leaves(x) -> list[float]:
    if isinstance(x, bool):
        return []
    if isinstance(x, (int, float)):
        return [float(x)]
    if isinstance(x, dict):
        return [v for item in x.values() for v in _leaves(item)]
    if isinstance(x, (list, tuple)):
        return [v for item in x for v in _leaves(item)]
    return []


def _field(x, keep) -> list[float]:
    """Leaves under every dict key for which keep(key) is true, at any depth."""
    if isinstance(x, dict):
        return [v for k, item in x.items() for v in (_leaves(item) if keep(k) else _field(item, keep))]
    if isinstance(x, (list, tuple)):
        return [v for item in x for v in _field(item, keep)]
    return []


def _peak_freqs(r: Reading) -> list[float]:
    return [float(p[0]) for p in r.features.get("peaks_hz", [])]


def _close(v: float, ref: float) -> bool:
    return abs(v - ref) <= config.NUM_TOL * abs(ref) if ref else v == 0


def _sound_peaks(store: ReadingStore, r: Reading) -> list[tuple[float, float]]:
    """(frequency, mic bin width) for sound readings taken near this reading."""
    return [
        (f, float(s.features.get("bin_hz") or 0.0))
        for s in store.readings(r.conversation_id)
        if s.kind == "sound" and abs(s.taken_ms - r.taken_ms) <= config.FRESH_MS
        for f in _peak_freqs(s)
    ]


def _numbers(text: str) -> tuple[list[tuple[float, str]], list[tuple[float, str, str]]]:
    """Split a claim into Hz values and other numbers, each with the text before it.

    Returns (hz, other): hz items are (value, before); other items are
    (value, unit, before) with unit one of "%", "db", "samples", "seconds" or "".
    Ordinals ("2nd") and small counts ("3 strongest peaks") are dropped.
    """
    hz, other = [], []
    for m in _RANGE.finditer(text):
        hz += [(float(m.group(1)), text[: m.start()]), (float(m.group(2)), text[: m.start()])]
    text = _RANGE.sub(" ", text)
    last_end = 0
    for m in _TOKEN.finditer(text):
        # Context is the text since the previous number, so "rate 60 Hz, peak 12 Hz" keeps them apart.
        value, suffix, before = float(m.group(1)), (m.group(2) or "").lower(), text[last_end : m.start()]
        last_end = m.end()
        if suffix in ("st", "nd", "rd", "th"):
            continue
        if suffix == "%":
            other.append((value, "%", before))
            continue
        unit = _AFTER_UNIT.match(text, m.end())
        u = unit.group(1).lower() if unit else ""
        if u == "hz":
            hz.append((value, before))
        elif u in ("db", "dbfs"):
            other.append((value, "db", before))
        elif u.startswith("sample"):
            other.append((value, "samples", before))
        elif u.startswith("s"):
            other.append((value, "seconds", before))
        elif value.is_integer() and 0 <= value <= 10 and _WORD_AFTER.match(text, m.end()):
            continue  # a count: "3 strongest peaks", "2 axes"
        else:
            other.append((value, "", before))
    return hz, other


def _refs(features: dict, unit: str, before: str, claim: str) -> list[float]:
    """The feature values a number in the claim may be checked against."""
    if unit == "db":
        return _field(features, lambda k: "level" in k or "db" in k)
    if unit == "samples":
        return _field(features, lambda k: k == "n")
    if unit == "seconds":
        return _field(features, lambda k: k == "seconds")
    if unit == "%":
        ratios = _field(features, lambda k: k == "ratios") or _leaves(features)
        return ratios
    text = claim.lower()
    if "crest" in text:
        return _field(features, lambda k: k == "crest")
    if "rms" in text:
        return _field(features, lambda k: k == "rms")
    if "level" in text or "loud" in text:
        return _field(features, lambda k: "level" in k or "db" in k)
    return _leaves(features)


def _judge(c: Claim, store: ReadingStore, conversation_id: str, asked_ms: float) -> Reason:
    r = store.get(c.reading_id) if c.reading_id else None
    if r is None or r.conversation_id != conversation_id:
        return "no_evidence"
    if asked_ms - r.taken_ms > config.FRESH_MS:  # older than FRESH_MS when the question was asked
        return "stale"
    if store.placement_epoch != r.placement_epoch or r.features.get("phone_moved"):
        return "moved"
    # The cited id is not a claimed number.
    text = re.sub(rf"(?<!\w){re.escape(c.reading_id)}(?!\w)", " ", c.text)
    hz, other = _numbers(text)
    f = r.features
    nyquist = f.get("nyquist_hz")
    peak_hz = []
    for value, before in hz:
        context = before
        if _NYQUIST_WORD.search(context):
            if not (nyquist and abs(value - nyquist) <= config.FREQ_TOL_HZ):
                return "number_mismatch"
        elif _RATE_WORDS.search(context):
            rate = f.get("sample_rate_hz")
            if not (rate and abs(value - rate) <= config.FREQ_TOL_HZ):
                return "number_mismatch"
        else:
            peak_hz.append(value)
    # Checked before the peak match: a frequency above Nyquist can never match a peak,
    # and "the sensor can't see that" is the more useful reason.
    if nyquist and any(v >= nyquist for v in peak_hz):
        return "above_nyquist"
    peaks = _peak_freqs(r) + _field(f, lambda k: k in ("peaks_hz_baseline", "top_peak_hz_baseline"))
    if any(not any(abs(v - p) <= config.FREQ_TOL_HZ for p in peaks) for v in peak_hz):
        return "number_mismatch"
    for value, unit, before in other:
        refs = _refs(f, unit, before, text)
        if unit == "%":
            candidates = [value / 100, 1 + value / 100, 1 - value / 100]
            if not any(_close(x, ref) for x in candidates for ref in refs):
                return "number_mismatch"
        elif not any(_close(value, ref) for ref in refs):
            return "number_mismatch"
    if r.kind == "vibration" and nyquist:
        fs = 2 * nyquist
        for v in peak_hz:
            for p, bin_hz in _sound_peaks(store, r):
                if p >= nyquist and abs(abs(p - fs * round(p / fs)) - v) <= config.FREQ_TOL_HZ + bin_hz / 2:
                    return "possibly_aliased"
    return "ok"


def check(ans: Answer, store: ReadingStore, conversation_id: str, asked_ms: float) -> list[Verdict]:
    out = []
    for c in ans.claims:
        reason = _judge(c, store, conversation_id, asked_ms)
        out.append(Verdict(claim=c, kept=reason in ("ok", "possibly_aliased"), reason=reason))
    return out
