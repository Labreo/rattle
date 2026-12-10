import json
import re
from dataclasses import dataclass
from typing import Literal

from rattle import config
from rattle.models import Reading
from rattle.readings import ReadingStore

Reason = Literal["ok", "no_evidence", "stale", "moved", "number_mismatch", "above_nyquist", "possibly_aliased"]

_HZ = re.compile(r"(-?\d+(?:\.\d+)?)\s*hz\b", re.IGNORECASE)
_NUM = re.compile(r"-?\d+(?:\.\d+)?")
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


def _peak_freqs(r: Reading) -> list[float]:
    return [float(p[0]) for p in r.features.get("peaks_hz", [])]


def _close(v: float, ref: float) -> bool:
    return abs(v - ref) <= config.NUM_TOL * abs(ref) if ref else v == 0


def _sound_peaks(store: ReadingStore, r: Reading) -> list[float]:
    return [
        f
        for s in store.readings(r.conversation_id)
        if s.kind == "sound" and abs(s.taken_ms - r.taken_ms) <= config.FRESH_MS
        for f in _peak_freqs(s)
    ]


def _judge(c: Claim, store: ReadingStore, conversation_id: str, now_ms: float) -> Reason:
    r = store.get(c.reading_id) if c.reading_id else None
    if r is None or r.conversation_id != conversation_id:
        return "no_evidence"
    if now_ms - r.taken_ms > config.FRESH_MS:
        return "stale"
    if store.placement_epoch != r.placement_epoch:
        return "moved"
    hz_spans = [m.span(1) for m in _HZ.finditer(c.text)]
    hz_values = [float(c.text[a:b]) for a, b in hz_spans]
    nyquist = r.features.get("nyquist_hz")
    # Checked before the peak match: a frequency above Nyquist can never match a peak,
    # and "the sensor can't see that" is the more useful reason.
    if nyquist and any(f >= nyquist for f in hz_values):
        return "above_nyquist"
    peaks = _peak_freqs(r)
    if any(not any(abs(f - p) <= config.FREQ_TOL_HZ for p in peaks) for f in hz_values):
        return "number_mismatch"
    leaves = _leaves(r.features)
    for m in _NUM.finditer(c.text):
        if any(a <= m.start() < b for a, b in hz_spans):
            continue
        if not any(_close(float(m.group()), leaf) for leaf in leaves):
            return "number_mismatch"
    if r.kind == "vibration" and nyquist:
        fs = 2 * nyquist
        for f in hz_values:
            for p in _sound_peaks(store, r):
                if p >= nyquist and abs(abs(p - fs * round(p / fs)) - f) <= config.FREQ_TOL_HZ:
                    return "possibly_aliased"
    return "ok"


def check(ans: Answer, store: ReadingStore, conversation_id: str, now_ms: float) -> list[Verdict]:
    out = []
    for c in ans.claims:
        reason = _judge(c, store, conversation_id, now_ms)
        out.append(Verdict(claim=c, kept=reason in ("ok", "possibly_aliased"), reason=reason))
    return out
