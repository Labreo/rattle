import asyncio
import json
import math
from pathlib import Path
from typing import Awaitable, Callable, Literal

from rattle import config
from rattle.features import vibration_features
from rattle.models import EmptyWindow, Reading
from rattle.readings import ReadingStore


def _fn(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


_SECONDS = {"seconds": {"type": "integer", "description": f"How long to measure, {config.MIN_READ_S} to {config.MAX_READ_S}."}}
_LABEL = {"label": {"type": "string", "description": "Name of the machine state, e.g. 'washer spin normal load'."}}

TOOL_SCHEMAS: list[dict] = [
    _fn("read_vibration", "Measure vibration from the phone resting on the machine. Returns a reading_id to cite.", _SECONDS, ["seconds"]),
    _fn("read_sound", "Measure the sound near the machine (spectral peaks and level only). Returns a reading_id to cite.", _SECONDS, ["seconds"]),
    _fn("phone_status", "Check whether the phone is connected, placed, and whether it has moved.", {}, []),
    _fn("save_baseline", "Save the current vibration and sound as a named baseline.", _LABEL, ["label"]),
    _fn("compare_to_baseline", "Compare the current vibration and sound with a saved baseline. Returns ratios and a reading_id.", _LABEL, ["label"]),
]


def _err(code: str, detail: str) -> dict:
    return {"error": code, "detail": detail}


def _r(x: float, nd: int = 2) -> float:
    return round(float(x), nd)


class Tools:
    def __init__(
        self,
        store: ReadingStore,
        mode: Literal["v1", "v2"],
        baselines_path: Path,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ):
        self.store = store
        self.mode = mode
        self.baselines_path = Path(baselines_path)
        self._sleep = sleep

    async def run(self, name: str, args: dict, reading_id: str, conversation_id: str) -> dict:
        handler = {
            "read_vibration": self._read_vibration,
            "read_sound": self._read_sound,
            "phone_status": self._phone_status,
            "save_baseline": self._save_baseline,
            "compare_to_baseline": self._compare_to_baseline,
        }.get(name)
        if handler is None:
            return _err("unknown_tool", f"no tool named {name!r}")
        try:
            return await handler(args or {}, reading_id, conversation_id)
        except EmptyWindow as e:
            return _err("no_samples", str(e))
        except (ValueError, TypeError) as e:
            return _err("bad_arguments", str(e))

    # helpers

    @staticmethod
    def _seconds(args: dict) -> int:
        raw = args.get("seconds", 3)
        value = float(raw)  # "5" -> 5.0; "five" raises ValueError
        if not math.isfinite(value):
            raise ValueError(f"seconds must be a finite number, got {raw!r}")
        seconds = int(value)
        return max(config.MIN_READ_S, min(config.MAX_READ_S, seconds))

    @staticmethod
    def _label(args: dict) -> str:
        label = args.get("label")
        if not isinstance(label, str) or not label.strip():
            raise ValueError("label must be a non-empty string")
        return label.strip()

    def _vib_features(self, seconds: float) -> tuple[dict, list[list[float]]]:
        age = self.store.accel_age_ms()
        if age is None or age > config.DISCONNECTED_MS:
            raise EmptyWindow("no motion data from the phone" if age is None else f"no motion data from the phone for {age / 1000:.0f} s")
        w = self.store.window(seconds)
        f = vibration_features(w)
        features = {
            # The machine's strongest vibration frequency, first so it is read first.
            "top_peak_hz": _r(f.peaks[0][0]) if f.peaks else None,
            # Named so the model can't mistake the phone's sampling for the machine.
            "sample_rate_hz": _r(f.rate_hz, 1),
            "nyquist_hz": _r(f.rate_hz, 1) / 2,
            "peaks_hz": [[_r(hz), _r(m, 3)] for hz, m in f.peaks],
            "rms": [_r(v, 4) for v in f.rms],
            "crest": _r(f.crest),
            # The code decides this, not the model: one plain yes/no per reading.
            "vibration_detected": max(f.rms) >= config.VIBRATION_RMS,
            "n": f.n,
            "seconds": seconds,
            "phone_moved": self.store.moved(),
        }
        samples = [[_r(t, 1), _r(x, 3), _r(y, 3), _r(z, 3)] for t, x, y, z in zip(w.t_ms, w.x, w.y, w.z)]
        return features, samples

    def _sound_features(self, max_age_ms: float) -> dict:
        s = self.store.latest_sound(max_age_ms)
        return {
            "peaks_hz": [[_r(hz), _r(m, 3)] for hz, m in s.peaks],
            "level_dbfs": _r(s.level_dbfs, 1),
            "bin_hz": _r(s.bin_hz),
            "received_ms": s.received_ms,
        }

    def _age_ms(self) -> float:
        age = self.store.accel_age_ms()
        return _r(age, 0) if age is not None else -1

    def _record(self, reading_id: str, kind, conversation_id: str, features: dict, taken_ms: float) -> None:
        self.store.record(
            Reading(
                reading_id=reading_id,
                kind=kind,
                taken_ms=taken_ms,
                placement_epoch=self.store.placement_epoch,
                conversation_id=conversation_id,
                features=features,
            )
        )

    # tools

    async def _read_vibration(self, args: dict, reading_id: str, conversation_id: str) -> dict:
        seconds = self._seconds(args)
        await self._sleep(seconds)
        features, samples = self._vib_features(seconds)
        # The stored reading always holds computed features so the claim checker works in both modes.
        self._record(reading_id, "vibration", conversation_id, features, self.store.last_accel_ms())
        common = {"reading_id": reading_id, "age_ms": self._age_ms(), "phone_moved": self.store.moved()}
        if self.mode == "v1":
            return {
                **common,
                "sample_rate_hz": features["sample_rate_hz"],
                "nyquist_hz": features["nyquist_hz"],
                "n": features["n"],
                "samples": samples,
            }
        return {**common, **features}

    async def _read_sound(self, args: dict, reading_id: str, conversation_id: str) -> dict:
        seconds = self._seconds(args)
        await self._sleep(seconds)
        features = self._sound_features(max_age_ms=seconds * 1000 + 1000)
        received = features.pop("received_ms")
        self._record(reading_id, "sound", conversation_id, features, received)
        return {"reading_id": reading_id, "age_ms": _r(self.store.now_ms() - received, 0), **features}

    async def _phone_status(self, args: dict, reading_id: str, conversation_id: str) -> dict:
        try:
            rate = self._vib_features(2)[0]["sample_rate_hz"]
        except EmptyWindow:
            rate = None
        return {
            "connected": self.store.connected(),
            "placed": self.store.placed(),
            "drift_deg": _r(self.store.drift_deg(), 1),
            "phone_moved": self.store.moved(),
            "sample_rate_hz": rate,
        }

    def _snapshot(self) -> dict:
        snap = {"vibration": self._vib_features(5)[0]}
        try:
            snap["sound"] = self._sound_features(max_age_ms=5_000)
            snap["sound"].pop("received_ms")
        except EmptyWindow:
            snap["sound"] = None
        return snap

    def _load(self) -> dict:
        if self.baselines_path.exists():
            return json.loads(self.baselines_path.read_text())
        return {}

    async def _save_baseline(self, args: dict, reading_id: str, conversation_id: str) -> dict:
        label = self._label(args)
        data = self._load()
        data[label] = self._snapshot()
        self.baselines_path.write_text(json.dumps(data, indent=2))
        return {"saved": label}

    async def _compare_to_baseline(self, args: dict, reading_id: str, conversation_id: str) -> dict:
        label = self._label(args)
        saved = self._load()
        base = saved.get(label)
        if base is None:
            return {**_err("no_baseline", f"no baseline named {label!r}"), "saved_baselines": sorted(saved)}
        now = self._snapshot()
        bv, nv = base["vibration"], now["vibration"]
        ratios = {}
        for axis, b, n in zip("xyz", bv["rms"], nv["rms"]):
            if b > 0:
                ratios[f"rms_{axis}"] = _r(n / b)
        if bv["crest"] > 0:
            ratios["crest"] = _r(nv["crest"] / bv["crest"])
        result = {
            "reading_id": reading_id,
            "baseline": label,
            "ratios": ratios,
            "top_peak_hz_now": nv["peaks_hz"][0][0] if nv["peaks_hz"] else None,
            "top_peak_hz_baseline": bv["peaks_hz"][0][0] if bv["peaks_hz"] else None,
        }
        if base.get("sound") and now.get("sound"):
            result["level_change_db"] = _r(now["sound"]["level_dbfs"] - base["sound"]["level_dbfs"], 1)
        # Record everything the model is told, so each number in it can be cited.
        features = {**nv, "ratios": ratios, "peaks_hz_baseline": bv["peaks_hz"]}
        if "level_change_db" in result:
            features["level_change_db"] = result["level_change_db"]
        self._record(reading_id, "vibration", conversation_id, features, self.store.last_accel_ms())
        return result
