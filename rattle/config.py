"""Thresholds from the plan's Global Constraints. Change only with a note in eval/findings.md."""

FRESH_MS = 20_000
MOVED_DEG = 10.0
FREQ_TOL_HZ = 1.0
NUM_TOL = 0.15
MAX_READ_S = 10
MIN_READ_S = 1
MAX_AGENT_STEPS = 6
# Per-axis RMS (m/s²) at or above which read_vibration reports vibration_detected. Chrome rounds
# motion to 0.1 m/s² steps, so a still phone reads a constant value or flickers one step now and
# then (RMS under 0.015). Set 2026-12-21 from the treadmill-off windows, before any microwave run.
VIBRATION_RMS = 0.02
# Readings a v2 answer must rest on. An answer with none of these in its turn is sent back once.
READING_TOOLS = frozenset({"read_vibration", "read_sound", "compare_to_baseline"})
SEND_BACK_TO_MEASURE = (
    "You answered without measuring in this turn. Call read_vibration (and read_sound if sound "
    "matters) now, then write your final reply from those readings."
)

AGENT_NAME = "rattle"
# gemma4:e2b with a 16k window (ollama/Modelfile). Ollama's OpenAI endpoint ignores a
# per-request num_ctx and silently truncates past its 4096 default.
MODEL = "rattle-gemma4-e2b"
NUM_CTX = 16384
MAX_OUTPUT_TOKENS = 1024
# gemma4 thinks by default: ~18 s per call on the 8 GB M3 versus ~1 s without, at the same
# tool-call rate with the current prompts (spikes/NOTES.md).
REASONING_EFFORT = "none"
OLLAMA_BASE_URL = "http://localhost:11434/v1"
# Task 1 decides this: True if Sentry's auto OpenAI integration misreports Ollama responses.
MANUAL_CHAT_SPANS = False

ACCEL_BUFFER_S = 30
GAP_MS = 200
DISCONNECTED_MS = 2_000
