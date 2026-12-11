"""Thresholds from the plan's Global Constraints. Change only with a note in eval/findings.md."""

FRESH_MS = 20_000
MOVED_DEG = 10.0
FREQ_TOL_HZ = 1.0
NUM_TOL = 0.15
MAX_READ_S = 10
MIN_READ_S = 1
MAX_AGENT_STEPS = 6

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
