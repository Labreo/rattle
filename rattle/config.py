"""Thresholds from the plan's Global Constraints. Change only with a note in eval/findings.md."""

FRESH_MS = 20_000
MOVED_DEG = 10.0
FREQ_TOL_HZ = 1.0
NUM_TOL = 0.15
MAX_READ_S = 10
MIN_READ_S = 1
MAX_AGENT_STEPS = 6

AGENT_NAME = "rattle"
MODEL = "gemma4:e2b"
OLLAMA_BASE_URL = "http://localhost:11434/v1"
# Task 1 decides this: True if Sentry's auto OpenAI integration misreports Ollama responses.
MANUAL_CHAT_SPANS = False

ACCEL_BUFFER_S = 30
GAP_MS = 200
DISCONNECTED_MS = 2_000
