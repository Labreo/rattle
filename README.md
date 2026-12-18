# Rattle

Rattle answers questions about a household machine (a microwave, a treadmill, a fan) from what a phone resting on it has just measured. The phone streams its accelerometer and microphone to a Mac; a local open-weight model (Gemma 4 E2B through Ollama) answers with tools that read those streams. Every number in an answer must cite the reading that measured it, and a plain-code checker removes any claim it cannot ground before you see it.

Everything is traced with [Sentry Agent Tracing](https://docs.sentry.io/product/insights/ai/agents/): each answer is one `invoke_agent` span with its model calls, tool calls, token counts and the claim check, and every claim in the UI links to the trace that measured it.

Two modes run side by side:
- **v1 (naive):** the tool returns raw samples and the model does the maths.
- **v2 (checked):** the tool returns computed features (top peaks in Hz, RMS, sound level), and `check_claims` drops claims that are stale, uncited, above the Nyquist limit, or don't match the reading.

No medical, safety or repair advice: Rattle reports what the sensors measured, nothing more.

## Requirements

- macOS or Linux with Python 3.12+ and [uv](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com) 0.34 or later
- An Android phone with Chrome on the same Wi-Fi (for live use; replay mode needs no phone)
- A free [Sentry](https://sentry.io) account with a Python project (optional: without a DSN nothing is sent)

## Setup

```bash
uv sync
ollama pull gemma4:e2b
ollama create rattle-gemma4-e2b -f ollama/Modelfile
```

The derived model only raises the context window to 16,384 tokens. Ollama's OpenAI-compatible endpoint otherwise cuts prompts at 4,096 tokens without an error, and ignores a per-request `num_ctx`.

Create `.env` in this folder (it is git-ignored):

```bash
SENTRY_DSN=https://<key>@<org-id>.ingest.sentry.io/<project-id>
SENTRY_ORG=<your-org-slug>
```

`SENTRY_ORG` is only used to build the trace links in the UI.

## Run

Replay a generated 12 Hz test signal, no phone needed. It is synthetic, not a recording of a real machine:

```bash
uv run python -m rattle.server --replay examples/generated-12hz-signal.jsonl --port 8765
```

Open `http://localhost:8765`, pick v1 or v2, and ask a question.

Live with a phone:

```bash
uv run python -m rattle.server --port 8765 --record runs/my-fan.jsonl
```

On the phone, open `http://<mac-ip>:8765/phone`. Motion sensors need a secure origin, so first set `chrome://flags/#unsafely-treat-insecure-origin-as-secure` to `http://<mac-ip>:8765` and relaunch Chrome. Tap **Start sensors**, rest the phone flat on the machine, tap **Place phone** to set the reference, and optionally **Start microphone** (only the 3 loudest frequencies and the level leave the phone, twice a second; no audio). `--record` saves the stream so you can replay it later.

## Evaluate

```bash
uv run python -m eval.run_eval --mode v1 --machine treadmill --out eval/results/v1-<date>.jsonl
uv run python -m eval.run_eval --mode v2 --machine treadmill --out eval/results/v2-<date>.jsonl
uv run python -m eval.summarize eval/results/v1-*.jsonl eval/results/v2-*.jsonl
```

The question set in `eval/questions.yaml` is locked in its own commit before any run. `--machine` runs one machine's questions (`microwave` or `treadmill`); leave it out to run all 30. Results from the real machines are not in yet.

## Tests

```bash
uv run pytest -q
```

## Privacy

- Sentry receives span names, timings, token counts and the model's prompts and replies (gen_ai inputs and outputs are on, so the traces are readable). In v1 the prompts include the raw sensor samples the tool returned; in v2 only computed features.
- IP addresses, user agents, request headers, cookies, stack-frame variables, absolute file paths and process arguments are scrubbed before sending (`rattle/tracing.py`).
- Status polls, the phone page and subprocess spans are not traced.

## Licence

MIT
