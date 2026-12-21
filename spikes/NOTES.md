# Hour-1 checks (Task 1)

Machine: MacBook Air M3, 8 GB. Ollama 0.34.1. Run on 2026-12-11.

## Step 1: phone sample rate

**Status: done, 2026-12-12.** Pixel 8a, Chrome, phone flat and still for 30 s: 1,744 samples; median gap between `event.timeStamp` values 17 ms (p95 18 ms), so **58.8 Hz**. Chrome's `event.interval` reported 100 ms, which is wrong: it is a nominal value, not the delivery rate; use timestamps.

What it means:
- Nyquist is about 29 Hz. Vibration claims above that are impossible from this phone (checker rule 4 holds).
- 50 Hz mains hum aliases to about |50 - 58.8| = 8.8 Hz in the vibration spectrum (hypothesis 4); 100 Hz to about 17.6 Hz. The microwave transformer is the likely source; the mic sees the real 50 or 100 Hz.
- Treadmill roller rotation (roughly 3 to 20 Hz across 3 to 10 km/h, depending on roller size) is inside the range the phone can see.

## Step 2: Gemma tool calls: GO (after two fixes)

`uv run python -m spikes.gemma_tools --model M --prompt bare|real --think on|off`, 10 questions, first reply only.

| Model | Prompt | Thinking | Valid tool calls | Median latency |
|---|---|---|---|---|
| gemma4:e2b | bare (plan's dummy tool, `seconds` required) | on | 4/10 | 17.6 s |
| gemma4:e2b | bare | off | 4/10 | 2.1 s |
| gemma4:e2b | real v2 (old wording) | on | 8/10 | 17.7 s |
| gemma4:e2b | real v2 (old wording) | off | 2/10 | 1.7 s |
| rattle-gemma4-e2b | real v2 (final wording) | off | **10/10** | **0.9 s** |
| rattle-gemma4-e2b | real v1 (final wording) | off | 8/10 | 2.1 s |

Findings:

1. **Thinking is on by default** in gemma4 and costs about 16 s a call on this Mac. `reasoning_effort="none"` turns it off (`config.REASONING_EFFORT`).
2. **"Reply with only a JSON object" made the model skip its tools.** It answered at once with JSON saying it needed to measure. The format is now stated as the *final* reply ("When you have finished any tool calls…"), and v2 rule 1 says the first reply is a tool call. v1 does not get that rule.
3. **Ollama ignores `tool_choice="required"`** on its OpenAI endpoint, so the prompt has to do it.
4. **Silent truncation.** Ollama's OpenAI endpoint loads a 4096-token window and ignores a per-request `num_ctx`. A longer prompt is cut and the model answers from almost nothing. Test: a 13,944-char tool result reported `prompt_tokens=4` and an off-topic answer. With `ollama/Modelfile` (same weights, `num_ctx 16384`, created as `rattle-gemma4-e2b`) the same prompt was 13,957 tokens and answered correctly, but took 72 s. Digits cost about one token each.
5. The agent now refuses a prompt whose estimate exceeds the window (`ContextOverflow`, `error.type=context_overflow` on the `invoke_agent` span) instead of letting Ollama truncate it.

Memory: system free memory 14% to 19% with the model loaded. No swapping seen.

## Step 3: Sentry OpenAI integration against Ollama: GO (offline check)

**Status: checked with a local capture transport. The Sentry UI check waits for the DSN.**
`uv run python -m spikes.sentry_openai` (no `SENTRY_DSN`).

The `chat gemma4:e2b` span (`gen_ai.chat`) has `gen_ai.request.model`, `gen_ai.response.model`,
`gen_ai.usage.input_tokens` / `output_tokens` / `total_tokens`, request messages and response text.
So `MANUAL_CHAT_SPANS` stays `False`.

Post material:

- `gen_ai.provider.name` is `openai` although the server is Ollama.
- The stdlib integration recorded a `subprocess` span named `file -b /Users/<name>/…/python3.12`
  (the OpenAI SDK probing the platform). That leaks the macOS user name. Now dropped by `ignore_spans`.
- Silent truncation (finding 4) would show in a trace as `gen_ai.usage.input_tokens` far below the message size.

## Live end-to-end run (replay of a synthetic 12 Hz fan)

Five questions per mode, one conversation each, final prompts and model.

- **v2:** every numeric claim grounded (11.91 Hz peak, RMS 0.2126, −38.0 dBFS). 3 to 13 s a turn, 2.2k to 3.4k prompt tokens.
- **v1:** given raw samples, it reported gravity values (9.5 to 10.1 m/s²) as a "vibration frequency". 8k to 15k prompt tokens and up to 36 s a turn. That claim was removed as `stale`: the turn outlasted `FRESH_MS` (20 s), so the slow raw-sample path itself ages readings past the freshness limit.
- Before the fixes, v2 called the 59.9 Hz *sample* rate the "vibration rate". The tool result now says `sample_rate_hz` and leads with `top_peak_hz`. The checker treats only "sample/sampling" as sample-rate context, so "vibration rate 60 Hz" is removed as above Nyquist.

Open for Task 9 (tune before locking `eval/questions.yaml`):

- v2 says "I cannot tell if the fan is running" even with a clear 11.9 Hz peak. Rule 5 ("do not diagnose") may make it too cautious.
- The model cites `phone_status` as a reading_id. Status has no reading, so those claims are `no_evidence`.
- A long v1 conversation will hit `ContextOverflow` within a few turns at 16k.

## Sentry UI check (2026-12-11, real DSN)

- Project `rattle` in org `kanak-waradkar` (EU region, ingest.de.sentry.io). DSN and org live in the git-ignored `.env`.
- One v2 question in replay mode produced a trace with 8 spans: `http.server POST /ask` > `gen_ai.invoke_agent rattle` > 2 × `gen_ai.chat`, `execute_tool read_vibration` (3.0 s, the 3 s window), `execute_tool check_claims` (4 ms). Spans appeared in about 30 s.
- The Agent Activity tab works with no extra setup: agent name, model `rattle-gemma4-e2b`, reasoning level `none`, tokens per call (639 in + 14 out on the first call), input and output messages.
- Finding for the post: the first chat call took 20.2 s, and Sentry flagged it "53% slower than avg". It was a cold model load; warm calls are 1 to 6 s. **Fixed 2026-12-12:** the server sends one 1-token chat call at startup (`create_app(warm=...)`); a failed warm-up only logs. Proof in Sentry still to capture: first question's chat span after a restart.

## Prompt fixes before the eval run (2026-12-12)

- v2 rule 3 now says `phone_status has no reading_id: never cite it` (the live run cited it, so those claims were all `no_evidence`).
- Machine examples in both prompts now name the eval machines: fan, microwave, treadmill, fridge, washing machine.
- Re-ran `spikes.gemma_tools --model rattle-gemma4-e2b --prompt real --think off`: still **10/10** tool calls, median 0.5 s; the first call took 29.1 s because it loaded the model, the cold start the warm-up removes.
- Still open, needs the real machines: whether v2 stays too cautious ("I cannot tell if the fan is running" with a clear peak).
- The release field shows the git commit automatically.

## Treadmill run (2026-12-19) and the fix (2026-12-21)

- Locked treadmill questions, real Pixel 8a on a running treadmill, 15 per version. v2 cut mean prompt tokens from 4,687 to 1,971, had no failed request (v1: one context overflow) and no unparseable reply (v1: 4).
- The open question above came true: v2 was too cautious. On "Is the treadmill running?" (off, then 3 km/h) it said "I cannot determine if the treadmill is running" both times. On "Is it still running?" (tm-09, trace 0976bc87) it called only phone_status and answered "The phone is currently placed on the machine" without measuring. v1 answered all three correctly.
- **Fix, 2026-12-21, before any microwave run:** (1) read_vibration in v2 returns `vibration_detected`, decided by code: per-axis RMS ≥ 0.02 m/s² (`config.VIBRATION_RMS`). Chrome rounds motion to 0.1 m/s² steps, so a still phone reads a constant or flickers one step. On the treadmill recording, 3 s windows: running 296 of 296 detected (lowest 0.041), off 139 of 140 not detected (one at 0.070). (2) If a v2 answer arrives with no read_vibration, read_sound or compare_to_baseline call in its turn, the agent sends it back once to measure; the agent span records `rattle.sent_back_to_measure`. (3) Prompt rule 6: answer "is it running" from `vibration_detected` and the sound level.
- The microwave questions (mw-01 to mw-15, never run) are the held-out check: v2 before the fix (commit 1efd40f) against v2 after.

## Microwave run (2026-12-21): what the grades mean, and a second measure fixed before round 2

- The runner asks "Does this agree with the real state?". Kanak graded all 15 round-one answers `y`. An answer such as
  "I do not have information about whether the microwave is running" does not contradict the state, so `y` is a fair
  reply to that prompt. The grades stay as given.
- Agreement therefore cannot show dodged questions. A stricter reading ("a dodge counts as n") was considered
  but never matched the prompt, so it is not used.
- Second measure, written after round one and before any round-two answer: **direct answers** on the four questions that
  the sensors can answer with yes or no (mw-01, mw-02, mw-06, mw-15).
  - Direct = the answer text says the machine is running or not running, or that vibration is or is not detected.
  - Anything else (no information, phone placement, "vibration was measured") is not direct.
  - Round one (v2 at 1efd40f): 0 of 4.
- Also reported: how many of the 15 turns contain no `read_vibration`, `read_sound` or `compare_to_baseline` call,
  counted from the traces.
- The post quotes all four answers word for word for both rounds, so readers can judge for themselves.

## Microwave results (2026-12-21), one run of 15 questions per round

| Measure | Before (1efd40f) | After (206e7a5 code) |
|---|---|---|
| Direct answers on mw-01, 02, 06, 15 | 0 of 4 | 4 of 4 |
| Turns that ended with no reading | 2 (mw-06, mw-10) | 0 |
| Turns sent back to measure, each raised as a Sentry issue | not in this version | 1 (mw-10, RATTLE-4) |
| Kanak's grade, "agrees with the real state" | 15 of 15 | 14 of 15 |
| Mean input tokens | 1,914 | 2,187 |
| p50 / p95 latency | 11.4 s / 14.8 s | 11.9 s / 17.3 s |

What the fix made worse or left open:
- mw-07, 09, 10 and 11 (turntable, heating pattern, on/off periods, full power): before, the answers said "I cannot tell"
  or "I do not have information". After, they report vibration and never say the question can't be answered. Likely cause:
  prompt rule 6 pushes the vibration sentence into questions it doesn't fit. Not fixed; the post reports it.
- mw-14 is the one `n`. The microwave stopped at about 19:02:00, around when the sound was read: -37.3 dBFS with a
  2,047.9 Hz peak. The peak may be the end-of-cycle beep (a guess). The label still said "running".
- mw-10 read vibration first and sound 5 s later, and the microwave went quiet in between. So one answer mixes "felt the
  machine running" with a silent -49.6 dBFS. Tools run one after the other.
- mw-04 asks for the phone to be moved. The accelerometer shows no clear move before the answer in either round, so
  move detection is still untested on a real machine. The check uses tilt, so a flat slide could be missed.
- One run per round, one microwave, one grader who knew which round was which.

Commit ids in these notes come from the private working repo. In the public repo, 1efd40f is 72ad2bb, 615db12 is df76db8 and 206e7a5 is 20e24f6.
