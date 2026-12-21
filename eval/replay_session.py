"""Ask the current agent a recorded session's questions again, on the phone data from the same seconds.

Every question starts at the second it was first asked: the store is rebuilt from the recording up
to that moment, then the recording plays on in real time while the agent answers. Conversations
carry over between follow-ups. This is a replay, not a new run on the machine.

    uv run python -m eval.replay_session --recording runs/treadmill-2026-12-19.jsonl \
        --starts eval/results/treadmill-v2-starts.json --out eval/results/v2after-treadmill-replay.jsonl
"""

import argparse
import asyncio
import json
import os
import time
import uuid
from pathlib import Path

from rattle.phone import handle_message
from rattle.readings import ReadingStore


class Playback:
    """A store filled up to one moment of a recording, which then keeps playing in real time."""

    def __init__(self, entries: list[dict], start_ms: float, monotonic=time.monotonic):
        self._now = 0.0
        self.store = ReadingStore(lambda: self._now)
        self._monotonic, self._start = monotonic, start_ms
        self._rest = iter(entries)
        self._pending: dict | None = None
        self.advance(start_ms)
        self._t0 = monotonic()

    def advance(self, to_ms: float) -> None:
        while True:
            e = self._pending or next(self._rest, None)
            if e is None or e["at_ms"] > to_ms:
                self._pending = e
                break
            self._pending, self._now = None, e["at_ms"]
            try:
                handle_message(e["msg"], self.store)
            except ValueError:
                pass  # same rule as the live socket: skip malformed messages
        self._now = to_ms

    async def run(self) -> None:
        while True:
            self.advance(self._start + (self._monotonic() - self._t0) * 1000)
            await asyncio.sleep(0.02)


async def main_async(args) -> None:
    import httpx
    from dotenv import load_dotenv
    from openai import AsyncOpenAI
    from sentry_sdk.traces import new_trace

    from eval.run_eval import load_questions
    from rattle import config
    from rattle.agent import Agent
    from rattle.server import ROOT, create_app
    from rattle.tools import Tools
    from rattle.tracing import init_sentry

    load_dotenv(ROOT / ".env")
    init_sentry(os.environ.get("SENTRY_DSN"), environment="treadmill-replay")
    entries = [json.loads(line) for line in args.recording.read_text().splitlines() if line.strip()]
    starts = json.loads(args.starts.read_text())
    client = AsyncOpenAI(base_url=config.OLLAMA_BASE_URL, api_key="ollama")
    await client.chat.completions.create(model=config.MODEL, messages=[{"role": "user", "content": "ok"}], max_tokens=1, reasoning_effort=config.REASONING_EFFORT)
    store = ReadingStore(lambda: 0.0)
    tools = Tools(store, mode="v2", baselines_path=ROOT / "baselines.json")
    agent = Agent(client, config.MODEL, tools, store, mode="v2")
    http = httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(store, {"v2": agent})), base_url="http://replay", timeout=300)
    conversations: dict[str, str] = {}
    for q in load_questions(args.questions):
        if q["id"] not in starts:
            continue
        conv = conversations[q["followup_of"]] if q["followup_of"] else f"replay-v2-{uuid.uuid4().hex[:8]}"
        conversations[q["id"]] = conv
        play = Playback(entries, starts[q["id"]] * 1000)
        for r in tools.store.readings(conv):
            play.store.record(r)  # earlier readings of this conversation can still be cited
        agent.store = tools.store = play.store
        task = asyncio.create_task(play.run())
        new_trace()  # one question, one trace: the in-process client would pass on a shared id
        try:
            resp = await http.post("/ask", json={"question": q["question"], "conversation_id": conv, "mode": "v2"})
        finally:
            task.cancel()
        row = {k: q[k] for k in ("id", "machine", "state", "setup", "question")} | {"replay": True, "conversation_id": conv}
        row |= resp.json() if resp.status_code == 200 else {"error": resp.text}
        with args.out.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(q["id"], "|", q["state"], "|", q["question"], "|", row.get("answer") or row.get("error"), "|", round(row.get("latency_ms", 0) / 1000, 1), flush=True)
    import sentry_sdk

    sentry_sdk.flush(10)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--recording", type=Path, required=True)
    p.add_argument("--starts", type=Path, required=True, help="JSON: question id to epoch seconds")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--questions", type=Path, default=Path(__file__).resolve().parent / "questions.yaml")
    args = p.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; replays are never mixed into one file")
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
