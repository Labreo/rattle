import argparse
import asyncio
import dataclasses
import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from rattle.phone import handle_message
from rattle.readings import ReadingStore
from rattle.replay import Recorder, play
from rattle.tools import Tools

ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = ROOT / "web"


class AskBody(BaseModel):
    question: str
    conversation_id: str
    mode: Literal["v1", "v2"] = "v2"


def trace_url(org: str | None, trace_id: str) -> str | None:
    # Format to confirm against a real trace (plan Task 7).
    if not org or not trace_id:
        return None
    return f"https://{org}.sentry.io/explore/traces/trace/{trace_id}/"


async def _warm(warm) -> None:
    # A cold model load made the first chat call 20.2 s (spikes/NOTES.md). Load it once at
    # startup; if the model server is down, the first question reports that instead.
    try:
        await warm()
    except Exception as e:
        print(f"model warm-up failed: {e}")


def create_app(
    store: ReadingStore,
    agents: dict,
    sentry_org: str | None = None,
    recorder: Recorder | None = None,
    replay_path: Path | None = None,
    baselines_path: Path = ROOT / "baselines.json",
    warm=None,
) -> FastAPI:
    status_tools = Tools(store, mode="v2", baselines_path=baselines_path)

    @asynccontextmanager
    async def lifespan(_app):
        task = asyncio.create_task(play(replay_path, store, loops=10_000)) if replay_path else None
        warm_task = asyncio.create_task(_warm(warm)) if warm else None
        yield
        for t in (task, warm_task):
            if t:
                t.cancel()

    app = FastAPI(lifespan=lifespan)
    if WEB_DIR.exists():
        app.mount("/web", StaticFiles(directory=WEB_DIR), name="web")

    @app.get("/")
    async def ui():
        return FileResponse(WEB_DIR / "ui.html")

    @app.get("/phone")
    async def phone():
        return FileResponse(WEB_DIR / "phone.html")

    @app.get("/status")
    async def status():
        return await status_tools.run("phone_status", {}, "status", "status")

    @app.post("/ask")
    async def ask(body: AskBody):
        try:
            result = await agents[body.mode].ask(body.question, body.conversation_id)
        except Exception as e:  # model server down, model missing, timeout
            raise HTTPException(status_code=502, detail=f"model call failed: {e}") from e
        out = dataclasses.asdict(result)
        out["trace_url"] = trace_url(sentry_org, result.trace_id)
        out["mode"] = body.mode
        return out

    @app.websocket("/ws/phone")
    async def ws_phone(ws: WebSocket):
        await ws.accept()
        try:
            while True:
                text = await ws.receive_text()
                try:
                    msg = json.loads(text)
                    if isinstance(msg, dict) and msg.get("type") == "ping":
                        await ws.send_json({"type": "pong"})
                        continue
                    handle_message(msg, store)
                except (ValueError, TypeError):
                    continue  # malformed message: skip it, keep the socket
                if recorder:
                    recorder.write(msg, at_ms=store.now_ms())
        except WebSocketDisconnect:
            return

    return app


def main() -> None:
    import uvicorn
    from dotenv import load_dotenv
    from openai import AsyncOpenAI

    from rattle import config
    from rattle.agent import Agent
    from rattle.tracing import init_sentry

    p = argparse.ArgumentParser(description="Rattle: phone-sensor agent traced with Sentry")
    p.add_argument("--record", type=Path, help="append phone messages to this JSONL file")
    p.add_argument("--replay", type=Path, help="feed a recorded JSONL file instead of a live phone")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()

    load_dotenv(ROOT / ".env")
    init_sentry(os.environ.get("SENTRY_DSN"))
    store = ReadingStore(lambda: time.time() * 1000)
    client = AsyncOpenAI(base_url=config.OLLAMA_BASE_URL, api_key="ollama")
    agents = {
        mode: Agent(client, config.MODEL, Tools(store, mode=mode, baselines_path=ROOT / "baselines.json"), store, mode=mode)
        for mode in ("v1", "v2")
    }
    recorder = Recorder(args.record) if args.record else None
    async def warm():
        await client.chat.completions.create(
            model=config.MODEL, messages=[{"role": "user", "content": "ok"}], max_tokens=1,
            reasoning_effort=config.REASONING_EFFORT,
        )

    app = create_app(store, agents, os.environ.get("SENTRY_ORG"), recorder, args.replay, warm=warm)
    # 0.0.0.0 so the phone on the same Wi-Fi can reach the page.
    uvicorn.run(app, host="0.0.0.0", port=args.port)


if __name__ == "__main__":
    main()
