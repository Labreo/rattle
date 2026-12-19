import socket
import threading
import time

import uvicorn
from fastapi.testclient import TestClient

from rattle.agent import AgentResult
from rattle.claims import Claim, Verdict
from rattle.readings import ReadingStore
from rattle.server import create_app
from tests.conftest import vib_rows


class FakeAgent:
    def __init__(self):
        self.asked = []

    async def ask(self, question, conversation_id):
        self.asked.append((question, conversation_id))
        kept = Claim("Peak at 12 Hz", "abc123")
        gone = Claim("Motor is failing", None)
        return AgentResult(
            answer="The fan is running.",
            verdicts=[Verdict(kept, True, "ok"), Verdict(gone, False, "no_evidence")],
            shown_claims=[kept],
            parse_error=None,
            tokens_in=10,
            tokens_out=5,
            latency_ms=12.0,
            tool_errors=0,
            trace_id="t" * 32,
        )


def make(clock, **kw):
    store = ReadingStore(clock)
    agents = {"v1": FakeAgent(), "v2": FakeAgent()}
    return store, agents, TestClient(create_app(store, agents, sentry_org="acme", **kw))


def test_phone_ws_feeds_store(clock):
    store, _, client = make(clock)
    with client.websocket_connect("/ws/phone") as ws:
        ws.send_json({"type": "accel", "rows": vib_rows(seconds=2)})
        ws.send_json({"type": "sound", "peaks": [[100.0, 0.5]], "level_dbfs": -40.0})
        ws.send_json({"type": "place"})
        ws.send_json({"type": "ping"})  # flush: server answers pings after handling earlier messages
        assert ws.receive_json() == {"type": "pong"}
    assert len(store.window(1).t_ms) > 50
    assert store.latest_sound(1_000).peaks == [(100.0, 0.5)]
    assert store.placed()


def test_phone_ws_ignores_bad_message(clock):
    store, _, client = make(clock)
    with client.websocket_connect("/ws/phone") as ws:
        ws.send_text("not json")
        ws.send_json({"type": "accel", "rows": "garbage"})
        ws.send_json({"type": "accel", "rows": vib_rows(seconds=1)})
        ws.send_json({"type": "ping"})
        assert ws.receive_json() == {"type": "pong"}
    assert len(store.window(1).t_ms) > 50


def test_ask_returns_result(clock):
    _, agents, client = make(clock)
    r = client.post("/ask", json={"question": "Is the fan on?", "conversation_id": "c1", "mode": "v2"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "The fan is running."
    assert body["shown_claims"][0]["reading_id"] == "abc123"
    assert body["trace_url"].startswith("https://acme.sentry.io/") and "t" * 32 in body["trace_url"]
    assert [v["reason"] for v in body["verdicts"]] == ["ok", "no_evidence"]
    assert agents["v2"].asked == [("Is the fan on?", "c1")] and agents["v1"].asked == []


def test_ask_rejects_unknown_mode(clock):
    _, _, client = make(clock)
    r = client.post("/ask", json={"question": "q", "conversation_id": "c1", "mode": "v9"})
    assert r.status_code == 422


def test_recorder_receives_phone_messages(clock, tmp_path):
    from rattle.replay import Recorder

    path = tmp_path / "run.jsonl"
    store, _, client = make(clock, recorder=Recorder(path))
    with client.websocket_connect("/ws/phone") as ws:
        ws.send_json({"type": "accel", "rows": vib_rows(seconds=1)})
        ws.send_json({"type": "ping"})
        ws.receive_json()
    assert len(path.read_text().splitlines()) == 1


def test_place_before_samples_keeps_socket(clock):
    store, _, client = make(clock)
    with client.websocket_connect("/ws/phone") as ws:
        ws.send_json({"type": "place"})
        ws.send_json({"type": "ping"})
        assert ws.receive_json() == {"type": "pong"}
    assert not store.placed()


class BrokenAgent:
    async def ask(self, question, conversation_id):
        raise RuntimeError("model 'gemma4:e2b' not found")


def test_ask_model_failure_returns_502(clock):
    store = ReadingStore(clock)
    client = TestClient(create_app(store, {"v1": BrokenAgent(), "v2": BrokenAgent()}))
    r = client.post("/ask", json={"question": "q", "conversation_id": "c1", "mode": "v2"})
    assert r.status_code == 502
    assert "not found" in r.json()["detail"]


def test_model_is_warmed_at_startup(clock):
    # Sentry UI check (spikes/NOTES.md): the first chat call took 20.2 s, a cold model load;
    # warm calls take 1 to 6 s. The server loads the model once when it starts.
    calls = []

    async def warm():
        calls.append("warm")

    store = ReadingStore(clock)
    app = create_app(store, {"v1": FakeAgent(), "v2": FakeAgent()}, warm=warm)
    with TestClient(app):
        pass
    assert calls == ["warm"]


def test_failed_warmup_does_not_stop_the_server(clock):
    async def warm():
        raise ConnectionError("ollama not running")

    store = ReadingStore(clock)
    with TestClient(create_app(store, {"v1": FakeAgent(), "v2": FakeAgent()}, warm=warm)) as client:
        assert client.get("/status").status_code == 200


def test_phone_ws_opens_on_a_real_server(clock):
    # TestClient fakes the socket, so it passes even when uvicorn has no WebSocket library
    # and answers every phone with 404.
    store = ReadingStore(clock)
    server = uvicorn.Server(uvicorn.Config(create_app(store, {}), host="127.0.0.1", port=0, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.time() + 10
        while not server.started and time.time() < deadline:
            time.sleep(0.02)
        port = server.servers[0].sockets[0].getsockname()[1]
        with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
            s.sendall(
                b"GET /ws/phone HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                b"Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n"
            )
            assert s.recv(1024).startswith(b"HTTP/1.1 101")
    finally:
        server.should_exit = True
        thread.join(timeout=5)
