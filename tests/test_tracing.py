import sentry_sdk
from fastapi.testclient import TestClient

from rattle.readings import ReadingStore
from rattle.server import create_app
from rattle.tracing import init_sentry
from tests.test_agent import Capture
from tests.test_server import FakeAgent

PRIVATE = ("process.command_args", "user.ip_address", "client.address", "user_agent.original", "http.request.header.")


def run_app(clock, paths):
    Capture.spans = []
    init_sentry("https://k@o1.ingest.sentry.io/1", transport=Capture)
    try:
        client = TestClient(create_app(ReadingStore(clock), {"v1": FakeAgent(), "v2": FakeAgent()}))
        for method, path in paths:
            client.request(method, path, json={"question": "q", "conversation_id": "c", "mode": "v2"} if method == "POST" else None)
        sentry_sdk.flush()
        return list(Capture.spans)
    finally:
        sentry_sdk.init(dsn=None)


def test_spans_carry_no_personal_data(clock):
    spans = run_app(clock, [("POST", "/ask")])
    assert spans
    for s in spans:
        leaked = [k for k in s["attributes"] if k.startswith(PRIVATE)]
        assert leaked == [], (s["name"], leaked)
        assert s["attributes"].get("server.address", {}).get("value") in (None, "rattle")


def test_status_polls_are_not_traced(clock):
    spans = run_app(clock, [("GET", "/status"), ("GET", "/status"), ("POST", "/ask")])
    names = [s["name"] for s in spans]
    assert not any("status" in n for n in names), names
    assert any("ask" in n for n in names), names


def test_no_local_variables_in_errors():
    init_sentry("https://k@o1.ingest.sentry.io/1", transport=Capture)
    try:
        collect = sentry_sdk.get_client().options["data_collection"]
        assert collect["stack_frame_variables"] is False
        assert collect["user_info"] is False
    finally:
        sentry_sdk.init(dsn=None)


def test_subprocess_spans_are_not_sent():
    # The OpenAI SDK runs `file -b <python path>` for platform headers; the stdlib
    # integration names that span with the full path, which holds the macOS user name.
    import subprocess

    Capture.spans = []
    init_sentry("https://k@o1.ingest.sentry.io/1", transport=Capture)
    try:
        with sentry_sdk.start_span(name="outer"):
            subprocess.run(["true"], check=True)
        sentry_sdk.flush()
        names = [s["name"] for s in Capture.spans]
        assert names == ["outer"], names
    finally:
        sentry_sdk.init(dsn=None)
