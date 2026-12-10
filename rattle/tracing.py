"""Sentry setup and gen_ai span helpers (Sentry Python SDK 3.x, span streaming)."""

import json
import uuid
from contextlib import contextmanager
from typing import Iterator

import sentry_sdk

from rattle import config


def init_sentry(dsn: str | None) -> None:
    if not dsn:
        return
    sentry_sdk.init(
        dsn=dsn,
        traces_sample_rate=1.0,
        server_name="rattle",  # the default is the Mac's hostname
        data_collection={"gen_ai": {"inputs": True, "outputs": True}},
    )


def as_json(value) -> str:
    return json.dumps(value, separators=(",", ":"), default=str)


def span_id(span) -> str:
    """Span ID, or a random one when tracing is off, so reading ids stay unique."""
    try:
        sid = span.span_id
    except Exception:
        sid = None
    return sid or uuid.uuid4().hex[:16]


@contextmanager
def agent_span(question: str, model: str, mode: str) -> Iterator:
    attrs = {
        "sentry.op": "gen_ai.invoke_agent",
        "gen_ai.operation.name": "invoke_agent",
        "gen_ai.agent.name": config.AGENT_NAME,
        "gen_ai.request.model": model,
        "gen_ai.provider.name": "ollama",
        "gen_ai.input.messages": as_json([{"role": "user", "parts": [{"type": "text", "content": question}]}]),
        "rattle.mode": mode,
    }
    with sentry_sdk.start_span(name=f"invoke_agent {config.AGENT_NAME}", attributes=attrs) as span:
        yield span


@contextmanager
def tool_span(name: str, args: dict, description: str = "") -> Iterator:
    attrs = {
        "sentry.op": "gen_ai.execute_tool",
        "gen_ai.operation.name": "execute_tool",
        "gen_ai.tool.name": name,
        "gen_ai.tool.type": "function",
        "gen_ai.tool.call.arguments": as_json(args),
    }
    if description:
        attrs["gen_ai.tool.description"] = description
    with sentry_sdk.start_span(name=f"execute_tool {name}", attributes=attrs) as span:
        yield span


@contextmanager
def chat_span(model: str, messages: list) -> Iterator:
    """Manual chat span, used only when config.MANUAL_CHAT_SPANS is set (see spikes/NOTES.md)."""
    attrs = {
        "sentry.op": "gen_ai.chat",
        "gen_ai.operation.name": "chat",
        "gen_ai.request.model": model,
        "gen_ai.provider.name": "ollama",
        "gen_ai.input.messages": as_json(messages),
    }
    with sentry_sdk.start_span(name=f"chat {model}", attributes=attrs) as span:
        yield span


def mark_error(span, code: str, detail: str) -> None:
    span.status = "error"
    span.set_attribute("error.type", code)
    span.set_attribute("sentry.status.message", detail[:200])
