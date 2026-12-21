import asyncio
import json
import time
from dataclasses import dataclass
from typing import Literal

import sentry_sdk
import sentry_sdk.ai

from rattle import config, prompts, tracing
from rattle.claims import Answer, Claim, Verdict, check, parse_answer
from rattle.readings import ReadingStore
from rattle.tools import TOOL_SCHEMAS, Tools

_DESCRIPTIONS = {s["function"]["name"]: s["function"]["description"] for s in TOOL_SCHEMAS}


@dataclass(frozen=True)
class AgentResult:
    answer: str
    verdicts: list[Verdict]
    shown_claims: list[Claim]
    parse_error: str | None
    tokens_in: int
    tokens_out: int
    latency_ms: float
    tool_errors: int
    trace_id: str


def _assistant_message(msg) -> dict:
    out: dict = {"role": "assistant", "content": msg.content or ""}
    if msg.tool_calls:
        out["tool_calls"] = [
            {"id": tc.id, "type": "function", "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
            for tc in msg.tool_calls
        ]
    return out


def _raise_issue(message: str, fingerprint: list[str], **tags: str) -> None:
    """A Sentry issue for a failure the code caught, grouped by fingerprint, linked to this trace."""
    with sentry_sdk.new_scope() as scope:
        scope.fingerprint = fingerprint
        for k, v in tags.items():
            scope.set_tag(k, v)
        sentry_sdk.capture_message(message, level="warning")


class ContextOverflow(RuntimeError):
    """The prompt would not fit the model's window; Ollama would truncate it silently."""


def estimate_tokens(text: str) -> int:
    """Upper-ish estimate for gemma: digits, spaces and punctuation are about one token each
    (measured: 13,944 chars of numbers were 13,957 tokens), letters about four to a token."""
    letters = sum(ch.isalpha() for ch in text)
    return (len(text) - letters) + letters // 4


class Agent:
    def __init__(self, client, model: str, tools: Tools, store: ReadingStore, mode: Literal["v1", "v2"]):
        self.client = client
        self.model = model
        self.tools = tools
        self.store = store
        self.mode = mode
        self._history: dict[str, list[dict]] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    async def _chat(self, messages: list[dict]):
        needed = estimate_tokens(json.dumps(messages) + json.dumps(TOOL_SCHEMAS)) + config.MAX_OUTPUT_TOKENS
        if needed > config.NUM_CTX:
            raise ContextOverflow(f"prompt needs about {needed} tokens, the model window is {config.NUM_CTX}")
        call = self.client.chat.completions.create(
            model=self.model, messages=messages, tools=TOOL_SCHEMAS, reasoning_effort=config.REASONING_EFFORT
        )
        if not config.MANUAL_CHAT_SPANS:
            return await call
        with tracing.chat_span(self.model, messages) as span:
            resp = await call
            span.set_attribute("gen_ai.response.model", resp.model)
            span.set_attribute("gen_ai.usage.input_tokens", resp.usage.prompt_tokens)
            span.set_attribute("gen_ai.usage.output_tokens", resp.usage.completion_tokens)
            return resp

    async def _run_tool(self, tc, conversation_id: str) -> tuple[dict, bool]:
        name = tc.function.name
        try:
            args = json.loads(tc.function.arguments or "{}")
            if not isinstance(args, dict):
                raise ValueError("arguments must be a JSON object")
        except (ValueError, json.JSONDecodeError) as e:
            args, bad = {"_raw": tc.function.arguments}, str(e)
        else:
            bad = None
        with tracing.tool_span(name, args, _DESCRIPTIONS.get(name, "")) as span:
            if bad is not None:
                result = {"error": "bad_arguments", "detail": bad}
            else:
                result = await self.tools.run(name, args, tracing.span_id(span), conversation_id)
            if "error" in result:
                tracing.mark_error(span, result["error"], result.get("detail", ""))
            span.set_attribute("gen_ai.tool.call.result", tracing.as_json(result))
        return result, "error" in result

    async def ask(self, question: str, conversation_id: str) -> AgentResult:
        # One turn at a time per conversation: interleaved turns corrupt the tool-call history.
        async with self._locks.setdefault(conversation_id, asyncio.Lock()):
            return await self._ask_locked(question, conversation_id)

    async def _ask_locked(self, question: str, conversation_id: str) -> AgentResult:
        sentry_sdk.ai.set_conversation_id(conversation_id)
        system = prompts.SYSTEM_V2 if self.mode == "v2" else prompts.SYSTEM_V1
        history = self._history.setdefault(conversation_id, [{"role": "system", "content": system}])
        mark = len(history)
        history.append({"role": "user", "content": question})
        try:
            return await self._ask(question, conversation_id, history)
        except Exception:
            del history[mark:]  # a failed turn must not leave a dangling user message
            raise

    async def _ask(self, question: str, conversation_id: str, history: list[dict]) -> AgentResult:
        started = time.perf_counter()
        asked_ms = self.store.now_ms()  # readings count as fresh from here, however slow the model is
        tokens_in = tokens_out = tool_errors = 0
        raw: str | None = None
        measured = sent_back = False

        with tracing.agent_span(question, self.model, self.mode) as span:
            for _ in range(config.MAX_AGENT_STEPS):
                try:
                    resp = await self._chat(history)
                except ContextOverflow as e:
                    tracing.mark_error(span, "context_overflow", str(e))
                    raise
                tokens_in += resp.usage.prompt_tokens
                tokens_out += resp.usage.completion_tokens
                msg = resp.choices[0].message
                history.append(_assistant_message(msg))
                if not msg.tool_calls:
                    if self.mode == "v2" and not measured and not sent_back:
                        # Treadmill run tm-09: v2 answered after phone_status alone. Ask once.
                        sent_back = True
                        _raise_issue("Agent answered without measuring; sent back to measure", ["sent-back-to-measure"], mode=self.mode)
                        history.append({"role": "user", "content": config.SEND_BACK_TO_MEASURE})
                        continue
                    raw = msg.content or ""
                    break
                for tc in msg.tool_calls:
                    measured |= tc.function.name in config.READING_TOOLS
                    result, failed = await self._run_tool(tc, conversation_id)
                    tool_errors += failed
                    history.append({"role": "tool", "tool_call_id": tc.id, "content": tracing.as_json(result)})

            if raw is None:
                ans = Answer(f"Stopped after {config.MAX_AGENT_STEPS} steps without an answer.", [], "step_limit")
            else:
                ans = parse_answer(raw)

            with tracing.tool_span("check_claims", {"claims": len(ans.claims)}) as cs:
                verdicts = check(ans, self.store, conversation_id, asked_ms)
                cs.set_attribute(
                    "gen_ai.tool.call.result",
                    tracing.as_json([{"text": v.claim.text, "reading_id": v.claim.reading_id, "kept": v.kept, "reason": v.reason} for v in verdicts]),
                )
            removed = sum(not v.kept for v in verdicts)
            for v in verdicts:
                if not v.kept:
                    _raise_issue(f"Claim removed: {v.reason}", ["claim-removed", v.reason], mode=self.mode, claim=v.claim.text[:200])
            shown = [v.claim for v in verdicts if v.kept] if self.mode == "v2" else list(ans.claims)

            span.set_attribute("gen_ai.usage.input_tokens", tokens_in)
            span.set_attribute("gen_ai.usage.output_tokens", tokens_out)
            span.set_attribute("gen_ai.usage.total_tokens", tokens_in + tokens_out)
            span.set_attribute("gen_ai.output.messages", tracing.as_json([{"role": "assistant", "parts": [{"type": "text", "content": ans.answer}]}]))
            span.set_attribute("rattle.claims.total", len(verdicts))
            span.set_attribute("rattle.claims.removed", removed)
            span.set_attribute("rattle.tool_errors", tool_errors)
            span.set_attribute("rattle.sent_back_to_measure", sent_back)
            if ans.parse_error:
                span.set_attribute("rattle.parse_error", ans.parse_error)
            trace_id = getattr(span, "trace_id", None) or ""

        return AgentResult(
            answer=ans.answer,
            verdicts=verdicts,
            shown_claims=shown,
            parse_error=ans.parse_error,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_ms=(time.perf_counter() - started) * 1000,
            tool_errors=tool_errors,
            trace_id=trace_id,
        )
