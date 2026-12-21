import json
from types import SimpleNamespace as NS

import pytest
import sentry_sdk
from sentry_sdk.transport import Transport

from rattle import config
from rattle.agent import Agent
from rattle.readings import ReadingStore
from rattle.tools import Tools
from tests.conftest import no_sleep


class Capture(Transport):
    spans: list[dict] = []
    events: list[dict] = []

    def capture_envelope(self, envelope):
        for item in envelope.items:
            if item.type == "span" and item.payload.json:
                Capture.spans.extend(item.payload.json["items"])
            if item.type == "event" and item.payload.json:
                Capture.events.append(item.payload.json)


@pytest.fixture
def spans():
    Capture.spans = []
    Capture.events = []
    sentry_sdk.init(dsn="https://k@o1.ingest.sentry.io/1", transport=Capture, traces_sample_rate=1.0)

    def collect():
        sentry_sdk.flush()
        return [
            {"name": s["name"], "status": s["status"], **{k: v["value"] for k, v in s["attributes"].items()}}
            for s in Capture.spans
        ]

    yield collect
    sentry_sdk.init(dsn=None)


def tool_call(name, args, cid="call_1"):
    fn = NS(name=name, arguments=args if isinstance(args, str) else json.dumps(args))
    return NS(id=cid, type="function", function=fn)


def response(content=None, tool_calls=None, tokens=(100, 20)):
    msg = NS(role="assistant", content=content, tool_calls=tool_calls)
    return NS(
        id="resp_1",
        model=config.MODEL,
        choices=[NS(message=msg, finish_reason="tool_calls" if tool_calls else "stop")],
        usage=NS(prompt_tokens=tokens[0], completion_tokens=tokens[1], total_tokens=sum(tokens)),
    )


class FakeClient:
    """OpenAI-style async client. `script` is a list of callables(messages) -> response."""

    def __init__(self, script):
        self.script = list(script)
        self.calls: list[list[dict]] = []
        self.chat = NS(completions=NS(create=self._create))

    async def _create(self, model, messages, tools=None, **kwargs):
        self.calls.append([dict(m) for m in messages])
        self.kwargs = kwargs
        step = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        return step(messages)


def last_tool_reading_id(messages) -> str:
    tool_msgs = [m for m in messages if m["role"] == "tool"]
    return json.loads(tool_msgs[-1]["content"])["reading_id"]


def answer_citing_last_reading(text="Strongest vibration at 12 Hz"):
    def step(messages):
        rid = last_tool_reading_id(messages)
        body = {"answer": "The fan is running.", "claims": [{"text": text, "reading_id": rid}]}
        return response(content=json.dumps(body))

    return step


def make_agent(store, client, mode, tmp_path):
    tools = Tools(store, mode=mode, baselines_path=tmp_path / "b.json", sleep=no_sleep)
    return Agent(client, config.MODEL, tools, store, mode=mode)


UNCITED = lambda _m: response(content=json.dumps({"answer": "It's fine.", "claims": [{"text": "The fan runs at 12 Hz"}]}))


async def test_tool_then_answer(store, tmp_path, spans):
    client = FakeClient([lambda _m: response(tool_calls=[tool_call("read_vibration", {"seconds": 3})]), answer_citing_last_reading()])
    result = await make_agent(store, client, "v2", tmp_path).ask("Is the fan on?", "c1")
    assert [v.reason for v in result.verdicts] == ["ok"]
    assert len(result.shown_claims) == 1
    assert (result.tokens_in, result.tokens_out) == (200, 40)
    names = {s["name"] for s in spans()}
    assert {"invoke_agent rattle", "execute_tool read_vibration", "execute_tool check_claims"} <= names


async def test_slow_answer_keeps_a_reading_taken_for_this_question(clock, store, tmp_path):
    # Seen in Sentry: v2 read the fan, then took 31.6 s to answer, and check_claims removed its
    # own 11.91 Hz peak as "stale". Freshness counts from when the question was asked.
    def slow_answer(messages):
        clock.now += config.FRESH_MS + 5_000
        return answer_citing_last_reading()(messages)

    client = FakeClient([lambda _m: response(tool_calls=[tool_call("read_vibration", {"seconds": 3})]), slow_answer])
    result = await make_agent(store, client, "v2", tmp_path).ask("Is the fan on?", "c1")
    assert [v.reason for v in result.verdicts] == ["ok"]


async def test_v1_shows_unchecked_claims(store, tmp_path):
    result = await make_agent(store, FakeClient([UNCITED]), "v1", tmp_path).ask("Is the fan on?", "c1")
    assert [v.reason for v in result.verdicts] == ["no_evidence"]
    assert len(result.shown_claims) == 1


async def test_v2_hides_removed_claims(store, tmp_path):
    result = await make_agent(store, FakeClient([UNCITED]), "v2", tmp_path).ask("Is the fan on?", "c1")
    assert [v.reason for v in result.verdicts] == ["no_evidence"]
    assert result.shown_claims == []


async def test_tool_error_counts(clock, tmp_path, spans):
    empty = ReadingStore(clock)
    client = FakeClient([lambda _m: response(tool_calls=[tool_call("read_vibration", {"seconds": 3})]), UNCITED])
    result = await make_agent(empty, client, "v2", tmp_path).ask("Is the fan on?", "c1")
    assert result.tool_errors == 1
    assert result.answer == "It's fine."
    tool = [s for s in spans() if s["name"] == "execute_tool read_vibration"][0]
    assert tool["status"] == "error"
    assert tool["error.type"] == "no_samples"


async def test_malformed_tool_arguments_count(store, tmp_path):
    client = FakeClient([lambda _m: response(tool_calls=[tool_call("read_vibration", "{seconds: five")]), UNCITED])
    result = await make_agent(store, client, "v2", tmp_path).ask("Is the fan on?", "c1")
    assert result.tool_errors == 1
    tool_msg = [m for m in client.calls[-1] if m["role"] == "tool"][0]
    assert json.loads(tool_msg["content"])["error"] == "bad_arguments"


async def test_step_limit(store, tmp_path):
    client = FakeClient([lambda _m: response(tool_calls=[tool_call("phone_status", {})])])
    result = await make_agent(store, client, "v2", tmp_path).ask("Is the fan on?", "c1")
    assert len(client.calls) == config.MAX_AGENT_STEPS
    assert result.parse_error == "step_limit"


async def test_conversation_history_kept(store, tmp_path):
    # v1: one model call per question, so calls[n] is question n (v2 may send the model back).
    client = FakeClient([UNCITED])
    agent = make_agent(store, client, "v1", tmp_path)
    await agent.ask("Is the fan on?", "c1")
    await agent.ask("And now?", "c1")
    contents = [m.get("content") for m in client.calls[1]]
    assert "Is the fan on?" in contents and "And now?" in contents
    await agent.ask("Other machine?", "c2")
    assert "Is the fan on?" not in [m.get("content") for m in client.calls[2]]


async def test_conversation_id_set(store, tmp_path, spans):
    await make_agent(store, FakeClient([UNCITED]), "v2", tmp_path).ask("Is the fan on?", "conv-42")
    captured = spans()
    assert captured and all(s.get("gen_ai.conversation.id") == "conv-42" for s in captured)


async def test_failed_model_call_rolls_back_history(store, tmp_path):
    def boom(_m):
        raise RuntimeError("model down")

    client = FakeClient([boom, UNCITED])
    agent = make_agent(store, client, "v2", tmp_path)
    with pytest.raises(RuntimeError):
        await agent.ask("First?", "c1")
    await agent.ask("Second?", "c1")
    contents = [m.get("content") for m in client.calls[-1]]
    assert "First?" not in contents and "Second?" in contents


async def test_concurrent_asks_on_one_conversation_take_turns(store, tmp_path):
    import asyncio

    class SlowClient(FakeClient):
        async def _create(self, model, messages, tools=None, **_):
            await asyncio.sleep(0.01)
            return await super()._create(model, messages, tools)

    client = SlowClient([UNCITED])
    client.chat.completions.create = client._create
    agent = make_agent(store, client, "v1", tmp_path)  # one call per question
    await asyncio.gather(agent.ask("First?", "c1"), agent.ask("Second?", "c1"))
    assert [m["role"] for m in client.calls[-1]] == ["system", "user", "assistant", "user"]


async def test_thinking_is_off_for_local_model(store, tmp_path):
    # gemma4:e2b with thinking on takes ~18 s per call; off, ~1 s with the same tool-call rate (spikes/NOTES.md).
    client = FakeClient([lambda _m: response(tool_calls=[tool_call("read_vibration", {"seconds": 3})]), answer_citing_last_reading()])
    await make_agent(store, client, "v2", tmp_path).ask("Is the fan on?", "c1")
    assert client.kwargs.get("reasoning_effort") == "none"


def test_token_estimate_counts_each_digit():
    from rattle.agent import estimate_tokens

    # Measured on gemma4:e2b: 13,944 chars of numbers were 13,957 prompt tokens.
    numbers = json.dumps([[i * 1.5, -0.25] for i in range(500)])
    assert estimate_tokens(numbers) >= 0.9 * len(numbers)
    assert estimate_tokens("The fan is running smoothly today") <= 15


async def test_prompt_over_context_fails_loudly(store, tmp_path, spans, monkeypatch):
    # Ollama silently truncates a prompt longer than its window; the model then answers
    # from almost nothing. Refuse instead, and mark the trace.
    from rattle.agent import ContextOverflow

    monkeypatch.setattr(config, "NUM_CTX", 4000)
    client = FakeClient([lambda _m: response(tool_calls=[tool_call("read_vibration", {"seconds": 5})]), UNCITED])
    agent = make_agent(store, client, "v1", tmp_path)
    with pytest.raises(ContextOverflow):
        await agent.ask("Is the fan on?", "c1")
    assert len(client.calls) == 1  # the raw samples never reached the model
    assert [m["role"] for m in agent._history["c1"]] == ["system"]  # the turn was rolled back
    run = [s for s in spans() if s["name"] == "invoke_agent rattle"][0]
    assert (run["status"], run["error.type"]) == ("error", "context_overflow")


def _answer(text):
    return lambda _m: response(content=json.dumps({"answer": text, "claims": []}))


async def test_v2_sends_the_model_back_to_measure_when_it_answers_without_a_reading(store, tmp_path, spans):
    # Treadmill run, tm-09 (trace 0976bc87): asked "Is it still running?", v2 called only
    # phone_status and answered "The phone is currently placed on the machine." It never measured.
    client = FakeClient([
        lambda _m: response(tool_calls=[tool_call("phone_status", {})]),
        _answer("The phone is currently placed on the machine."),
        lambda _m: response(tool_calls=[tool_call("read_vibration", {"seconds": 3}, "call_2")]),
        answer_citing_last_reading(),
    ])
    result = await make_agent(store, client, "v2", tmp_path).ask("Is it still running?", "c1")
    assert [v.reason for v in result.verdicts] == ["ok"]
    assert len(client.calls) == 4
    nudge = client.calls[2][-1]
    assert nudge["role"] == "user" and "read_vibration" in nudge["content"]
    agent_span = [s for s in spans() if s["name"] == "invoke_agent rattle"][0]
    assert agent_span["rattle.sent_back_to_measure"] is True


async def test_v2_sends_the_model_back_only_once(store, tmp_path):
    client = FakeClient([_answer("I cannot tell.")])
    result = await make_agent(store, client, "v2", tmp_path).ask("Is it running?", "c1")
    assert len(client.calls) == 2
    assert result.answer == "I cannot tell."


async def test_v2_does_not_send_back_after_a_reading(store, tmp_path):
    client = FakeClient([lambda _m: response(tool_calls=[tool_call("read_sound", {"seconds": 1})]), _answer("Quiet.")])
    await make_agent(store, client, "v2", tmp_path).ask("How loud is it?", "c1")
    assert len(client.calls) == 2


async def test_v1_is_never_sent_back(store, tmp_path):
    client = FakeClient([_answer("It's fine.")])
    await make_agent(store, client, "v1", tmp_path).ask("Is it running?", "c1")
    assert len(client.calls) == 1


def issues():
    sentry_sdk.flush()
    return [(e.get("message") or e.get("logentry", {}).get("message"), e["level"], e.get("fingerprint")) for e in Capture.events]


async def test_sending_back_to_measure_raises_a_sentry_issue(store, tmp_path, spans):
    client = FakeClient([_answer("I cannot tell."), lambda _m: response(tool_calls=[tool_call("read_vibration", {"seconds": 3})]), answer_citing_last_reading()])
    await make_agent(store, client, "v2", tmp_path).ask("Is it running?", "c1")
    assert ("Agent answered without measuring; sent back to measure", "warning", ["sent-back-to-measure"]) in issues()


async def test_each_removed_claim_raises_a_sentry_issue_grouped_by_reason(store, tmp_path, spans):
    await make_agent(store, FakeClient([UNCITED]), "v1", tmp_path).ask("Is the fan on?", "c1")
    assert ("Claim removed: no_evidence", "warning", ["claim-removed", "no_evidence"]) in issues()


async def test_a_clean_answer_raises_no_issue(store, tmp_path, spans):
    client = FakeClient([lambda _m: response(tool_calls=[tool_call("read_vibration", {"seconds": 3})]), answer_citing_last_reading()])
    await make_agent(store, client, "v2", tmp_path).ask("Is the fan on?", "c1")
    assert issues() == []
