"""Task 1 step 2: does gemma4:e2b make valid tool calls through Ollama's OpenAI API?

Run: uv run python spikes/gemma_tools.py [--model M] [--prompt bare|real] [--think on|off]
  bare: one dummy read_vibration tool with a required seconds argument (the plan's spike)
  real: rattle's SYSTEM_V2 prompt and all five tool schemas
Go if at least 8/10 valid tool calls and median latency under 20 s.
"""

import argparse
import json
import statistics
import time

from openai import OpenAI

from rattle.prompts import SYSTEM_V2
from rattle.tools import TOOL_SCHEMAS

BARE_SYSTEM = "You answer questions about a machine. Measure with the tool before answering."
REAL_TOOLS = {t["function"]["name"] for t in TOOL_SCHEMAS}
TOOL = {
    "type": "function",
    "function": {
        "name": "read_vibration",
        "description": "Measure the vibration of the machine the phone is resting on.",
        "parameters": {
            "type": "object",
            "properties": {"seconds": {"type": "integer", "description": "How long to measure, 1 to 10."}},
            "required": ["seconds"],
        },
    },
}
QUESTIONS = [
    "Is the washing machine still spinning?",
    "Is the fridge compressor running right now?",
    "Measure the vibration for 5 seconds.",
    "Is the fan on?",
    "Has the dryer stopped?",
    "What frequency is the machine vibrating at?",
    "Is the table shaking?",
    "Check whether the pump is running.",
    "Is anything vibrating under the phone?",
    "How strong is the vibration right now?",
]


def valid(call, names: set[str]) -> bool:
    if call.function.name not in names:
        return False
    try:
        args = json.loads(call.function.arguments or "{}")
        return isinstance(args, dict) and 1 <= float(args.get("seconds", 3)) <= 10
    except (ValueError, TypeError):
        return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemma4:e2b")
    ap.add_argument("--prompt", choices=["bare", "real"], default="bare")
    ap.add_argument("--think", choices=["on", "off"], default="on")
    a = ap.parse_args()
    system, tools, names = (BARE_SYSTEM, [TOOL], {"read_vibration"}) if a.prompt == "bare" else (SYSTEM_V2, TOOL_SCHEMAS, REAL_TOOLS)
    extra = {} if a.think == "on" else {"reasoning_effort": "none"}
    client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama", timeout=120)
    ok, latencies = 0, []
    for q in QUESTIONS:
        t0 = time.perf_counter()
        r = client.chat.completions.create(
            model=a.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": q}],
            tools=tools,
            **extra,
        )
        dt = time.perf_counter() - t0
        latencies.append(dt)
        calls = r.choices[0].message.tool_calls or []
        good = bool(calls) and all(valid(c, names) for c in calls)
        ok += good
        shown = [(c.function.name, c.function.arguments) for c in calls] or (r.choices[0].message.content or "")[:80]
        print(f"{dt:5.1f}s {'OK ' if good else 'BAD'} {q!r} -> {shown}")
    print(f"\n{a.model} prompt={a.prompt} think={a.think}: valid tool calls {ok}/10, median latency {statistics.median(latencies):.1f} s, "
          f"max {max(latencies):.1f} s (first call includes model load)")


if __name__ == "__main__":
    main()
