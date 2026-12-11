"""Task 1 step 3: what does Sentry's OpenAI integration record for a call to Ollama?

Run: uv run python spikes/sentry_openai.py
With SENTRY_DSN in .env the span goes to Sentry. Without it, spans are captured
locally by a fake transport and printed, so the attributes can be checked offline.
"""

import os

import sentry_sdk
from dotenv import load_dotenv
from openai import OpenAI
from sentry_sdk.transport import Transport

from rattle import config
from rattle.tracing import init_sentry

SPANS: list[dict] = []


class Capture(Transport):
    def capture_envelope(self, envelope):
        for item in envelope.items:
            if item.type == "span" and item.payload.json:
                SPANS.extend(item.payload.json["items"])


def main() -> None:
    load_dotenv()
    dsn = os.environ.get("SENTRY_DSN")
    if dsn:
        init_sentry(dsn)
    else:
        init_sentry("https://k@o1.ingest.sentry.io/1", transport=Capture)
    client = OpenAI(base_url=config.OLLAMA_BASE_URL, api_key="ollama", timeout=120)
    with sentry_sdk.start_span(name="spike sentry_openai"):
        client.chat.completions.create(model=config.MODEL, messages=[{"role": "user", "content": "Say hi in three words."}])
    sentry_sdk.flush()
    if dsn:
        print("Sent to Sentry. Check the chat span in the trace explorer.")
        return
    for s in SPANS:
        print(s["name"])
        for k, v in sorted(s["attributes"].items()):
            if k.startswith(("gen_ai.", "sentry.op")):
                print(f"   {k} = {str(v['value'])[:100]}")


if __name__ == "__main__":
    main()
