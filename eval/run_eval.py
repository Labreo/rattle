"""Run the locked question set against a running Rattle server.

Start the server first (live phone or --replay), then:
    uv run python -m eval.run_eval --mode v1 --out eval/results/v1-2026-12-24.jsonl
"""

import argparse
import hashlib
import json
import sys
import termios
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Callable

import yaml

FIELDS = ("id", "machine", "state", "setup", "question", "followup_of")
SETUPS = {"none", "move_phone_before", "machine_off"}
HERE = Path(__file__).resolve().parent


def load_questions(path: Path) -> list[dict]:
    data = yaml.safe_load(Path(path).read_text())
    if not isinstance(data, list):
        raise ValueError("questions file must be a list")
    seen: set[str] = set()
    for q in data:
        missing = [f for f in FIELDS if f not in q]
        if missing:
            raise ValueError(f"question {q.get('id')!r} is missing {missing}")
        for f in ("id", "machine", "state", "setup", "question"):
            if not isinstance(q[f], str):
                raise ValueError(f"question {q['id']!r}: {f} must be text; quote it (YAML reads on/off/yes/no as booleans)")
        if q["id"] in seen:
            raise ValueError(f"duplicate id {q['id']!r}")
        if q["setup"] not in SETUPS:
            raise ValueError(f"question {q['id']!r}: setup must be one of {sorted(SETUPS)}")
        if q["followup_of"] is not None and q["followup_of"] not in seen:
            raise ValueError(f"question {q['id']!r} follows {q['followup_of']!r}, which is not an earlier id")
        seen.add(q["id"])
    return data


def only_machine(questions: list[dict], machine: str | None) -> list[dict]:
    """The questions for one machine, for running machines on different days."""
    if machine is None:
        return questions
    keep = [q for q in questions if q["machine"] == machine]
    if not keep:
        raise ValueError(f"no questions for machine {machine!r}")
    ids = {q["id"] for q in keep}
    for q in keep:
        if q["followup_of"] is not None and q["followup_of"] not in ids:
            raise ValueError(f"question {q['id']!r} follows {q['followup_of']!r}, which is for another machine")
    return keep


def http_ask(base_url: str) -> Callable[[str, str, str], dict]:
    def ask(question: str, conversation_id: str, mode: str) -> dict:
        body = json.dumps({"question": question, "conversation_id": conversation_id, "mode": mode}).encode()
        req = urllib.request.Request(f"{base_url}/ask", data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"{e.code} {e.read().decode(errors='replace')}") from e

    return ask


def typed_answer(text: str) -> str:
    """input(), but keys pressed before the prompt appeared don't count as the answer."""
    if sys.stdin.isatty():
        termios.tcflush(sys.stdin, termios.TCIFLUSH)
    return input(text)


_SETUP_TEXT = {
    "none": "Leave the phone where it is.",
    "move_phone_before": "Lift the phone and put it down somewhere else on the machine.",
    "machine_off": "Switch the machine off.",
}


def run(
    questions: list[dict],
    ask: Callable[[str, str, str], dict],
    prompt: Callable[[str], str],
    out: Path,
    mode: str,
    questions_sha: str,
) -> None:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    conversations: dict[str, str] = {}
    for q in questions:
        conv = conversations[q["followup_of"]] if q["followup_of"] else f"eval-{mode}-{uuid.uuid4().hex[:8]}"
        conversations[q["id"]] = conv
        prompt(f"\n[{q['id']}] {q['machine']}: set state '{q['state']}'. {_SETUP_TEXT[q['setup']]} Press Enter when ready. ")
        row = {k: q[k] for k in ("id", "machine", "state", "setup", "question")}
        row.update(mode=mode, questions_sha=questions_sha, conversation_id=conv)
        try:
            result = ask(q["question"], conv, mode)
        except Exception as e:
            row.update(error=str(e), agrees_with_state=None)
            prompt(f"Request failed: {e}. Press Enter to continue. ")
        else:
            print(f"Q: {q['question']}\nA: {result.get('answer')}")
            for c in result.get("shown_claims", []):
                print(f"  - {c['text']}")
            answer = prompt(f"Does this agree with the real state '{q['state']}'? [y/n/blank=skip] ").strip().lower()
            row.update(result, agrees_with_state={"y": True, "n": False}.get(answer))
        with out.open("a") as f:
            f.write(json.dumps(row) + "\n")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["v1", "v2"], required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--questions", type=Path, default=HERE / "questions.yaml")
    p.add_argument("--server", default="http://localhost:8765")
    p.add_argument("--machine", help="run only this machine's questions (e.g. treadmill)")
    args = p.parse_args()
    sha = hashlib.sha256(args.questions.read_bytes()).hexdigest()[:12]
    questions = only_machine(load_questions(args.questions), args.machine)
    run(questions, http_ask(args.server), typed_answer, args.out, args.mode, sha)


if __name__ == "__main__":
    main()
