import json
import os
import pty
import subprocess
import sys
import time

import pytest

from eval.run_eval import load_questions, run

QUESTIONS = """
- {id: q1, machine: fan, state: on-low, setup: none, question: "Is the fan on?", followup_of: null}
- {id: q2, machine: fan, state: on-low, setup: move_phone_before, question: "Is it still on?", followup_of: q1}
- {id: q3, machine: fan, state: "off", setup: machine_off, question: "Is the fan on?", followup_of: null}
"""


def write(tmp_path, text=QUESTIONS):
    p = tmp_path / "questions.yaml"
    p.write_text(text)
    return p


def test_load_questions(tmp_path):
    qs = load_questions(write(tmp_path))
    assert [q["id"] for q in qs] == ["q1", "q2", "q3"]


@pytest.mark.parametrize(
    "bad",
    [
        "- {id: q1, machine: fan, state: on, setup: sideways, question: q, followup_of: null}",
        "- {id: q1, machine: fan, state: on, setup: none, question: q, followup_of: q9}",
        "- {id: q1, machine: fan, state: on, setup: none, question: q, followup_of: null}\n- {id: q1, machine: fan, state: on, setup: none, question: q, followup_of: null}",
        "- {id: q1, machine: fan, setup: none, question: q, followup_of: null}",
        "- {id: q1, machine: fan, state: off, setup: none, question: q, followup_of: null}",  # YAML reads off as False
    ],
)
def test_load_questions_rejects_bad_sets(tmp_path, bad):
    with pytest.raises(ValueError):
        load_questions(write(tmp_path, bad))


def test_run_writes_one_line_per_question(tmp_path):
    asked = []

    def ask(question, conversation_id, mode):
        asked.append((question, conversation_id, mode))
        return {"answer": "yes", "shown_claims": [], "verdicts": []}

    answers = iter(["", "y", "", "y", "", "n"])  # Enter to start, then agreement, per question
    out = tmp_path / "v2.jsonl"
    run(load_questions(write(tmp_path)), ask, lambda _p: next(answers), out, mode="v2", questions_sha="abc")
    lines = [json.loads(l) for l in out.read_text().splitlines()]
    assert [l["id"] for l in lines] == ["q1", "q2", "q3"]
    assert [l["agrees_with_state"] for l in lines] == [True, True, False]
    assert lines[0]["questions_sha"] == "abc" and lines[0]["mode"] == "v2"
    # the follow-up reuses its parent's conversation; a new question gets a new one
    assert asked[1][1] == asked[0][1] and asked[2][1] != asked[0][1]


def test_run_records_failed_request(tmp_path):
    def ask(*_):
        raise RuntimeError("502 model call failed")

    answers = iter(["", "", ""])
    out = tmp_path / "v2.jsonl"
    qs = load_questions(write(tmp_path))[:1]
    run(qs, ask, lambda _p: next(answers), out, mode="v2", questions_sha="abc")
    line = json.loads(out.read_text())
    assert "502" in line["error"] and line["agrees_with_state"] is None


def test_only_machine_keeps_one_machine_and_its_followups():
    # Machines are run on different days; the locked file stays whole so its hash is unchanged.
    from eval.run_eval import only_machine
    qs = [
        {"id": "mw-01", "machine": "microwave", "followup_of": None},
        {"id": "tm-01", "machine": "treadmill", "followup_of": None},
        {"id": "tm-02", "machine": "treadmill", "followup_of": "tm-01"},
    ]
    assert [q["id"] for q in only_machine(qs, "treadmill")] == ["tm-01", "tm-02"]
    assert only_machine(qs, None) == qs
    with pytest.raises(ValueError, match="no questions"):
        only_machine(qs, "fridge")


def test_only_machine_refuses_a_followup_of_another_machine():
    from eval.run_eval import only_machine
    qs = [{"id": "a", "machine": "x", "followup_of": None}, {"id": "b", "machine": "y", "followup_of": "a"}]
    with pytest.raises(ValueError, match="follows"):
        only_machine(qs, "y")


def test_typed_answer_ignores_keys_pressed_before_the_prompt():
    # On the real treadmill run, return pressed while the model was thinking was taken as a blank grade.
    code = (
        "import time\nfrom eval.run_eval import typed_answer\n"
        "print('thinking', flush=True)\ntime.sleep(0.6)\nprint('got=' + repr(typed_answer('grade? ')) + ';')\n"
    )
    master, slave = pty.openpty()
    child = subprocess.Popen([sys.executable, "-c", code], stdin=slave, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    os.close(slave)
    out = b""

    def read_until(text):
        nonlocal out
        while text not in out:
            chunk = os.read(child.stdout.fileno(), 1024)
            assert chunk, out.decode()
            out += chunk

    read_until(b"thinking")
    os.write(master, b"\n\n")
    time.sleep(1)
    os.write(master, b"y\n")
    read_until(b";")
    child.wait(timeout=5)
    os.close(master)
    assert b"got='y'" in out
