import json

import pytest

from eval.summarize import render, summarize


def row(shown, verdicts, latency, tokens_in, tool_errors=0, agrees=True, parse_error=None):
    return {
        "shown_claims": [{"text": t, "reading_id": "r"} for t in shown],
        "verdicts": [{"claim": {"text": t, "reading_id": "r"}, "kept": k, "reason": "ok" if k else "no_evidence"} for t, k in verdicts],
        "latency_ms": latency,
        "tokens_in": tokens_in,
        "tokens_out": 10,
        "tool_errors": tool_errors,
        "agrees_with_state": agrees,
        "parse_error": parse_error,
    }


ROWS = [
    row(["a"], [("a", True)], 1000, 300),
    row(["b", "c"], [("b", True), ("c", True), ("d", False)], 2000, 600, tool_errors=1),
    row(["e"], [("e", False)], 3000, 900, agrees=False, parse_error=None),  # v1-style: shown but not kept
]


def test_summarize_metrics():
    s = summarize(ROWS)
    assert s["answers"] == 3
    assert s["fully_grounded"] == pytest.approx(1 / 3)
    assert s["shown_grounded"] == pytest.approx(2 / 3)
    assert s["removed_per_answer"] == pytest.approx(2 / 3)
    assert s["mean_tokens_in"] == pytest.approx(600)
    assert s["p50_latency_ms"] == pytest.approx(2000)
    assert s["p95_latency_ms"] == pytest.approx(2900)
    assert s["tool_errors"] == 1
    assert s["agreement"] == pytest.approx(2 / 3)


def test_no_claim_answers_not_counted_as_grounded():
    s = summarize([row([], [], 1000, 100)])
    assert s["fully_grounded"] == 0
    assert s["no_claim_answers"] == 1


def test_agreement_ignores_unrated():
    s = summarize([row(["a"], [("a", True)], 1, 1, agrees=None), row(["a"], [("a", True)], 1, 1, agrees=True)])
    assert s["agreement"] == 1.0


def test_render_has_one_column_per_file(tmp_path):
    v1, v2 = tmp_path / "v1.jsonl", tmp_path / "v2.jsonl"
    for p in (v1, v2):
        p.write_text("\n".join(json.dumps(r) for r in ROWS) + "\n")
    table = render([v1, v2])
    header = table.splitlines()[0]
    assert "v1.jsonl" in header and "v2.jsonl" in header
    assert "Fully grounded answers" in table and "67%" in table


def test_model_grounded_uses_all_claims_not_shown():
    # v2 shows only kept claims; the model still made an uncited one
    r = row(["a"], [("a", True), ("b", False)], 1, 1)
    s = summarize([r])
    assert s["fully_grounded"] == 0
    assert s["shown_grounded"] == 1
