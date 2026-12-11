"""Summarise eval result files: python -m eval.summarize eval/results/v1-*.jsonl eval/results/v2-*.jsonl"""

import json
import sys
from pathlib import Path

import numpy as np


def _grounded(r: dict) -> bool:
    shown = {(c["text"], c["reading_id"]) for c in r["shown_claims"]}
    if not shown:
        return False
    kept = {(v["claim"]["text"], v["claim"]["reading_id"]) for v in r["verdicts"] if v["kept"]}
    return shown <= kept


def _model_grounded(r: dict) -> bool:
    """Every claim the model made survived the checker (v2 filtering can't inflate this)."""
    return bool(r["verdicts"]) and all(v["kept"] for v in r["verdicts"])


def summarize(rows: list[dict]) -> dict:
    ok = [r for r in rows if "error" not in r]
    n = len(ok)
    latencies = [r["latency_ms"] for r in ok]
    rated = [r["agrees_with_state"] for r in ok if r.get("agrees_with_state") is not None]
    mean = lambda xs: float(np.mean(xs)) if xs else 0.0
    return {
        "answers": n,
        "failed_requests": len(rows) - n,
        "fully_grounded": mean([_model_grounded(r) for r in ok]),
        "shown_grounded": mean([_grounded(r) for r in ok]),
        "no_claim_answers": sum(not r["shown_claims"] for r in ok),
        "removed_per_answer": mean([sum(not v["kept"] for v in r["verdicts"]) for r in ok]),
        "mean_tokens_in": mean([r["tokens_in"] for r in ok]),
        "mean_tokens_out": mean([r["tokens_out"] for r in ok]),
        "p50_latency_ms": float(np.percentile(latencies, 50)) if latencies else 0.0,
        "p95_latency_ms": float(np.percentile(latencies, 95)) if latencies else 0.0,
        "tool_errors": sum(r["tool_errors"] for r in ok),
        "parse_errors": sum(bool(r.get("parse_error")) for r in ok),
        "agreement": mean(rated),
    }


_ROWS = [
    ("Answers", "answers", "{:.0f}"),
    ("Failed requests", "failed_requests", "{:.0f}"),
    ("Fully grounded answers (every claim the model made)", "fully_grounded", "{:.0%}"),
    ("Answers whose shown claims are all grounded", "shown_grounded", "{:.0%}"),
    ("Answers with no claims", "no_claim_answers", "{:.0f}"),
    ("Claims removed per answer", "removed_per_answer", "{:.2f}"),
    ("Mean input tokens per answer", "mean_tokens_in", "{:,.0f}"),
    ("Mean output tokens per answer", "mean_tokens_out", "{:,.0f}"),
    ("p50 latency", "p50_latency_ms", "{:,.0f} ms"),
    ("p95 latency", "p95_latency_ms", "{:,.0f} ms"),
    ("Tool errors", "tool_errors", "{:.0f}"),
    ("Unparseable answers", "parse_errors", "{:.0f}"),
    ("Agrees with known state", "agreement", "{:.0%}"),
]


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def render(paths: list[Path]) -> str:
    stats = [summarize(load(p)) for p in paths]
    lines = ["| Metric | " + " | ".join(Path(p).name for p in paths) + " |", "|---" * (len(paths) + 1) + "|"]
    for label, key, fmt in _ROWS:
        lines.append(f"| {label} | " + " | ".join(fmt.format(s[key]) for s in stats) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python -m eval.summarize FILE [FILE ...]")
    print(render([Path(a) for a in sys.argv[1:]]))
