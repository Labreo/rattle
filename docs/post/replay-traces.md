# Replay traces behind the post (Dec 18, 2026)

Real agent, real Sentry traces, fed a generated 12 Hz test signal (`runs/synthetic-fan.jsonl`), not a real machine.
Model `rattle-gemma4-e2b` on Ollama, MacBook Air M3 8 GB. One conversation per mode, three questions each.

| Mode | Question | Prompt tokens | Latency | Claims | Trace |
|---|---|---|---|---|---|
| v1 | Is the fan running? | 6,327 | 65.0 s | 1, stale | c44c697b689d4ff28b91119bc9838f4e |
| v1 | How fast is it vibrating? | 16,178 | 85.8 s | 1, stale | 7680b73d0cf94b36a65061ef4d2a7d99 |
| v1 | Is it louder than before? | 23,061 | 13.4 s | 0, parse error, 1 tool error | 351753c3780e441f9f38282d3db313e4 |
| v2 | Is the fan running? | 2,412 | 31.6 s | 11.91 Hz stale (checker bug), −38.0 dBFS ok | 2af3092719b449238ff0703d73177500 |
| v2 | How fast is it vibrating? | 2,332 | 15.5 s | 11.91 Hz ok | ea8e5c85356e4c09a9b6c9ec304ded41 |
| v2 | Is it louder than before? | 2,755 | 11.9 s | 0, 1 tool error | 4a6f834dcfb7409abd85cb14c0a945c7 |

After the freshness fix (commit 6e94162), v2, "Is the fan running?", three fresh conversations:

| Latency | Claims | Trace |
|---|---|---|
| 22.9 s | vibration ok; "sound peaks at …" number_mismatch | 618d8dee409c4d7fa1225b9e0187e1d7 |
| 30.1 s | "peaks at 11.91 Hz and 13.158 Hz" number_mismatch (13.158 is the peak's strength); sound ok | a4b1208a3bb84ee9b84e0255a52973c2 |
| 19.9 s | 11.88 Hz ok; −38.0 dBFS ok | 548cd357a11f46b89048965f629ba4b0 |
