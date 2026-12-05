# Bench

`bench_api.py` — dependency-free OpenAI client: aggregate tok/s, TTFT p50, failure count.

```bash
python3 bench/bench_api.py --base http://127.0.0.1:8080 --n 128 --conc 1,4
# {"conc": 1, "ok": 128, "tokens": 16384, "wall_s": 260.1, "agg_tok_s": 63.0, "ttft_p50_ms": ...}
# {"conc": 4, "ok": 128, "tokens": 16384, "wall_s": 143.7, "agg_tok_s": 114.0, "ttft_p50_ms": ...}
```

Expected on one R9700: `agg_tok_s` 55–63 at conc 1, 110–130 at conc 4.

## Raw files

- `r15e1-win.out` — the final validation window (prefill, step bench, C3, vision smoke).
- `r15f1-win.out` — the stress window (mixed-batch limiter, 32K + streaming).
- `smoke.out` — the production go-live smoke (T1–T5).

These are the judge inputs, copied from the build machine with host paths and
addresses scrubbed. They are not a stable format; treat them as evidence, not API.
