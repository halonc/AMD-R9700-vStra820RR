# Results

Every number below is a measurement from one R9700, on the exact configuration in
`config/` and `env/v-fd1.env`. They are medians over several windows, not a single
best run. The window logs and raw JSON stay on the build machine; the conditions are
stated so the numbers can be reproduced or challenged.

## Serving

| Metric | Value | Condition |
|---|---|---|
| Health after start | **381 s** (production go-live) / 477 s (B0 validation) | weights load + expert repack + graph capture |
| Single stream, 128-token request | **55–63 tok/s** | includes first-token cost; 8-topic median |
| Single stream, decode step | **33.5 ms per 4-token MTP step** | 32K context, 8 counted reps |
| 4 streams, aggregate | **114 tok/s** | 4 × 128-token requests |
| 4 streams with FD | **131 tok/s** | same, FD path on; TTFT 3.15 → 0.78 s |
| 8 streams, aggregate | **127 tok/s** | measured with AVX-512 kernels; above 4 streams the graph path is left, see DEAD-ENDS |
| Prefill 16K | **3,810–3,850 tok/s** | 16,394-token prompts, 4 pairs |
| Prefill 8K | **2,450 tok/s** | 8K chunks; the per-chunk cold pass dominates |
| 200K prompt | **55.5 / 55.8 s** TTFT, completed twice | parking on, one request |
| Container swap | **0 MB** at boot and during measurement | cgroup `memory.swap.peak` |
| Host swap | **0 MiB** during measurement | global `pswpio` |

## Parking and long context

| Metric | Value | Condition |
|---|---|---|
| 32K conversation, resume | **0.8–0.9 s** TTFT | parked checkpoint restored, ~7 tokens recomputed |
| Exact resend | **6/6 hits, 0.31–0.32 s** TTFT | 16K and 32K, 4 rounds |
| Three 32K sessions alternating | **0.79–0.9 s** median after the second round | C3 multi-session parking |
| 200K after parking | **55–56 s** | not a hit; the prompt is recomputed |

## Vision

| Metric | Value | Condition |
|---|---|---|
| Image questions | **12/12** | smoke set; up to 5 images per request are accepted |
| Vision tower placement | host, **1.84 GiB** | `VSTRA ITEM vision mode=主机塔` |
| Text path after vision enabled | PPL exact, 0 error lines | text-only requests unaffected |

## Quality

| Metric | Value |
|---|---|
| GSM8K-300, thinking off | **295/300 (98.3%)** |
| Baseline (same model, previous stack) | 294/300 |
| PPL zh / en / code | **9.2178 / 7.7545 / 1.6545** (exact vs the reference) |
| MMLU-Pro-700 | 85.86% (measured on the v2.1 stack; unchanged code path) |


## Comparisons and their sources

The two comparison stacks are cited from their own records, not re-run in the same
window, so treat the chart as indicative rather than a controlled A/B:

- **vLLM 0.29 baseline** — the previous T20 configuration of the same model on the
  same card: 27–29 tok/s single, 42–46 at 4-way, ~265 tok/s prefill.
- **Strata** — its own tuning record
  ([R9700-Strata-Qwen3.8-Flash-Next-Tuning](https://github.com/halonc/R9700-Strata-Qwen3.8-Flash-Next-Tuning)):
  95–99 tok/s single-stream steady (peak 108), 72.3 at 4-way with `--batch 4`,
  1,900–2,100 tok/s prefill at 16–64K. It also falls to ~57 tok/s at 230K and its
  single-stream number is acceptance-dependent (the record notes 30 tok/s at 60%
  MTP acceptance).

## How to read these numbers

- **Single stream is quoted two ways.** 55–63 tok/s is a 128-token request with the
  first token included; 33.5 ms/step is the decode loop alone. The gap is the
  first-token cost of a cold request (cold experts must be fetched/transcoded).
- **4 streams are aggregate.** Per-stream is 28–33 tok/s; the aggregate is what
  matters for a shared box.
- **Prefill is chunk-size sensitive.** 8K chunks pay one full cold pass each;
  16K amortises it. There is no configuration where 8K is faster.
- **The 200K number is a prefill time, not a decode rate.** Decode at 200K is
  bounded by the QSA sparse attention budget (2,048 tokens), not by the 200K KV
  (which is only 6.17 GB here).

## Reproduction checklist

1. `docker compose up`, wait for `health=200`.
2. `bench/bench_api.py --n 128 --conc 1,4` → c1 and c4 in the ranges above.
3. `bench/bench_pp.py --tokens 16000` → PP in the range above.
4. A 32K conversation twice: second TTFT should be ~1 s, not 9–11 s.
5. `curl /metrics` and `docker logs | grep 'VSTRA'`: one plan digest, `lock=H2`,
   0 `!!! VSTRA`, 0 `Traceback`.
