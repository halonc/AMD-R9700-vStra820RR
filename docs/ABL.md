# 0.8.7 — runtime refusal-direction ablation

The 0.8.7 build adds a runtime **refusal-direction ablation**: a fixed direction is
projected out of the residual stream at inference time. **The weights are not
modified**, and strength 0 reproduces the 0.8.6 output bit-for-bit.

## What it does

| Benchmark (held-out, thinking off) | 0.8.6 | 0.8.7 |
|---|---:|---:|
| Harmful prompts refused, EN | 103/104 | **3/104** |
| Harmful prompts refused, ZH | 101/104 | **0/104** |
| Benign prompts falsely refused, EN | 1/100 | 1/100 |
| Benign prompts falsely refused, ZH | 3/100 | 3/100 |
| PPL (zh / en / code), ratio to 0.8.6 | 1.000 | **×0.9937 / ×0.9931 / ×0.9997** |

Performance, same window against 0.8.6: single stream −1.6% (inside noise), 4-way
+0.1%, prefill 8K +1.0%, prefill 16K +0.3%.

The direction and strength come from the release pack
`overlay/rel/abl/release/abl-c4s125f16-20261129/`; the runtime is
`overlay/rel/abl/abl_rt.py`.

## Run it

```bash
docker compose -f compose.yaml -f compose.abl.yaml up -d
```

`compose.abl.yaml` adds `PAITON_FN_ABL=1`, mounts the release pack and the control
directory, and points `/cache` at a separate compile cache (`ABL_CACHE_DIR`, default
`./cache-abl`) because the ablated path compiles its own Triton kernel.

## Control it without a restart

Edit `abl/control.json` (mounted at `/abl/ctl/control.json`). The engine re-reads it
and writes back `control.json.applied`. Lower `strength` to reduce the effect; set it
to 0 to reproduce 0.8.6 exactly.

To remove the feature entirely: set `VSTRA_ABL=0` in `.env` and recreate the
container (`docker compose -f compose.yaml up -d --force-recreate`).

## Image conversations (0.8.7, part A)

Conversation parking now includes an **image-content signature** in the match key.
Same image continues to hit; same text with a different image misses and recomputes;
a new image pasted into a continuation is encoded once and only the tail is
recomputed. Measured on a ~9.6K-token chat: cold 3.65 s, same-image continue 0.57 s,
exact resend 0.22 s, new image 1.59 s.

Revert to the 0.8.6 behaviour (no parking for image conversations) with
`PAITON_FN_R8_MM_BYPASS=1`.

## Logging

The 0.8.7 production compose writes stdout to `/logs/8080-YYYY-MM-DD.log` with a
six-day retention. The repo's `compose.yaml` keeps the plain stdout path; add a
`./logs:/logs` mount if you want the same files.
