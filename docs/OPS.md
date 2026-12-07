# Operations

## Start

```bash
cp .env.example .env          # set MODEL_DIR / CKPT_DIR / PLE_DIR / CACHE_DIR
docker compose up -d
```

First start takes **6–8 minutes** (weights load ~350 s, expert repack, graph capture).
Readiness:

```bash
until curl -fsS http://127.0.0.1:8080/health; do sleep 10; done
curl -s http://127.0.0.1:8080/v1/models | jq '.data[].id'
# -> ["8080-Q3.8-Flash-N-vStra820RR"]
```

## The memory plan

`vstra_plan.py` runs before vLLM, probes the host, and writes
`/dev/shm/vstra_plan.json`. The overlay and `r8` read only that file. The plan
prints one `VSTRA PLAN` line and every consumer prints a `PLAN-READ` line with the
same digest — if two digests differ, stop and report it.

The planner refuses to start on:

- a GPU that is not an R9700;
- less than ~30.5 GiB free VRAM at start;
- an unsupported memory topology (it degrades, but logs `!!! VSTRA REFUSE`).

## Environment switches

| Variable | Default | Effect |
|---|---|---|
| `PAITON_FN_GUARD` | 1 | runtime guard; `0` = off (not recommended) |
| `PAITON_FN_MM_IDS` | 1 | image steps use `inputs_embeds`; `0` = text-only |
| `PAITON_FN_VIT_HOST` | 1 | vision tower on the host; `0` = resident (OOM risk) |
| `PAITON_FN_R8_MULTI` | on in C3 builds | multi-conversation parking |
| `PAITON_FN_R8_DISK_DIR` | unset | NVMe parking tier; unset = off |
| `FRESH_DEC_M` / `PAITON_FN_R4_CONT_DEC_M` | 640 | max rows routed through the decode path |
| `PAITON_FN_BUDGET_*` | from plan | do not hand-edit; the planner owns them |

Variants shipped in `env/`: `V-fd1` (FD + vision + C3 + mixcap + guard, the measured
configuration). The historical `X-fd1` (text-only) and `V-fd0` differ only in the
three variables above.

## Guard levels

Watch `docker logs | grep 'VSTRA GUARD'`:

- `G0` normal
- `G1` page cache dropped, C3 host writes frozen
- `G2` C3 slab shrunk, vision dropped
- `G3` new requests above 32K get 503, vision refused, running batch kept

All actions are reversible; `G0` unfreezes C3. If you see `G2`/`G3` without memory
pressure, the plan was wrong: check `VSTRA MEASURE` and the `F` line.

## Rollback

The container is stateless; the weights and the env are the state.

```bash
docker compose down
git checkout <previous-tag>   # or edit env back
docker compose up -d
```

Checkpoints of the machine this was measured on are not published; the compose +
env pair is the reproducible unit.

## Monitoring

- `/metrics` — vLLM's Prometheus endpoint: running/waiting, TTFT/ITL histograms, KV
  usage, request counts.
- `docker logs` lines worth alerting on:
  - `!!! VSTRA` (plan mismatch, allocator refusal, guard action)
  - `Traceback`, `EngineDead`, `OOM`
  - `R14SWAP` / `CSWAP` — container swap must stay 0
  - `GUARD level G2` or `G3`
- The 32K middleware returns 503 above 32K at G3; clients should retry.

## Known issues after the 2026-12-05 go-live

These defects were found by the stress window or by production, and fixed in this tree
(version 0.8.6); they are the kind of code that needs a soak before you trust it:

1. **Guard acting before the engine is ready.** Fixed: the guard only logs until the
   first schedule.
2. **C3 freeze never unfreezing.** Fixed: `G0` calls `c3_unfreeze`.
3. **Mixed-batch limiter reserving 4 rows instead of 64.** Fixed: the other requests
   are reserved `max(1 + spec, 64)` rows.
4. **Long prompt with images crashed the engine (fixed in 0.8.6, commit 0588081).**
   A ~24K-token request with three images split into a 16,384-token chunk and a
   7,907-token chunk. The second chunk exceeded 4,096 rows and went through the
   overlay's layer-split path, which is safe and does not enter the compiled
   artifact; but the `mm_ids` guard only recognised the compiled-bypass path and
   raised, so the engine exited. The guard now also accepts the layer-split path; a
   step that really put embeds into the compiled path still raises. Unit tests 5/5;
   online repro: 24,418 tokens + 3 images, second chunk 8,034 tokens, correct answer,
   no crash. The checkpoint `best_20261206` is the fixed build; the pre-fix copy is
   kept as `best_20261206.prefix-orig`.
5. **A compose rebuild can need a few restarts.** The first 3–4 new containers may
   exit with code 3 within a second because the old container's VRAM is not released
   yet and the planner's start-up probe fails; `restart: unless-stopped` eventually
   gets there (~15 s extra). Not fixed; do not panic when it happens.

If you run an older tree, avoid long-lived memory pressure: the parking layer can
stay frozen until restart.

## 0.8.6 in-place updates (2026-12-07)

The production build stayed at **0.8.6**; the following were applied in place on the
same checkpoint (`best_20261206`, with the previous content kept as
`best_20261206.pre-s7`, `.pre-nvme`, `.pre-fp`, `.pre-s80`):

- **Startup fingerprint cache (`vstra_fp.py`).** The first start after a code change
  misses and runs the full encoder profile and multimodal warmup; later starts hit
  and skip the encoder probe (~28 s) and the image warmup (~24 s). A hit start is
  expected around 300 s versus 384 s on a miss. The fingerprint is per checkpoint.
- **NVMe parking policy.** A conversation is written only after it has been called
  at least twice and then stays idle for `PAITON_FN_R8_DISK_SETTLE_S` (default 5 s).
  An evicted conversation without a disk copy is dropped instead of written
  synchronously (`PAITON_FN_R8_DISK_SYNC_W=0`). Measured write volume 12.35 GB versus
  15.8 GB before, and no synchronous writes on the hit path.
- **tvm_ffi cache.** `TVM_FFI_CACHE_DIR=/cache/tvm-ffi` keeps the JIT-compiled
  `libtorch_c_dlpack_addon_*` across restarts, saving ~26.5 s from the second start.
- **Single-request realign (`PAITON_FN_R8_REALIGN=1`).** A continuation whose context
  is not 4096-aligned and whose block exceeds 4096 rows is aligned first, avoiding
  the ~11k-row GDN allocation that OOM'd.

The version label and `.env` remain at 0.8.6; nothing in this round required a
compose or model change.

## 0.8.7 (2026-12-07)

- **Refusal-direction ablation is on by default.** Runtime only; weights unchanged.
  Strength and direction live in `abl/control.json` (mounted at `/abl/ctl`), re-read
  without a restart; `VSTRA_ABL=0` removes the feature. Details: [ABL.md](ABL.md).
- **Image conversations park.** The match key includes an image-content signature;
  `PAITON_FN_R8_MM_BYPASS=1` restores the 0.8.6 "no parking for images" behaviour.
- **Startup.** Fingerprint hits plus `TVM_FFI_CACHE_DIR` bring a warm start to about
  300 s (384 s on a miss).
- **Logs.** The production compose writes date-rotated files to `/logs` with a
  six-day retention; the repo's `compose.yaml` keeps plain stdout unless you add the
  `./logs:/logs` mount.

## Capacity

- 4 concurrent 32K conversations is the comfortable operating point.
- 8 streams work but leave the CUDA-graph path; aggregate is ~127 tok/s with AVX-512 kernels.
- A single 200K prompt costs ~55 s of prefill; do not mix it with interactive traffic
  unless you accept the stall.
