# AMD-R9700-vStra820RR

> **A single-R9700-specific LLM serving framework that brings Strata's philosophy into vLLM, using third-party high-performance kernels — production-ready, with more concurrency, and a KV cache heavily optimised for NVMe SSD.**

[中文](README.zh.md) | English

## Why this exists

Agent workloads are prefill-heavy. An agent re-sends its history on every turn, so
the same long prefix is processed again and again while the answer is short: prompt
tokens dominate output tokens, and prompts arrive far more often than generations.
The wait users feel is prefill, not decode.

But agents also run several sessions at once — a chat, a coding loop, a background
job — so the box has to keep some concurrency instead of collapsing to one stream.

That is the point of this project: **make prefill much faster without giving up
concurrency.** The results below say it worked: prefill 14× the vLLM 0.29 stack and
4-way aggregate ~2.8×, while single-stream decode is lower than Strata's — a trade
that matches the workload.

## The result

One picture, four stacks. **This is the core of the project.**

![Performance on one AMD R9700: 4-way aggregate decode and 16K prefill, vLLM 0.29 vs Radiance vs Strata vs vStra820RR](assets/performance.png)

| Metric | vStra820RR | Strata | Radiance | vLLM 0.29 |
|---|---:|---:|---:|---:|
| Single stream, 128-token request | 55–63 | 95–99 | 56–63 | 27–29 |
| 4-way aggregate | **114–131** | 72 | 50 | 44 |
| 8-way aggregate | **127** | — | — | — |
| Prefill, 16K | **3,810–3,850** | 1,900–2,100 | ~1,300 | 265 |
| Prefill, 8K | **2,450** | — | — | — |
| 200K prompt TTFT | **55–56 s** | 150 s (230K) | — | — |
| Vision | **12/12** | 3.8 s/image | — | — |
| Quality (GSM8K-300) | **295/300** | — | — | 294/300 |

tok/s unless stated. Radiance is the stack that ran on this card before Strata: its
4-way aggregate is 50 against 56–63 single, because every step pulls experts over the
Gen3 link. Strata gets 72 at 4-way but pays for `--batch` with a 30% single-stream
drop (its own record). vStra820RR is the only stack here whose 4-way aggregate is
more than double its single-stream number.

Sources and conditions: [docs/RESULTS.md](docs/RESULTS.md); Strata's own record:
[R9700-Strata-Qwen3.8-Flash-Next-Tuning](https://github.com/halonc/R9700-Strata-Qwen3.8-Flash-Next-Tuning).

## What it took

The plan looked like assembly: vLLM, Paiton's kernels and Strata's ideas were all
mature, so the work should have been wiring. It was not. The two seams are where
every assumption broke — a missing ctypes prototype, a page-cache storm after the
NUMA re-allocation, a parking layer that froze and never unfroze, a graph that looked
captured but silently took the slow path — each one costing days of GPU windows and a
full re-run of the judge suite. The real workload was several times the estimate; the
numbers above are what survived it.

## What it is

One engineering record: making **Qwen3.8-Flash-Next** (176B MoE, 3-bit W3A8,
204,800-token context) run **well and continuously** on **one 32 GB AMD Radeon AI
PRO R9700** (RDNA4, gfx1201). The shell is vLLM 0.29, the compute is Paiton's
plugin, and the memory strategy is Strata's: hot experts in VRAM, cold experts on
the CPU, per-request residency, conversation KV parked in host memory and spilled
to NVMe.

## 0.8.7 (2026-12-07)

- **Images use conversation parking now.** The parking key includes an image-content
  signature: the same image continues to hit; the same text with a different image
  misses and recomputes. Measured on a ~9.6K-token image chat: 0.57 s to continue,
  0.22 s for an exact resend (the previous build skipped parking for any image
  conversation). `PAITON_FN_R8_MM_BYPASS=1` restores the old behaviour.
- **Refusal-direction ablation is on by default.** Runtime only, weights untouched:
  harmful-prompt refusals 103/104 → 3/104 (EN) and 101/104 → 0/104 (ZH), benign
  false refusals unchanged (1/100, 3/100), PPL ×0.9937 / 0.9931 / 0.9997, and
  performance within 3% of 0.8.6. Controls and revert: [docs/ABL.md](docs/ABL.md).
- **Startup is cheaper.** A persistent fingerprint cache plus `TVM_FFI_CACHE_DIR`
  takes a hit start to ~300 s, versus 384 s on a miss.

## The ceiling is this box, not the code

Everything was measured on one machine with three limits. **If your machine is
better, expect faster numbers; the ones above are this box's honest band.**

- **PCIe 3.0 x16, 13.8 GB/s measured.** The cold-expert path is bandwidth-bound:
  every cold expert is 1.92 MB and every step that misses the hot set pays the
  link. A Gen4 board (~26 GB/s) or Gen5 (~52 GB/s) removes roughly half or three
  quarters of that cost; the tiering code asks the host how fast the link is and
  sizes the hot set accordingly.
- **64 GB DDR4, split 40 + 24 GiB across two NUMA nodes.** That is the floor: the
  PLE table alone is 49 GiB, so the page cache and the cold pool compete for the
  same RAM. 128 GB lets the whole table stay cached and makes the NVMe tier
  mostly idle.
- **32 GB VRAM.** About 10 GiB of hot experts live next to a 204.8K KV cache
  (6.17 GB). More VRAM means a larger hot set and fewer cold reads; the budget
  planner already scales the split with what it finds.

The measured link, the NUMA layout and the memory arithmetic are in
[docs/HARDWARE.md](docs/HARDWARE.md).

## How it is built

Three layers, two seams:

1. **vLLM 0.29 is the shell.** Scheduling, continuous batching, KV blocks, OpenAI
   API, CUDA graphs. Nothing is reimplemented.
2. **Paiton's kernels are the compute.** The public plugin image provides the fused
   MoE, GDN, QSA, PLE and MTP paths for this model on RDNA4.
3. **Strata's tiering is the memory strategy.** The expert module is replaced at
   the plugin seam (`fnx_experts.py`); session parking is a scheduler patch
   (`r8_park.py`); a planner (`vstra_plan.py`) computes one memory plan before vLLM
   starts and a guard (`vstra_guard.py`) watches it at runtime.

Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Reproduce it

### Minimum configuration

| Component | Minimum | Better |
|---|---|---|
| GPU | 1 × R9700, 32 GB (the planner refuses anything else) | — |
| CPU | 12 vCPU, x86-64-v3 (AVX2 + FMA); AVX-512 + VNNI picks the faster kernel | 16+ vCPU |
| RAM | **64 GB hard floor** | 128 GB |
| Disk | 120 GB free (108 GiB of weights + cache) | NVMe for PLE and parking |
| Link | PCIe 3.0 x16 (13.8 GB/s measured) | Gen4 / Gen5 |
| Runtime | Linux, Docker + compose v2, ROCm 10-capable host, `/dev/kfd` + `/dev/dri` | Ubuntu 24.04 |

The public base image and the public weights are separate downloads; see
[weights.md](weights.md).

```bash
git clone https://github.com/halonc/AMD-R9700-vStra820RR
cd AMD-R9700-vStra820RR
cp .env.example .env          # set MODEL_DIR / CKPT_DIR / PLE_DIR / CACHE_DIR
docker compose up
```

No image build: the compose mounts the 4 MB overlay on the public image, and the
entrypoint runs the planner before vLLM. The first start takes 6–8 minutes
(weights, expert repack, graph capture). Then:

```bash
python3 bench/bench_api.py --base http://127.0.0.1:8080 --n 128 --conc 1,4
```

Expected: `c1 ≈55–63`, `c4 ≈110–130` aggregate, "Paris" on the probe.

## Changelog

See [CHANGELOG.md](CHANGELOG.md). 0.8.7 (2026-12-08) added an AVX2 fallback kernel, a start-up self-test and budget calibration that actually takes effect; the version number did not change.

## Roadmap

- **More concurrent TG.** 4-way aggregate 114 → **150** (target), then 5–8 streams
  without leaving the captured graph. The levers are the mixed-batch FD path,
  per-request residency sized for the union of four requests, and a colder start
  for short requests. This is the next performance milestone, not a rewrite.
- **Qwen4-Flash.** Qwen3.8-Flash-Next is the open preview of the Qwen4
  architecture, so Qwen4-Flash is the same family (`qwen4_exp` / `qwen4_moe`).
  The port is re-parameterisation: re-quantise to 3-bit, rebuild the expert kernel
  with the new geometry (top-k / expert count / row blocks / K groups), rebuild the
  PLE/Engram layout, recalibrate the budget planner. If it stays a 125B/6B-class
  model, expect the same class of numbers (60–70 TG, 4–5K PP) with a mostly
  unchanged stack.
- **Operations.** Prometheus/Grafana from the existing `/metrics` and the `VSTRA`
  log lines, guard actions enabled beyond log mode, and a thin derived image for
  one-command deployment.

More detail: [docs/ROADMAP.md](docs/ROADMAP.md).

## Feedback

If you run it and something breaks or measures differently, please open an issue:
**https://github.com/halonc/AMD-R9700-vStra820RR/issues**

Include the GPU and ROCm version, the host RAM/NUMA layout, the compose tag, the
`VSTRA PLAN` line, `docker logs | grep VSTRA | tail -50`, and what you expected vs
what you measured. That is enough to tell a plan problem from a kernel problem.
This repository is an engineering record, not a supported product: issues are read,
but there is no SLA.

## Honest limits

- **One model, one card.** The kernels and overlays are specific to
  Qwen3.8-Flash-Next on R9700; a different model needs new kernel constants and a
  new expert geometry.
- **The GPU is the test rig too.** Every experiment stops the service; the numbers
  are medians over windows, not a single run.
- **Some paths are still fragile.** The guard, the parking freeze/unfreeze, the
  mixed-batch first-token path and the image-step guard each had a defect found in
  production; fixes are in this tree (0.8.6), but soak them before trusting them.
- **Dead ends are documented.** Read [docs/DEAD-ENDS.md](docs/DEAD-ENDS.md) before
  trying a flag: MTP k=4, bigger static tiers, 8K chunks and several others were
  measured and rejected.

## License

MIT for the original material — [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md).
Model weights are **not** included and remain under the Qwen Community License 1.0.
