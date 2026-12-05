# AMD-R9700-vStra820RR

> **A single-R9700-specific LLM serving framework that brings Strata's philosophy into vLLM, using third-party high-performance kernels — production-ready, with more concurrency, and a KV cache heavily optimised for NVMe SSD.**

[中文](README.zh.md) | English

## The result

The work on this card, reduced to two pictures. **This is the core of the project.**

![4-way decode throughput: vLLM 0.29 vs Strata vs vStra820RR](assets/perf-decode.png)

![Prefill 16K: vLLM 0.29 vs Strata vs vStra820RR](assets/perf-prefill.png)

| Metric | vStra820RR | vLLM 0.29 | Why it moved |
|---|---:|---:|---|
| Single stream, 128-token request | **55–63 tok/s** | 27–29 | the cold-expert path moved from PCIe to the CPU |
| 4-way aggregate | **114–131 tok/s** | 42–46 | 4-way union of hot experts now fits; FD cuts the first token |
| 8-way aggregate | **127 tok/s** | — | batch grows, graph path ends at 4 |
| Prefill, 16K | **3,810–3,850 tok/s** | 265 | the per-chunk cold-expert PCIe pass is gone |
| Prefill, 8K | **2,450 tok/s** | — | still pays one cold pass per chunk |
| 200K prompt | **55–56 s** TTFT | — | parking keeps the KV, not the prefill |
| Vision | **12/12** | — | tower on the host, image steps on `inputs_embeds` |
| Quality | **GSM8K 295/300** | 294/300 | PPL exact, no regression |

Strata's own tuning record reports **95–99 tok/s single-stream steady (peak 108),
72.3 at 4-way, and 1,900–2,100 prefill** at 16–64K
([record](https://github.com/halonc/R9700-Strata-Qwen3.8-Flash-Next-Tuning)). This
project trades single-stream speed for 4-way aggregate and prefill. Full conditions
and raw evidence: [docs/RESULTS.md](docs/RESULTS.md).

## What it is

One engineering record: making **Qwen3.8-Flash-Next** (176B MoE, 3-bit W3A8,
204,800-token context) run **well and continuously** on **one 32 GB AMD Radeon AI
PRO R9700** (RDNA4, gfx1201). The shell is vLLM 0.29, the compute is Paiton's
plugin, and the memory strategy is Strata's: hot experts in VRAM, cold experts on
the CPU, per-request residency, conversation KV parked in host memory and spilled
to NVMe.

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
| CPU | 12 vCPU with AVX-512 VNNI (the cold path uses VNNI intrinsics) | 16+ vCPU |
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
- **Some paths are still fragile.** The guard, the parking freeze/unfreeze and the
  mixed-batch first-token path each had a defect found in production; fixes are in
  this tree, but soak them before trusting them.
- **Dead ends are documented.** Read [docs/DEAD-ENDS.md](docs/DEAD-ENDS.md) before
  trying a flag: MTP k=4, bigger static tiers, 8K chunks and several others were
  measured and rejected.

## License

MIT for the original material — [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md).
Model weights are **not** included and remain under the Qwen Community License 1.0.
