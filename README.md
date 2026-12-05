# vStra820RR

> **A single-R9700-specific LLM serving framework that brings Strata's philosophy into vLLM, using third-party high-performance kernels — production-ready, with more concurrency, and a KV cache heavily optimised for NVMe SSD.**

[中文](README.zh.md) | English

This is not a general-purpose inference framework. It is the record of one engineering
project: making **Qwen3.8-Flash-Next** (176B MoE, 3-bit W3A8, 204,800-token context) run
**well and continuously** on **one 32 GB AMD Radeon AI PRO R9700** (RDNA4, gfx1201), on top
of Paiton's vLLM plugin, with Strata's expert-tiering and conversation-parking ideas.

Everything here was measured on that one card. Every number has a window log and a raw
JSON behind it. The knobs that did **not** work are listed in
[docs/DEAD-ENDS.md](docs/DEAD-ENDS.md) so you do not have to burn a night on them.

## What it does

| | |
|---|---|
| Model | Qwen3.8-Flash-Next, 3-bit experts (W3A8), 48 layers, 512 experts top-10 |
| Card | 1 × AMD Radeon AI PRO R9700, 32 GB, ROCm 10 |
| Context | 204,800 tokens (`--max-model-len 204800`) |
| KV cache | 6.17 GB in VRAM, plus NVMe-backed conversation parking |
| Decode | ≈55–63 tok/s single stream (128-token request, TTFT included); ≈33.5 ms per 4-token MTP step |
| Concurrency | 4 streams ≈114 tok/s aggregate (up to ≈131 with the FD path), 8 streams ≈127 |
| Prefill | ≈3,810–3,850 tok/s at 16K; ≈2,450 at 8K |
| Long context | 200K prompt: TTFT ≈55–56 s, completed twice in a row |
| Vision | Images work: 12/12 on the smoke image set, vision tower on the host |
| Quality | GSM8K-300 295/300 (98.3%), PPL 9.2178 / 7.7545 / 1.6545 (zh/en/code) |

The single-stream number includes the first-token cost; the decode-only step rate is
higher. Both are reported because they answer different questions.

## How it is built

Three layers, each from a different project, joined at two seams:

1. **vLLM 0.29 is the shell.** Scheduling, continuous batching, KV blocks, the OpenAI API,
   CUDA-graph capture. We do not reimplement any of it.
2. **Paiton's kernels are the compute.** The plugin image
   (`ghcr.io/eliovp/paiton-vllm-plugin`, public) provides the fused MoE, GDN, QSA, PLE and
   MTP paths for this exact model on RDNA4.
3. **Strata's tiering is the memory strategy.** Experts are split hot/cold: a static hot
   set in VRAM, cold experts computed by the CPU and streamed, and the per-request hot set
   adapted after prefill. Conversation KV is parked in host pinned memory and spilled to
   NVMe, so a 32K conversation resumes in about a second instead of re-prefilling for 9–11 s.

The two seams are:

- `overlay/rel/vis_ov2b_fd/fnx_experts.py` — replaces the plugin's expert module; owns the
  hot/cold split, the CPU cold path, the prefill staging and the per-request residency.
- `overlay/rel/r8/` + `overlay/rel/vstra_*.py` — session parking (`r8_park.py`), the
  checkpoint policy, the memory-budget planner (`vstra_plan.py`), the runtime guard
  (`vstra_guard.py`) and the small middlewares (32K limit, vision guard).

## Reproduce it

Prerequisites:

- One R9700 (32 GB) with ROCm 10; /dev/kfd and /dev/dri.
- The base image (public, pinned by digest in `compose.yaml`): 39.5 GB.
- The weights (public, not included here): see [weights.md](weights.md).
  44 GiB of experts + a ~49 GiB PLE table; ~64 GB system RAM recommended.

Then:

```bash
git clone https://github.com/halonc/vStra820RR
cd vStra820RR
cp env/v-fd1.env.example env/v-fd1.env   # set MODEL_DIR / CKPT_DIR / PLE_DIR / CACHE_DIR
docker compose up
```

The compose file mounts the 4 MB overlay on top of the public image; no image build is
required. The entrypoint runs `vstra_plan.py`, which probes the host (NUMA nodes, free
memory, CPU set), writes one plan file, and only then starts vLLM. If the host does not
match the plan (wrong GPU, too little free VRAM, unsupported memory topology), the
container refuses to start instead of silently degrading.

Verify with:

```bash
python3 bench/bench_api.py --base http://127.0.0.1:8080 --n 128 --conc 1,4
```

Expected: `c1 ≈55–63`, `c4 ≈110–130` aggregate, and a "Paris" answer on the probe.

## What is in the repo

```
overlay/rel/      the 4 MB runtime delta (expert module, r8 parking, planner, guard, vision)
runtime/          Paiton launcher + our small libs (libgcpu, libr4, libtsmark, PLE gather)
config/           the exact docker command and compose config used for the numbers
env/              environment matrix (V-fd1 = FD + vision + C3 + mixcap + GUARD=1)
bench/            scripts and raw result files
docs/             architecture, methodology, results, dead ends, operations
weights.md        how to obtain the model and the 3-bit export
```

## Honest limits

- **One model, one card.** The kernels and overlays are specific to Qwen3.8-Flash-Next on
  R9700. A different model needs new kernel constants and a new expert geometry; a
  different GPU is not supported.
- **The GPU is the test rig too.** Every experiment needs a window that stops the
  service, so validation is slow and noisy; the numbers above are medians over multiple
  windows, not a single run.
- **Some paths are still fragile.** The guard, the parking freeze/unfreeze and the
  mixed-batch first-token path each had a defect found in production; fixes are in this
  tree, but they are the kind of code that needs a soak before you trust it.
- **Licensing is mixed.** Our code is MIT; the runtime depends on Apache-2.0 (Paiton,
  vLLM), BSD/MIT (PyTorch, Triton, ROCm) and the Qwen Community License for the weights.
  See [NOTICE.md](NOTICE.md).

## License

MIT for the original material in this repository — see [LICENSE](LICENSE) and
[NOTICE.md](NOTICE.md). Model weights are **not** included and remain under the
Qwen Community License 1.0.
