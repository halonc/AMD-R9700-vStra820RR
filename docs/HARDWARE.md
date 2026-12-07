# Hardware and the ceiling

Every number in this repository was measured on one machine. This page records what
that machine is, what it costs, and why a better host should be faster.

## Minimum configuration

| Component | Minimum | Better |
|---|---|---|
| GPU | 1 × R9700, 32 GB (the planner refuses anything else) | — |
| CPU | 12 vCPU, x86-64-v3 (AVX2 + FMA). AVX-512 + VNNI is not required: the start-up
self-test picks `libgcpu.avx512` or `libgcpu.avx2` from CPUID. AVX2 costs about 11.5%
of single-stream decode (63.3 → 56.0 tok/s) with bit-identical PPL | 16+ vCPU, AVX-512 + VNNI |
| RAM | **64 GB hard floor** | 128 GB |
| Disk | 120 GB free (108 GiB of weights + cache) | NVMe for PLE and parking |
| Link | PCIe 3.0 x16 (13.8 GB/s measured) | Gen4 / Gen5 |
| Runtime | Linux, Docker + compose v2, ROCm 10-capable host, `/dev/kfd` + `/dev/dri` | Ubuntu 24.04 |

The floor is enforced, not advisory: `vstra_plan.py` refuses to start when the GPU
is not an R9700 or free VRAM is below ~30.5 GiB, and the RAM floor is what makes
the cold pool + parking slab + PLE page cache close. Below 64 GB the box will swap,
and a swapping box is slower than a smaller model.

## The machine

| | |
|---|---|
| GPU | 1 × AMD Radeon AI PRO R9700, 32 GB, RDNA4 / gfx1201, 300 W cap |
| Runtime | ROCm 10.1 container, vLLM 0.29, Paiton plugin |
| CPU | Xeon Gold 6252, 16 vCPU visible (24 after the 2026-12 re-allocation) |
| RAM | 64 GiB, split 40 GiB (node0) + 24 GiB (node1) |
| Link | **PCIe 3.0 x16, 13.8 GB/s measured one-way** |
| Storage | local NVMe for the PLE table and the parking tier |

## The link is the first limit

Pinned-memory copies, 1 GiB, median of five, same image as production:

| Direction | GB/s |
|---|---:|
| H2D, pinned | 13.74–13.79 |
| D2H, pinned, GPU idle | 12.7–13.3 |
| D2H while another stream does H2D | **0.77** |
| D2H split into 113 × 9 MiB chunks | 13.1 |

The last two rows are why the design does not try to be clever with copying: when
prefill and write-back share the SDMA engines, D2H collapses. The parking layer
therefore avoids overlapping a write-back with the next prefill, and the cold path
computes on the CPU instead of trusting the link.

**A Gen4 board (~26 GB/s) or Gen5 (~52 GB/s) changes the arithmetic.** The tiering
code is bandwidth-aware: it probes the host and sizes the hot set from the plan, so
more link bandwidth becomes a larger hot set and fewer cold reads, not just a
faster copy.

## The RAM is the second limit

The floor is 64 GiB, and it is tight:

| Item | GiB |
|---|---:|
| PLE n-gram table (page cache / NVMe) | 48.9 |
| Cold expert pool (host, pinned) | ~34 |
| C3 parking slab (pinned) | 7.0 |
| Vision tower (host) | 1.84 |
| Engine workspace, page cache, OS | remainder |

The PLE table alone is 49 GiB, so on 64 GiB the page cache and the cold pool
compete. The planner's job is to make that competition explicit: it probes free
memory per NUMA node, subtracts a reserve, allocates the cold pool first, then the
parking slab, then the vision tower, and refuses to start if the numbers do not
close.

**128 GiB** would let the whole PLE table stay cached while the cold pool lives in
the other node; the NVMe tier would then be mostly idle. **More VRAM** (a second
card is not supported) would allow a larger hot set; on this card the hot set is
about 10 GiB next to a 204.8K KV cache of 6.17 GB.

## The 32 GB VRAM budget

| Item | GiB |
|---|---:|
| Hot experts (tier 19) | ~10 |
| KV cache, 204,800 tokens, MTP | 6.17 |
| Trunk (bf16), lm_head, buffers | ~2 |
| Graph pool, workspace, vision staging | ~3 |
| Margin | remainder |

The tier is not a free choice: it is the largest hot set that survives a 16K
prefill chunk and a 200K KV cache at the same time. Tier 25 OOMs; tier 19 is the
configuration all numbers in `docs/RESULTS.md` use.

## What the planner does with a different host

- Probes: GPU node (or unknown), NUMA nodes, free memory per node, CPU set,
  cgroup limit, total memory.
- Computes one plan: hot experts (VRAM), cold pool (host), C3 slab, vision tower,
  workspace, reserve.
- Places with `MPOL_PREFERRED` on the compute node, verifies with `numa_maps`,
  and prints a `VSTRA PLACE` line with the deviation.
- Refuses to start when the GPU is not an R9700, free VRAM is below ~30.5 GiB, the
  CPU is not x86-64-v3 (no AVX2), or the memory topology is unsupported. Every other
  degradation is logged as `VSTRA DEGRADE`. It does not silently degrade.

So the honest statement is: **these numbers are the floor for this box, not a
ceiling for the code.** Better PCIe, more RAM or more VRAM should all move them up,
and the plan lines will show where the headroom went.
