# Changelog

## 0.8.7 — 2026-12-08, portability update (same version number)

Production stayed at **0.8.7**; this update was applied in place on the same
checkpoint, with the previous content kept as `best_20261206.pre-pt`.

### CPU portability

- **Two builds of the cold-expert kernel.** `hostlib/libgcpu.avx512.so` (as before)
  and a new `hostlib/libgcpu.avx2.so` built for `x86-64-v3`, in which the AVX-512
  path has an AVX2 fallback (`vpdpbusd` emulated with `maddubs` + `madd`,
  non-saturating integer accumulation). Chosen at start from CPUID.
- **Start-up self-test** (`vstra_preflight.py`): CPU ISA/VNNI, memory and NUMA, core
  count, GPU (R9700 32 GB only), driver, model files (SHA256), NVMe parking directory
  — one line each, reason and fix in Chinese and English; any failure is a clean
  `!!! VSTRA REFUSE` (exit 3) before any engine process starts. Every degradation logs
  `VSTRA DEGRADE`.
- **Cost of AVX2.** Cold kernel 1.5–1.7× slower in micro-benchmarks (decode T=4×10
  experts, 4 threads: 825 → 1297 µs); single-stream decode 63.3 → 56.0 tok/s
  (−11.5%). PPL is bit-identical between the two builds.
- Machines without AVX2 are refused at start with a bilingual reason: without vector
  VNNI the cold-expert path would drop to a few tokens per second, which is slower
  than the framework is useful.

### Reproducible host libraries

- `work/r15/hostlib/build_hostlibs.sh` rebuilds every host-side library in ~40 s with
  the pinned container image and host gcc-12. `libr4.so` and `libple_gather_mt2.so`
  come out bit-identical; `libgcpu.avx512.so` differs only in internal
  `__hip_cuid_*` names (disassembly identical, PPL unchanged when deployed).

### Budget calibration

- The planner waits for `MemAvailable` to settle (`VSTRA SETTLE`) before planning.
- The engine measures its steady-state memory after 60 s idle and writes a
  calibration file keyed by a fingerprint of code + env + hardware; later starts read
  it (`VSTRA CALIB use=1`). Values outside 2–16 GiB or more than ±40% from the default
  are ignored.
- The calibration factor defaults to **1.0** (was 1.05). Setting
  `PAITON_FN_BUDGET_CALIB_FACTOR=1.05` is more conservative at the cost of ~0.5 GiB /
  one 32K segment of the parking slab.
- On the reference machine the parking slab went from 2.50 GiB / 1 segment to
  **5.50 GiB / 3 segments**.

### Deployment

- `PAITON_FN_HOSTLIB_DIR` selects the host library; the compose mounts
  `overlay/rel/hostlib/`.
- `docs/DEPLOY-OTHER-HOST.md` describes a clean deployment; the bundle produced in a
  clean clone matched the live tree file by file (104 release files + 8 runtime
  files), and the machine-specific values in `compose.yaml` expand to the production
  configuration.
- A 54-cell matrix test covers no-AVX-512 / single- and dual-socket / 64, 128 and
  256 GB / 8, 16 and 32 cores: cells without AVX2 are refused, every other cell gets a
  plan.

### Verified on the reference machine

Self-test 9/9, `VSTRA ITEM cpu isa=avx512`, `VSTRA CALIB use=1`, parking slab
5.50 GiB / 3 segments, vision 12/12, session smoke 16/16, PPL bit-identical to the
previous 0.8.7, 0 error lines. Forced-AVX2 run: PPL bit-identical, 16/18 on the
real-use set.

### Limits

- The GPU path was only run on one machine. Other CPU/memory/core combinations are
  simulated; the AVX2 build was tested under qemu (Haswell) and forced on the
  reference machine, not on a native AVX2-only CPU.
- Building `libgcpu`'s transcode part and the PLE library needs host gcc-12; the
  script stops when the version does not match.

## 0.8.7 — 2026-12-08 (first part, 2026-12-07)

- Image conversations use conversation parking: the match key includes an image
  content signature. Same image continues to hit; the same text with a different image
  misses and recomputes. Same-image continue 0.57 s, exact resend 0.22 s on a
  ~9.6K-token chat. `PAITON_FN_R8_MM_BYPASS=1` restores the old behaviour.
- Refusal-direction ablation on by default, runtime only: harmful refusals
  103/104 → 3/104 (EN), 101/104 → 0/104 (ZH); PPL ×0.9937 / ×0.9931 / ×0.9997;
  performance within 3% of 0.8.6.
- Start-up fingerprint cache and `TVM_FFI_CACHE_DIR`: warm start ~300 s versus 384 s.
- Date-rotated log files with six-day retention.

## 0.8.6 — 2026-12-05 / 06

- Go-live of the budgeted, guarded build: one plan (`vstra_plan`) for VRAM and host
  memory, a pinned parking slab, guard levels G0–G3.
- Single-request realign for unaligned continuations; NVMe parking with settle
  prewrite and no synchronous write on eviction; image-step guard accepts the
  layer-split path; VIS_DIAG.
- 5 images per request; `--language-model-only` removed.
