# Changelog / 变更记录

English first, Chinese after each section. 每节先英文，后中文。

---

## 0.8.7 — 2026-12-07 / 08

The version number did not change across this cycle: the first release (2026-12-07)
was then updated in place (2026-12-08, portability). Both are recorded here as one
version.

本版本周期内版本号没变：先于 2026-12-07 发布，2026-12-08 又原地更新了通用化，两部分合记在
一个版本下。

### Image conversations use parking / 带图对话也能停车

- The parking match key includes an image content signature. Same image continues to
  hit; the same text with a different image misses and recomputes. Same-image continue
  0.57 s, exact resend 0.22 s on a ~9.6K-token chat. `PAITON_FN_R8_MM_BYPASS=1` restores
  the old behaviour.
- 会话停车的匹配键里加入图片内容签名。同一张图接着聊照常命中；同一段文字换一张图就不命中、
  按新图重算。约 9.6K token 的带图对话：同图续聊 0.57 s、原样重发 0.22 s。
  `PAITON_FN_R8_MM_BYPASS=1` 退回旧行为。

### Refusal-direction ablation on by default / 去审查默认打开

- Runtime only, weights unchanged: harmful refusals 103/104 → 3/104 (EN),
  101/104 → 0/104 (ZH); benign false refusals unchanged (1/100, 3/100); PPL
  ×0.9937 / ×0.9931 / ×0.9997; performance within 3% of 0.8.6. Control at runtime via
  `abl/control.json`; remove with `VSTRA_ABL=0`. Details: [docs/ABL.md](docs/ABL.md).
- 只改运行期，权重不动：有害提示词拒答 103/104 → 3/104（英）、101/104 → 0/104（中）；
  无害误拒不变（1/100、3/100）；PPL ×0.9937 / ×0.9931 / ×0.9997；性能与 0.8.6 相差 3%
  以内。运行中改 `abl/control.json` 即可调强度或临时关；`VSTRA_ABL=0` 彻底移除。说明见
  [docs/ABL.md](docs/ABL.md)。

### Cheaper start-up / 启动更省时

- Fingerprint cache plus `TVM_FFI_CACHE_DIR`: warm start ~300 s versus 384 s on a miss.
  Logs are date-rotated with six-day retention.
- 指纹缓存 + `TVM_FFI_CACHE_DIR`：命中时约 300 s，未命中 384 s。日志按日期分文件，
  保留六天。

### CPU portability / CPU 泛化

- **Two builds of the cold-expert kernel.** `hostlib/libgcpu.avx512.so` (as before) and
  `hostlib/libgcpu.avx2.so` built for `x86-64-v3`, in which the AVX-512 path has an
  AVX2 fallback (`vpdpbusd` emulated with `maddubs` + `madd`, non-saturating integer
  accumulation). Chosen at start from CPUID via `PAITON_FN_HOSTLIB_DIR`
  (`PAITON_FN_HOSTLIB_ISA=auto|avx512|avx2` overrides).
- **冷专家内核有两版**：`hostlib/libgcpu.avx512.so`（同以前）与
  `hostlib/libgcpu.avx2.so`（`x86-64-v3` 编译，AVX-512 段用 `maddubs` + `madd` 模拟
  `vpdpbusd`，整数累加不饱和）。启动时按 CPUID 从 `PAITON_FN_HOSTLIB_DIR` 自动选，
  `PAITON_FN_HOSTLIB_ISA=auto|avx512|avx2` 可强制。
- **Cost of AVX2.** Cold kernel 1.5–1.7× slower in micro-benchmarks (decode T=4×10
  experts, 4 threads: 825 → 1297 µs); single-stream decode 63.3 → 56.0 tok/s (−11.5%).
  PPL is bit-identical between the two builds.
- **AVX2 的代价**：冷内核微基准慢 1.5–1.7 倍（解码 T=4×10 专家、4 线程：825 → 1297 µs）；
  单流解码 63.3 → 56.0 tok/s（−11.5%）。两版 PPL 逐位相同。
- Machines without AVX2 are refused at start with a bilingual reason: without vector
  VNNI the cold-expert path would drop to a few tokens per second.
- 没有 AVX2 的机器启动前用中英双语说明并拒绝：没有向量 VNNI，冷专家路径会掉到每秒几个
  token。
- **Start-up self-test** (`vstra_preflight.py`): CPU ISA/VNNI, memory and NUMA, core
  count, GPU (R9700 32 GB only), driver, model files (SHA256), NVMe parking directory —
  one line each, reason and fix in Chinese and English; any failure is a clean
  `!!! VSTRA REFUSE` (exit 3) before any engine process starts. Every degradation logs
  `VSTRA DEGRADE`.
- **启动前自检**（`vstra_preflight.py`）：CPU 指令集/VNNI、内存与 NUMA、核数、显卡（只认
  R9700 32 GB）、驱动、模型文件（SHA256）、NVMe 停车目录——每项一行，原因和修法中英双语；
  任何失败都在引擎进程启动之前干净地 `!!! VSTRA REFUSE`（退出码 3）。所有降级打一行
  `VSTRA DEGRADE`。

### Reproducible host libraries / 主机库可复现构建

- `work/r15/hostlib/build_hostlibs.sh` rebuilds every host-side library in ~40 s with
  the pinned container image and host gcc-12. `libr4.so` and `libple_gather_mt2.so`
  come out bit-identical; `libgcpu.avx512.so` differs only in internal `__hip_cuid_*`
  names (disassembly identical, PPL unchanged when deployed).
- `work/r15/hostlib/build_hostlibs.sh` 用钉死的镜像和宿主 gcc-12，约 40 秒重建全部主机侧
  库。`libr4.so`、`libple_gather_mt2.so` 与线上逐位相同；`libgcpu.avx512.so` 只差内部
  `__hip_cuid_*` 名字（反汇编相同，上线后 PPL 不变）。

### Budget calibration / 预算校准

- The planner waits for `MemAvailable` to settle (`VSTRA SETTLE`) before planning.
- 规划器在出计划前先等可用内存稳定（`VSTRA SETTLE`）。
- The engine measures its steady-state memory after 60 s idle and writes a calibration
  file keyed by a fingerprint of code + env + hardware; later starts read it
  (`VSTRA CALIB use=1`). Values outside 2–16 GiB or more than ±40% from the default are
  ignored.
- 引擎在空闲 60 s 后测稳态内存，写按“代码 + 环境变量 + 硬件”指纹命名的校准文件；之后
  启动读取（`VSTRA CALIB use=1`）。值不在 2–16 GiB 或与默认相差超过 ±40% 一律不用。
- The calibration factor defaults to **1.0** (was 1.05); `PAITON_FN_BUDGET_CALIB_FACTOR=1.05`
  is more conservative at the cost of ~0.5 GiB / one 32K segment of the parking slab.
- 校准系数默认 **1.0**（原 1.05）；`PAITON_FN_BUDGET_CALIB_FACTOR=1.05` 更保守，代价是
  停车层少约 0.5 GiB / 1 段。
- On the reference machine the parking slab went from 2.50 GiB / 1 segment to
  **5.50 GiB / 3 segments**.
- 参考机器上停车层从 2.50 GiB / 1 段变为 **5.50 GiB / 3 段**。

### Deployment / 部署

- The compose mounts `overlay/rel/hostlib/` and selects the library with
  `PAITON_FN_HOSTLIB_DIR`.
- compose 挂载 `overlay/rel/hostlib/`，用 `PAITON_FN_HOSTLIB_DIR` 选库。
- `docs/DEPLOY-OTHER-HOST.md` describes a clean deployment; the bundle produced in a
  clean clone matched the live tree file by file (104 release files + 8 runtime
  files), and the machine-specific values in `compose.yaml` expand to the production
  configuration.
- `docs/DEPLOY-OTHER-HOST.md` 是在另一台机器上部署的完整说明；在干净克隆里产出的发布包与
  线上逐文件相同（104 个发布文件 + 8 个运行依赖），`compose.yaml` 里的机器专有值用本机取值
  展开后与生产配置完全相同。
- A 54-cell matrix test covers no-AVX-512 / single- and dual-socket / 64, 128 and
  256 GB / 8, 16 and 32 cores: cells without AVX2 are refused, every other cell gets a
  plan.
- 54 格仿真矩阵单测：无 AVX-512 / 单路双路 / 64、128、256 GB / 8、16、32 核——没有 AVX2
  的格子全部干净拒绝，其余全部能出计划。

### Verified on the reference machine / 参考机器验收

Self-test 9/9, `VSTRA ITEM cpu isa=avx512`, `VSTRA CALIB use=1`, parking slab
5.50 GiB / 3 segments, vision 12/12, session smoke 16/16, PPL bit-identical to the
first 0.8.7, 0 error lines. Forced-AVX2 run: PPL bit-identical, 16/18 on the real-use
set.

自检 9/9、`VSTRA ITEM cpu isa=avx512`、`VSTRA CALIB use=1`、停车层 5.50 GiB / 3 段、看图
12/12、冒烟 16/16、PPL 与第一部分逐位相同、日志 0 报错。强制 AVX2 运行：PPL 逐位相同，
真实用法 16/18。

### Limits / 限制

- The GPU path was only run on one machine. Other CPU/memory/core combinations are
  simulated; the AVX2 build was tested under qemu (Haswell) and forced on the reference
  machine, not on a native AVX2-only CPU.
- 真显卡只在一台机器上跑过。其它 CPU/内存/核数组合是仿真；AVX2 版只在 qemu（Haswell）
  和本机强制条件下验证过，没在真正只有 AVX2 的 CPU 上跑过。
- Building `libgcpu`'s transcode part and the PLE library needs host gcc-12; the script
  stops when the version does not match.
- 编 `libgcpu` 的转码部分和 PLE 库需要宿主 gcc-12，版本不符脚本会停下。

---

## 0.8.6 — 2026-12-05 / 06

- Go-live of the budgeted, guarded build: one plan (`vstra_plan`) for VRAM and host
  memory, a pinned parking slab, guard levels G0–G3.
- 预算化、带守护的版本上线：显存与主机内存只由 `vstra_plan` 出一份计划，停车层锁页，
  守护分 G0–G3 四级。
- Single-request realign for unaligned continuations; NVMe parking with settle prewrite
  and no synchronous write on eviction; image-step guard accepts the layer-split path;
  VIS_DIAG.
- 单请求续写对齐；NVMe 停车改为静置后预写、淘汰不同步写；识图步守卫认可按层分段路径；
  识图诊断 VIS_DIAG。
- 5 images per request; `--language-model-only` removed.
- 每条请求最多 5 张图；去掉 `--language-model-only`。
