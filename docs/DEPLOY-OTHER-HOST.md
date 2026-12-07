# 在另一台机器上部署 vStra820RR / Deploying vStra820RR on another machine

版本 / version：0.8.7（git 标签 / tag `v0.8.7`，分支 / branch `r15`）。中文在前，英文在后。/ Chinese first, English follows.

---

## 1. 硬件要求 / Hardware requirements

| 项 / item | 要求 / requirement | 说明 / notes |
|---|---|---|
| 显卡 / GPU | **AMD Radeon AI PRO R9700 32 GB**（0x1002:0x7551），只支持这一种 / the only supported card | 显存常数与内核都按它实测/调过；别的卡启动前就拒绝。/ VRAM constants and kernels are tuned for it; other cards are refused before start. |
| CPU 指令集 / CPU ISA | 至少 **AVX2 + FMA**（x86-64-v3：Intel Haswell / AMD Zen 起）；有 **AVX-512 + VNNI**（如 Xeon Cascade Lake）更快 / at least AVX2+FMA (x86-64-v3); AVX-512+VNNI is faster | 启动时按 CPUID 自动选冷专家内核版本；两版都不行就拒绝启动。/ The cold-expert kernel is picked by CPUID at start; if neither build can run, startup is refused. |
| 内存 / RAM | 至少 **64 GB**（规划器按 60 GiB 可见内存为下限）/ at least 64 GB | 冷专家池约 34 GiB + 引擎约 6 GiB + 余量；内存越大，多会话缓存（C3 主机层）越大：仿真 64 GB≈4.5–6 GiB、128 GB≈15.5 GiB、256 GB≈16 GiB（上限）。/ cold-expert pool ~34 GiB + engine ~6 GiB + margin; more RAM → bigger multi-session cache. |
| 核数 / cores | 至少 **8**，建议 16–24 / at least 8, 16–24 recommended | 冷专家线程最多 18 个；少于 8 核自检打 WARN。/ up to 18 cold-expert threads; < 8 cores gives a WARN. |
| NUMA | 单路、双路都行，自动探测 / single or dual socket, auto-detected | 双路时冷专家池放核多的节点、服务进程放另一节点。/ with two nodes the pool goes to the node with more cores. |
| 磁盘 / disk | 模型放本地 NVMe（约 60 GB）；可选：NVMe 停车目录可用 ≥ 8 GiB、支持 O_DIRECT / models on local NVMe (~60 GB); optional parking dir ≥ 8 GiB free with O_DIRECT | 停车目录不够时该层自动关并打 DEGRADE。/ The parking tier turns itself off (DEGRADE) when space is short. |

实测过的配置 / tested configuration：Xeon Gold 6252（24 核给 VM、2 个 NUMA 节点、AVX-512）、64 GB（可见 62.9 GiB）、R9700 32 GB、amdgpu 驱动 6.19.14、镜像 `ghcr.io/eliovp/paiton-vllm-plugin:qwen38-flashnext-rocm10-vllm029-20261017-r1@sha256:b801bafd…`。
其它配置只在规划器仿真里跑过（`work/r15/tests/test_preflight.py` 的 54 格矩阵）。/ Other configurations were only simulated by the planner.

## 2. 软件 / Software

- Linux + amdgpu 驱动（`/dev/kfd`、`/dev/dri` 可用）/ Linux with the amdgpu driver.
- Docker + docker compose v2。/ Docker and docker compose v2.
- 上面那个镜像（按 digest 拉取）/ the image above (pull by digest).
- 宿主机 python3（只用标准库）、git。/ host python3 (stdlib only) and git.

## 3. 从零构建 / Build from scratch

```bash
git clone <仓库 / repo> vstra && cd vstra && git checkout v0.8.7
# 3.1 主机侧库（CPU 容器里编，不用 GPU）/ host-side libraries (built in a CPU-only container)
bash work/r15/hostlib/build_hostlibs.sh            # 产物 / output：libgcpu.avx512.so libgcpu.avx2.so libr4.so libple_gather_mt2.so SHA256SUMS
# 3.2 自包含发布包（从 git 按清单取文件、逐个核 md5）/ self-contained bundle (files taken from git by manifest, md5-checked)
bash work/r15/portable/mk_bundle.sh --manifest work/r15/portable/rel_manifest.json \
     --hostlib <3.1 的产物目录 / output dir of 3.1> --out /opt/vstra/bundle
# 3.3 compose（机器专有值都在 .env）/ compose (all machine-specific values live in .env)
cp -r work/r15/portable/compose /opt/vstra/compose && cd /opt/vstra/compose
mkdir -p abl logs parkdisk && cp /opt/vstra/bundle/rel/abl/release/abl-c4s125f16-20261129/control.json abl/   # 去审查控制文件 / abl control file
cp .env.example .env    # 改 / edit：VSTRA_CK=/opt/vstra/bundle、VSTRA_MODELS、VSTRA_PLE_DIR、VSTRA_CACHE、VSTRA_ABL_CACHE、
                        #            VSTRA_GPU_UUID、VSTRA_RENDER_GID、VSTRA_UID/GID、VSTRA_NVME_KV_DIR
docker compose config > /dev/null && docker compose up -d
```

`.env` 里要按本机改的值 / values to set for your machine：

| 变量 / variable | 怎么取 / how to get it |
|---|---|
| `VSTRA_CK` | 3.2 的输出目录 / output dir of step 3.2 |
| `VSTRA_MODELS` | 放 `paiton-flashnext-w3a8` 与 `paiton-flashnext-w3a8-view48` 的目录 / dir holding both model folders |
| `VSTRA_PLE_DIR` | PLE 原始分片目录 / raw PLE shard dir |
| `VSTRA_CACHE`、`VSTRA_ABL_CACHE` | 两个**不同的**可写空目录（编译缓存；abl 开时用后者）/ two **different** writable dirs |
| `VSTRA_GPU_UUID` | `cat /sys/class/drm/card*/device/unique_id`（R9700 那块 / the R9700 one） |
| `VSTRA_RENDER_GID` | `getent group render \| cut -d: -f3` |
| `VSTRA_UID`、`VSTRA_GID` | 能读模型、写缓存的用户 / a user that can read models and write caches |
| `VSTRA_NVME_KV`、`VSTRA_NVME_KV_DIR` | NVMe 停车层开关与目录（不用就 `VSTRA_NVME_KV=0`）/ parking tier switch and dir |

模型哈希全量校验（建议首次部署做一次，约几分钟）/ full model hash check (recommended once):

```bash
docker run --rm -v $VSTRA_MODELS/paiton-flashnext-w3a8:/models/ck:ro -v $VSTRA_ABL_CACHE:/cache \
  -v /opt/vstra/bundle/rel:/r15:ro --entrypoint python3 <镜像 / image> /r15/vstra_preflight.py --verify-models /models/ck
```

## 4. 启动前自检怎么看 / Reading the preflight output

启动后先看这几行（`docker logs 8080-vStra820RR 2>&1 | grep -E "VSTRA (PREFLIGHT|ITEM cpu|SETTLE|CALIB|DEGRADE|REFUSE)"`）。
/ Look at these lines first after start.

```
VSTRA PREFLIGHT cpu OK isa=avx512 lib=/r15/hostlib/libgcpu.avx512.so（自动（CPUID））… / … (auto (CPUID)) …
VSTRA ITEM cpu isa=avx512 lib=/r15/hostlib/libgcpu.avx512.so src=auto …
VSTRA PREFLIGHT memory OK 总 62.9 GiB，可用 59.6 GiB；2 个 NUMA 节点 … / total 62.9 GiB, available 59.6 GiB; 2 NUMA nodes …
VSTRA PREFLIGHT cores / gpu / rocm / mlock / model / nvme …
VSTRA SETTLE first=… last=… stable=1 …          # 等可用内存稳定 / waited for MemAvailable to settle
VSTRA CALIB use=0|1 …                           # 是否用上本机校准 / whether this machine's calibration is used
VSTRA ITEM c3 mode=host want=… give=… segs32k=… # 多会话缓存主机层 / multi-session cache host tier
VSTRA DEGRADE feature=… why=… / …              # 任何功能降级都有一行 / every degradation is logged
```

- 级别 / levels：`OK` 正常 / fine；`WARN` 能跑但有代价（看"修法 / fix"）；`INFO` 只报告；`FAIL` → 不启动。
- 任何 `FAIL` → 打 `!!! VSTRA REFUSE …`（中文 / English 原因与修法），容器以退出码 3 结束，**在任何引擎进程起来之前**。
  / Any FAIL prints `!!! VSTRA REFUSE …` and the container exits with code 3 before any engine process starts.

## 5. 校准 / Calibration

- 规划器默认按"引擎其它内存 7.08 GiB"记账；第一次启动预热、并且服务空闲满 60 s 后实测（`VSTRA MEASURE`，扣掉规划器单独记账的部分），写进 `$VSTRA_ABL_CACHE/vstra_calib.json`（abl 关时在 `$VSTRA_CACHE`），日志 `VSTRA CALIB write=1`。
  / The planner assumes 7.08 GiB of other engine memory; after the first warm-up the real value is measured and written (`VSTRA CALIB write=1`).
- 之后每次启动读它（`VSTRA CALIB use=1 … src=auto`），按实测值 × `PAITON_FN_BUDGET_CALIB_FACTOR`（默认 1.0）规划；实测值与默认相差超过 ±40% 视为测错、不用。
  / Later starts read it (`VSTRA CALIB use=1`) and plan with measured × PAITON_FN_BUDGET_CALIB_FACTOR (default 1.0); values more than ±40% off the default are ignored.
- 指纹 = 代码（发布包 MD5SUMS）+ 关键配置 + 硬件，自动生成；换代码、配置或硬件 → 指纹变 → 那一次按默认值规划、再重新写。想固定可设 `PAITON_FN_BUDGET_FPRINT`。
  / The fingerprint (code + key config + hardware) is generated automatically; any change → defaults for one start, then recalibrated.
- 启动时可用内存比校准时少 2 GiB 以上 → `VSTRA DEGRADE feature=mem_a0 …`。
- 上一个容器刚退出、内存还没还完时，规划器先等可用内存稳定（5 s 内变化 < 0.25 GiB，最多 `PAITON_FN_BUDGET_SETTLE_S`=90 s）。
  / If the previous container just exited, the planner waits for MemAvailable to settle (max 90 s).

## 6. 常见拒绝原因 / Common refusals

| 日志 / log | 原因 / cause | 修法 / fix |
|---|---|---|
| `PREFLIGHT cpu FAIL … 需要的指令 CPU 没有 / CPU lacks instructions` | CPU 没有 AVX2+FMA / no AVX2+FMA | 换 x86-64-v3 以上的 CPU / use an x86-64-v3 CPU |
| `PREFLIGHT cpu FAIL … 库文件不存在 / library not found` | `PAITON_FN_HOSTLIB_DIR` 下缺 libgcpu.*.so | 重跑 3.1、3.2 / rerun 3.1 and 3.2 |
| `PREFLIGHT cpu FAIL … cascadelake … 会崩溃 / would crash` | 老部署（没设 HOSTLIB_DIR）跑在没有 AVX-512 的机器上 | 用 3.2 的发布包与 compose / use the bundle and compose from 3.2 |
| `PREFLIGHT gpu FAIL 找不到显卡 / no usable GPU` | 没挂 /dev/kfd /dev/dri，或 `VSTRA_GPU_UUID` 不对 | 见 3.3 表 / see table in 3.3 |
| `PREFLIGHT gpu FAIL 不是 R9700 / not an R9700` | 别的显卡 / other GPU | 只支持 R9700 32 GB / R9700 32 GB only |
| `REFUSE gpu=vram_free … 别的进程占着显卡 / another process is using the GPU` | 显卡被占 / GPU busy | 停掉占显存的进程 / stop it |
| `PREFLIGHT memory FAIL … 64 GB` | 内存不够 / too little RAM | ≥ 64 GB |
| `REFUSE mem 必须项放不下 / required items do not fit` | 可用内存太少（别的服务占了） / too little free RAM | 停掉别的大内存进程或加内存 / free or add RAM |
| `PREFLIGHT model FAIL … 缺 N 个文件 / missing files` | 模型没拷全 / incomplete model copy | 拷全后 `--verify-models` |
| `PREFLIGHT model WARN … 没做过全量哈希校验 / no full sha256 check` | 只是没校验过 / not verified yet | 跑第 3 节的 `--verify-models` |

## 7. AVX2 机器上的表现 / Behaviour on AVX2-only machines

在实测机（有 AVX-512）上用 `PAITON_FN_HOSTLIB_ISA=avx2` 强制走 AVX2 版测得 / measured on the test machine by forcing the AVX2 build：

| 项 / item | AVX-512 版 | AVX2 版 | 说明 / notes |
|---|---|---|---|
| PPL zh / en / code | 9.1594 / 7.7006 / 1.6541 | **逐位相同 / bit-identical** | 冷内核两版输出逐位相同（47 段单测）/ both builds produce identical outputs |
| 看图 / vision 12 题 | 12/12 | 12/12 | |
| 真实用法 18 题 / real-use 18 Q | 答错 0 | 答错 2 | 模型本身会偶尔数错（0.8.6 也是 2/18）/ the model occasionally miscounts |
| 单流解码 / single-stream decode | 63.3 tok/s | 56.0 tok/s（约 −11.5%） | 同一窗口各 3 次均值 / mean of 3, same window |
| 冷专家内核微基准 / cold kernel microbench（4 线程） | 579–2398 µs | 985–3663 µs | 慢 1.5–1.7× / 1.5–1.7× slower |
| 转码 / transcode（每专家, 4 线程） | 133 µs | 173 µs | 慢 1.3× |

真正只有 AVX2 的 CPU（Zen、老 Intel）没有实测，速度只是参考；功能在 qemu 模拟 Haswell 下验证过。
/ Not measured on a real AVX2-only CPU; functionality was verified under qemu (Haswell model).

## 8. 这份说明的验证 / How this guide was verified

12-08 在一个干净目录里照第 3 节走了一遍（不用 GPU）/ followed section 3 in a clean directory (no GPU)：
`git clone --branch r15` → `build_hostlibs.sh`（39 s；四个库 md5 与线上部署的完全相同）→ `mk_bundle.sh`
→ 发布目录 104/104、`/r4` 依赖 8/8 与线上逐个 md5 相同；`mk_portable_compose.py --check-env` 用 VM 取值展开与生产 4/4 完全相同。
/ The bundle matched production file-for-file (104/104 + 8/8) and the portable compose rendered identically (4/4).

## 9. 本次没覆盖的 / Not covered

- 真 GPU 只在上面那一台机器上跑过；别的 CPU / 内存 / 核数组合只做了规划器仿真，没在真机上跑过。
  / Real-GPU runs only on the tested machine; other combinations were simulated only.
- 镜像里厂商自带的库（paiton 插件、ROCm、PyTorch）不在本仓库构建范围内。/ Vendor libraries inside the image are not built here.
