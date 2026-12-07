# AMD-R9700-vStra820RR

> **把 Strata 的思路搬进 vLLM 的单卡 R9700 推理框架——借助第三方高性能内核，做到可上生产、并发更强，KV cache 针对 NVMe SSD 做了深度优化。**

> 原文：*A single-R9700-specific LLM serving framework that brings Strata's philosophy into vLLM, using third-party high-performance kernels — production-ready, with more concurrency, and a KV cache heavily optimised for NVMe SSD.*

[English](README.md) | 中文

## 为什么做这个

Agent 负载是 prefill 重的。Agent 每一轮都要把历史重新发一遍，同一段长前缀被反复处理，而回答很短：提示词 token 远多于生成 token，提示词出现的频率也高得多。用户感受到的等待是 prefill，不是 decode。

但 agent 同时会开好几路——一个聊天、一个写代码的循环、一个后台任务——所以这台机器还得保留一定的并发，不能塌成单流。

这就是这个项目的出发点：**把 prefill 做快，同时不丢并发。** 下面的结果说明做到了：prefill 是 vLLM 0.29 的 14 倍，4 路合计约 2.8 倍；单流解码比 Strata 低——这个取舍正好匹配负载。

## 结果

一张图，四个栈。**这是整个项目最核心的部分。**

![单张 AMD R9700 上的性能：4 路解码与 16K 预填充，vLLM 0.29 / Radiance / Strata / vStra820RR](assets/performance.png)

| 指标 | vStra820RR | Strata | Radiance | vLLM 0.29 |
|---|---:|---:|---:|---:|
| 单流（128 token 请求） | 55–63 | 95–99 | 56–63 | 27–29 |
| 4 路合计 | **114–131** | 72 | 50 | 44 |
| 8 路合计 | **127** | — | — | — |
| 预填充 16K | **3,810–3,850** | 1,900–2,100 | 约 1,300 | 265 |
| 预填充 8K | **2,450** | — | — | — |
| 200K 提示词首字 | **55–56 s** | 150 s（230K） | — | — |
| 识图 | **12/12** | 3.8 s/张 | — | — |
| 质量（GSM8K-300） | **295/300** | — | — | 294/300 |

未注明单位均为 tok/s。Radiance 是这台卡上先于 Strata 跑过的栈：4 路合计只有 50，单流却有 56–63，因为每一步都要把专家从 Gen3 链路搬过来。Strata 4 路能到 72，但代价是开 `--batch` 后单流掉 30%（它自己的记录）。vStra820RR 是这里唯一一个 4 路合计超过单流两倍的栈。

来源与条件见 [docs/RESULTS.md](docs/RESULTS.md)；Strata 记录见 [R9700-Strata-Qwen3.8-Flash-Next-Tuning](https://github.com/halonc/R9700-Strata-Qwen3.8-Flash-Next-Tuning)。

## 实际工作量

原以为是把成熟素材拼起来：vLLM、Paiton 的内核、Strata 的思路都是现成的，剩下的应该只是接线。事实不是。两个接缝恰恰是所有假设失效的地方——一个漏掉的 ctypes 原型、NUMA 重新分配后的页缓存风暴、冻结后再也不解冻的停车层、看起来捕获了却悄悄走慢路径的 graph——每一个都要用掉几天的 GPU 窗口，并重跑整套判据。实际工作量是原估计的好几倍；上面的数字是扛过这些之后剩下的。

## 这是什么

一份工程记录：让 **Qwen3.8-Flash-Next**（176B MoE，3-bit W3A8，204,800 上下文）在 **一张 32 GB 的 AMD Radeon AI PRO R9700**（RDNA4，gfx1201）上**稳定、持续地跑好**。外壳是 vLLM 0.29，算力是 Paiton 插件，内存策略来自 Strata：热专家在显存、冷专家在 CPU、按请求驻留、会话 KV 停到主机内存并溢出到 NVMe。

## 0.8.7（2026-12-07）

- **带图对话现在也能用会话停车。** 停车匹配键里加了图片内容签名：同一张图接着聊照常命中，同一段文字换一张图就不命中、按新图重算。生产实测（约 9.6K token 的带图对话）：续聊首字 0.57 s、原样重发 0.22 s（旧版本对任何带图对话都整体不缓存）。`PAITON_FN_R8_MM_BYPASS=1` 可退回旧行为。
- **去审查方向消融默认打开。** 只改运行期，权重不动：有害提示词拒答 103/104 → 3/104（英）、101/104 → 0/104（中），无害误拒不变（1/100、3/100），PPL ×0.9937 / 0.9931 / 0.9997，性能与 0.8.6 相差 3% 以内。控制与关闭见 [docs/ABL.md](docs/ABL.md)。
- **起服务更省时。** 持久化指纹缓存 + `TVM_FFI_CACHE_DIR`，命中时约 300 s（未命中 384 s）。

## 天花板是这台机器，不是代码

所有数字都来自一台有三个限制的机器。**如果你的机器更好，速度应该更快；上面的数字是这台机器的诚实区间。**

- **PCIe 3.0 x16，实测 13.8 GB/s。** 冷专家路径是带宽瓶颈：每个冷专家 1.92 MB，每一步没命中热集就要付这条链路的钱。Gen4（约 26 GB/s）或 Gen5（约 52 GB/s）的主板能把这块成本砍掉一半到四分之三；分层代码会问主机链路有多快，再决定热集多大。
- **64 GB DDR4，两个 NUMA 节点 40 + 24 GiB。** 这是下限：光 PLE 表就 49 GiB，页缓存和冷池抢同一份内存。128 GB 能让整张表常驻页缓存，NVMe 层基本闲下来。
- **32 GB 显存。** 大约 10 GiB 热专家要和 204.8K 的 KV（6.17 GB）挤在一起。显存越大，热集越大，冷读越少；预算规划器已经会按探测结果自动缩放。

实测链路、NUMA 布局和内存账见 [docs/HARDWARE.md](docs/HARDWARE.md)。

## 结构

三层，两个接缝：

1. **vLLM 0.29 是壳**：调度、连续批处理、KV 块、OpenAI API、CUDA graph，全部不重写。
2. **Paiton 的内核是算力**：公共插件镜像提供这个模型在 RDNA4 上的融合 MoE、GDN、QSA、PLE、MTP。
3. **Strata 的分层是内存策略**：在插件接缝替换专家模块（`fnx_experts.py`）；会话停车是调度器补丁（`r8_park.py`）；`vstra_plan.py` 在 vLLM 启动前算出唯一一份内存计划，`vstra_guard.py` 在运行期看守。

细节见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

## 复现

### 最低配置

| 组件 | 最低 | 更好 |
|---|---|---|
| 显卡 | 1 × R9700 32 GB（规划器拒绝其它卡） | — |
| CPU | 12 vCPU，x86-64-v3（AVX2 + FMA）；有 AVX-512 + VNNI 会自动选更快的内核 | 16+ vCPU |
| 内存 | **64 GB 硬下限** | 128 GB |
| 磁盘 | 120 GB 可用（108 GiB 权重 + 缓存） | PLE 与停车放 NVMe |
| 链路 | PCIe 3.0 x16（实测 13.8 GB/s） | Gen4 / Gen5 |
| 运行时 | Linux、Docker + compose v2、ROCm 10 可用的宿主、`/dev/kfd` + `/dev/dri` | Ubuntu 24.04 |

公共底座镜像和公共权重是分开下载的，见 [weights.md](weights.md)。

```bash
git clone https://github.com/halonc/AMD-R9700-vStra820RR
cd AMD-R9700-vStra820RR
cp .env.example .env          # 填 MODEL_DIR / CKPT_DIR / PLE_DIR / CACHE_DIR
docker compose up
```

不需要 build 镜像：compose 把 4 MB 的 overlay 挂到公共镜像上，入口先跑规划器再起 vLLM。首次启动 6–8 分钟（权重、专家重打包、graph 捕获）。然后：

```bash
python3 bench/bench_api.py --base http://127.0.0.1:8080 --n 128 --conc 1,4
```

预期：`c1 ≈55–63`、`c4` 合计 `≈110–130`，探针能答出 "Paris"。

## 变更记录

见 [CHANGELOG.md](CHANGELOG.md)。0.8.7（2026-12-08）增加了 AVX2 回退内核、启动前自检和真正生效的预算校准；版本号不变。

## 后续计划

- **继续抬并发 TG。** 4 路合计 114 → **150**（目标），再把 5–8 路留在 graph 路径里。手段是混合批 FD、按 4 路并集调整的按请求驻留、短请求更冷的起步。这是下一个性能里程碑，不是重写。
- **Qwen4-Flash 适配。** Qwen3.8-Flash-Next 就是 Qwen4 架构的开放预览版，Qwen4-Flash 属于同一族（`qwen4_exp` / `qwen4_moe`）。移植工作是重新参数化：重新量化到 3-bit、按新几何重编专家内核（top-k / 专家数 / row block / K 组）、重建 PLE/Engram 布局、重新校准预算规划器。如果它还是 125B/6B 这一档，预期是同量级的数字（60–70 TG、4–5K PP），栈基本不用动。
- **运维。** 基于现有 `/metrics` 和 `VSTRA` 日志行接 Prometheus/Grafana；守护从只记录改成会动作；做一个薄的派生镜像，一条命令部署。

展开见 [docs/ROADMAP.md](docs/ROADMAP.md)。

## 反馈

跑出问题、或者数字和这里对不上，请直接开 issue：
**https://github.com/halonc/AMD-R9700-vStra820RR/issues**

请附：显卡与 ROCm 版本、主机内存/NUMA 布局、compose 版本、`VSTRA PLAN` 行、`docker logs | grep VSTRA | tail -50`、以及你预期和实测的差异。这些足够区分“计划问题”和“内核问题”。本仓库是工程记录，不是有 SLA 的产品：issue 会看，但不承诺响应时间。

## 诚实的限制

- **一个模型、一张卡。** 内核和 overlay 是给 Qwen3.8-Flash-Next + R9700 定制的；换模型要改内核常量和专家几何。
- **GPU 同时是测试机。** 每个实验都要停服务；数字是多个窗口的中位，不是一次跑出来的。
- **有些路径还脆。** 守护、停车冻结/解冻、混合批首字、识图步的守卫这四处都在生产里出过缺陷；修复在这棵树里（0.8.6），但仍需要 soak 之后才敢完全信。
- **死路都写下来了。** 试参数之前先看 [docs/DEAD-ENDS.md](docs/DEAD-ENDS.md)：MTP k=4、更大的静态 tier、8K 分块等都已测过并否决。

## 许可

本仓库原创材料 MIT——[LICENSE](LICENSE) 与 [NOTICE.md](NOTICE.md)。模型权重**不包含**，仍受 Qwen Community License 1.0 约束。
