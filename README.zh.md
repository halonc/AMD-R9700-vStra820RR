# vStra820RR

> **把 Strata 的思路搬进 vLLM 的单卡 R9700 推理框架——借助第三方高性能内核，做到可上生产、并发更强，KV cache 针对 NVMe SSD 做了深度优化。**

> 原文：*A single-R9700-specific LLM serving framework that brings Strata's philosophy into vLLM, using third-party high-performance kernels — production-ready, with more concurrency, and a KV cache heavily optimised for NVMe SSD.*

[English](README.md) | 中文

这不是一个通用推理框架。它记录的是一个具体工程：让 **Qwen3.8-Flash-Next**（176B MoE，3-bit W3A8，204,800 上下文）在 **一张 32 GB 的 AMD Radeon AI PRO R9700**（RDNA4，gfx1201）上**稳定、持续地跑好**。底座是 Paiton 的 vLLM 插件，加上 Strata 的专家分层与会话停车思路。

所有数字都是这张卡上测的，每个数字背后都有窗口日志和原始 JSON。试过但**没用**的旋钮列在 [docs/DEAD-ENDS.md](docs/DEAD-ENDS.md)，省得你再烧一晚上。

## 能力

| | |
|---|---|
| 模型 | Qwen3.8-Flash-Next，3-bit 专家（W3A8），48 层，512 专家 top-10 |
| 显卡 | 1 × AMD Radeon AI PRO R9700，32 GB，ROCm 10 |
| 上下文 | 204,800 token |
| KV | 显存 6.17 GB，另加 NVMe 会话停车层 |
| 解码 | 单流约 55–63 tok/s（128 token 请求，含首字）；MTP 每步 4 token 约 33.5 ms |
| 并发 | 4 路合计约 114 tok/s（开 FD 可到约 131），8 路约 127 |
| 预填充 | 16K 约 3,810–3,850 tok/s；8K 约 2,450 |
| 长上下文 | 200K 提示词首字约 55–56 s，连续两次完成 |
| 识图 | 可用：冒烟 12/12，视觉塔放主机 |
| 质量 | GSM8K-300 295/300（98.3%），PPL 9.2178 / 7.7545 / 1.6545（中/英/代码） |

单流那个数含首字成本，纯解码的步进率更高；两个数回答的是不同问题，所以都列出来。

## 结构

三层，两个接缝：

1. **vLLM 0.29 是壳**：调度、连续批处理、KV 块、OpenAI API、CUDA graph，全部不重写。
2. **Paiton 的内核是算力**：公共镜像提供这个模型在 RDNA4 上的融合 MoE、GDN、QSA、PLE、MTP。
3. **Strata 的分层是内存策略**：专家分冷热，热集在显存、冷专家由 CPU 计算并流式搬运，prefill 之后按请求调整热集；会话 KV 停到主机锁页内存、溢出到 NVMe，所以 32K 会话续聊约 1 秒，而不是重新预填充 9–11 秒。

两个接缝：

- `overlay/rel/vis_ov2b_fd/fnx_experts.py`：替换插件的专家模块，负责冷热切分、CPU 冷路径、prefill 暂存、按请求驻留。
- `overlay/rel/r8/` + `overlay/rel/vstra_*.py`：会话停车（`r8_park.py`）、检查点策略、内存预算规划（`vstra_plan.py`）、运行期守护（`vstra_guard.py`）和两个小中间件（32K 限流、识图守卫）。

## 复现

前置：

- 一张 R9700（32 GB），ROCm 10，`/dev/kfd`、`/dev/dri`。
- 公共底座镜像（`compose.yaml` 里按 digest 钉死）：39.5 GB。
- 权重（公共，不随仓库分发）：见 [weights.md](weights.md)。专家 44 GiB，PLE 表约 49 GiB，建议 64 GB 系统内存。

然后：

```bash
git clone https://github.com/halonc/vStra820RR
cd vStra820RR
cp env/v-fd1.env.example env/v-fd1.env   # 填 MODEL_DIR / CKPT_DIR / PLE_DIR / CACHE_DIR
docker compose up
```

compose 把 4 MB 的 overlay 挂到公共镜像上，不需要自己 build 镜像。入口先跑 `vstra_plan.py`：探测主机（NUMA 节点、可用内存、CPU 集合），写一份计划，再启动 vLLM。主机不符合计划（不是 R9700、空闲显存不够、不支持的内存拓扑）就拒绝启动，不静默降级。

验证：

```bash
python3 bench/bench_api.py --base http://127.0.0.1:8080 --n 128 --conc 1,4
```

预期：`c1 ≈55–63`、`c4` 合计 `≈110–130`，探针能答出 "Paris"。

## 仓库内容

```
overlay/rel/      4 MB 运行期差分（专家模块、r8 停车、规划器、守护、识图）
runtime/          Paiton 启动器 + 我们的小库（libgcpu、libr4、libtsmark、PLE gather）
config/           产生这些数字时用的 docker 命令与 compose 配置
env/              环境矩阵（V-fd1 = FD + 识图 + C3 + mixcap + GUARD=1）
bench/            脚本与原始结果
docs/             架构、方法、结果、死路、运维
weights.md        模型与 3-bit 导出的获取方式
```

## 诚实说明

- **一个模型、一张卡**：内核和 overlay 是给 Qwen3.8-Flash-Next + R9700 定制的；换模型要改内核常量和专家几何，换卡不支持。
- **GPU 同时是测试机**：每个实验都要开窗口停服务，所以验证慢、噪声大；上面的数字是多个窗口的中位，不是一次跑出来的。
- **有些路径还脆**：守护、停车冻结/解冻、混合批首字这三处都在生产里出过缺陷；修复在这棵树里，但仍需要 soak 之后才敢完全信。
- **许可是混的**：我们的代码 MIT；运行时依赖 Apache-2.0（Paiton、vLLM）、BSD/MIT（PyTorch、Triton、ROCm），权重是 Qwen Community License。见 [NOTICE.md](NOTICE.md)。

## 许可

本仓库原创材料 MIT——见 [LICENSE](LICENSE) 与 [NOTICE.md](NOTICE.md)。模型权重**不包含**，仍受 Qwen Community License 1.0 约束。
