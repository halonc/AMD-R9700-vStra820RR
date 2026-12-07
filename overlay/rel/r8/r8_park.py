"""R8 方案 S 阶段 1：非前缀缓存模式下的"会话停车"（单会话直通 + 轮首检查点）。

R11 第 6 轮重建说明（2026-12-01）：
  基线 = 提交 d9227c2 的 work/r8/r8_park.py（C1 多检查点，**不含**快照根治）。
  另补 061f5e4 的 .block_id 下标修复：真实 vLLM 传 KVCacheBlock 对象，不能直接当张量下标；
  统一走 _bid()（有 .block_id 用 .block_id，自测的 int 原样返回）。
  **不包含** 6ebb957 / 62505f0 / 061f5e4 的条件快照根治（_page_ok / MTP 有效列 / _restore_snap / SNAP-DIAG）：
  零重算快照（情形 A）已放弃（r11w3b、r11w4 连续在真服务上失败；生产 PAITON_FN_R8_SNAP=0、CASE_A=0）。
  生产/窗口/冒烟一律显式 SNAP=0 + CASE_A=0；该配置下任何快照函数都不会被调用（r8_selftest.py 有专项检查）。
  模块默认值保留 cond 只为旧自测兼容，不代表推荐配置。
  r11w4 的 KeyError 根因：061f5e4 的 _restore_snap 在 worker pre 里查 runner.req_states.req_id_to_index[rid]，
  而 worker pre 钩子跑在 GPUModelRunner._update_states 之前，新请求还没登记 → KeyError(req_id)。
  本文件没有 _restore_snap（快照线不追），SNAP=0 时 _cond_tables 也不会跑，因此该路径不存在。

R11 第 8 轮（2026-12-01）：检查点免切策略。r11w5/w6 的 PP16K 实测多检查点比单检查点慢 41–44%
（6.05/6.17 s vs 4.27 s），原因是 grid=12288 把 16K 提示词多切成一个 >64 行的 prefill 步；每个这样的步
都要 48 层各搬一次 725 MiB 冷专家（~2.6 s），所以多一刀就是 +1.9 s。新规则（ckpt_positions/_ckpt_free）：
额外检查点只允许落在 (a) 自然步边界 start + j*PAITON_FN_R8_NAT_MAX（默认 16384，须与
--max-num-batched-tokens 一致），或 (b) 末尾 <= CKPT_TAIL(64) 行（切出来的尾巴走解码路径，不搬冷专家）；
其他位置丢弃并打 `ckpt 免切过滤`。代价是 16K 纯文本不再有 grid 检查点（CKPTS=3 与 =1 完全等价）。

R11 C3（2026-12-01，默认关）：PAITON_FN_R8_MULTI=1 打开"多会话同时停车 + 跨会话共享前缀"。
  - 停车会话的 KV 与检查点下放到主机（HostArena：pinned + pageable 两段，字节预算由
    PAITON_FN_R8_HOST_PIN_GB / PAITON_FN_R8_HOST_PAGE_GB 决定，默认各 4 GiB，不再默认 16+7.5）；
    搬运走专用 copy_stream + event，不同步主机、不阻塞解码步；**搬运完成前会话状态不是 PARKED，不能被匹配**。
  - 共享锚点只落在第 8 轮 C1 的 _ckpt_free 位置（自然步边界 NAT_MAX 的倍数，或末尾 <= CKPT_TAIL 行），
    绝不因为锚点多切一刀（否则首轮 PP 多付约 2.7 s/刀）。
  - 零重算快照（情形 A）不做：MULTI=1 时强制关闭快照路径，CASE_A 一律 False。
  - PAITON_FN_R8_MULTI=0 时所有 C3 分支不进入，行为与第 8 轮 C1 版逐位相同（r8_selftest 有专项检查）。
  - 跨会话命中只读共享锚点：KV 从源会话（VRAM 块或主机槽）复制到新申请的块，不做可写共享；
    同会话私有检查点仍按 C1 整块转交（所有权转移）。
  - 主机预算不够时按 pageable → pinned 的 LRU 淘汰；仍不够则 host_refuse（不停车，冷算，计数）。
  - 首轮开销（2026-12-02）：r8_park=0 的请求完全不走停车/共享路径（不复制提示词、不扫会话/锚点、
    不哈希、不建计划）；共享锚点只在 r8_ckpts>=2 的请求上加，且与 auto=end 相差 <=CKPT_TAIL(64) 时
    用共享锚点替掉 auto（16K 纯文本恢复"CKPTS=3 与 =1 等价"）；锚点哈希在计划时按免切位置只算一次。
    匹配扫描把提示词/会话 token 各转一次 int64 缓存（旧写法每个会话/锚点都重转一遍，18 会话时 ~44 ms/请求）。
  - 请求结束即预写回（R12 §12，2026-12-02；取代 §11 的推迟队列）：会话停车的那一刻就在副流上
    异步 D2H（KV + 检查点 + 共享锚点），**显存块保留**、会话仍是 PARKED、仍可被命中。
    · 下一个请求命中它：直接用显存那份（副本在途时先等它完成，避免新请求改写正被拷贝的块）。
    · 不命中、需要显存：主机副本已完成的**直接还块（零拷贝）**；副本还在途就只等剩下那部分
      （计数并记录等待毫秒）。释放显存时逐块还池，检查点/共享锚点的设备块一并还。
    · 主机预算不够：先按跨层 LRU 淘汰；仍不够就不预写回（回到"需要时丢弃"，冷算兜底）。
    §11 的 deferred_off / step_end 推迟队列已删除（4a4d1d9 的改动保留）。

R13 P1（2026-12-03，默认开 PAITON_FN_R8_PF_WAIT=1）：调度出的一步里有 prefill 行（新请求或续算，非纯解码）时，
  若还有在途预写回（pre=True、事件未完成），在 Scheduler.schedule 返回后、execute_model 之前同步等它们完成
  （计数 pf_wait / pf_wait_ms，日志 `C3 prefill 前等预写回 n=… 等待=…ms`）。=0 完全回到 c3fix2。
R13 P1b（2026-12-03，同一开关）：生产调度器是 AsyncScheduler，且预写回的主机侧分配（fresh cudaHostAlloc /
  pageable 首写）本身要 0.5–1.9 s，比 D2H 长得多——所以 P1 的等待在窗口里从没触发（下一次 schedule 前事件已经
  完成）。P1b：① 同步点挪到 worker 的 execute_model 开头（任何 restore/专家 H2D/模型前向之前），用
  SchedulerOutput 的 num_computed_tokens 判 prefill；② 预写回只走 pinned 池（HostArena.pool），缓冲按
  形状/类型复用，池空时按 pinned 预算淘汰 LRU 会话回收；③ 完成行加 `拷贝=…ms 有效=…GB/s`（只量 D2H 事件本身）。
R13 P1c（2026-12-03，新开关 PAITON_FN_R8_POOL_PREALLOC=1）：c3p1w3 日志证明池冷时前 8 次预写回的
  `offload_ms`（= 完成行 `耗时`，差 2–22 ms）是 1.0–13.2 s、有效 0.1–0.6 GB/s，池热后 42–63 ms、
  9.4–12.6 GB/s——慢的是主机侧 fresh pinned 分配/页锁定（拷贝流在 ev0 与第一次 copy_ 之间饿死，
  所以它也被算进 `拷贝`），不是 D2H 本身。P1c：启动时（引擎初始化、第一个请求之前）按 HOST_PIN_GB
  一次性分配一块 pinned 平板并触碰页，之后 pinned 缓冲都从平板切 4096 对齐视图（淘汰时字节还给平板），
  预写回请求路径上不再分配。平板分配失败打 `!!!` 并退回 P1b 的按需分配。另：纯解码步在
  `pf_wait_worker` 里零开销返回（无新请求且每行 1 token），不碰 host_pending、不查事件。

0.8.7 A（2026-12-07，图片内容签名 mmsig；设计 docs/R13-图片输入调研_20261202.md §6.3）：
  0.8.6 对带图请求整体旁路（不停车/不命中），贴过图的对话之后每轮全量重算。现在带图请求照常停车/命中：
  签名 = ((identifier, offset, length), …)（vLLM 图片内容哈希 + 占位区间，按 offset 排序；纯文本 ()），入场算一次随
  flags 传进 on_admit / on_finish，存进会话（Park.mmsig）、共享锚点（键与 sh['mmsig'] 只含 K 前的图）、NVMe 盘头/元数据。
  任何"在 K 处命中"都要 K 前的图逐项相同（mm_check），且 K 不在某张图的占位区间内部（跨图边界：不续算半张图；
  建计划时也不在图内部切刀）。逐 token 比较保留。PAITON_FN_R8_MM_BYPASS=1 逐位回到 0.8.6 的整体旁路。
  纯文本请求：签名 ()，所有新判断都被空元组短路，行为/日志/计数与 0.8.6 相同（test_r8_mmsig.py 新旧版对跑）。

只在 PAITON_FN_R8_PARK=1 时由 zzzzzzz_paiton_r8.pth 引导加载；否则完全不导入、不挂任何钩子。
规格见 work/r8/R8_S_规格_20261129.md。核心逻辑（R8Core）不依赖 vLLM，可在 CPU 上自测（r8_selftest.py）；
vLLM 适配（install_*）只挂 6 个方法：
  调度器  Scheduler._get_local_prefix_cache_hit   新请求入场：匹配停车 → 把停车的块整套转交给新请求，返回已算 token 数 n
          Scheduler._reserve_prefill_lookahead     把 prefill 块的结尾卡在检查点位置 K（最后一个 <|im_start|> 之前）
          Scheduler._free_request_blocks           请求结束：满足条件就不释放它的块，改为停车
          Scheduler.schedule                       每步开头：执行推迟的释放；每步结束：没有 prefill 的步执行推迟的下放
          KVCacheManager.allocate_slots            分配失败 → 先释放停车/检查点的块再试一次（停车永远让位）
  worker  GPUModelRunner.execute_model             进入时：恢复检查点（拷到新请求的 mamba 块）；返回后：在 K 处拍检查点
所有块 id 的传递都依赖"调度器与 worker 同进程"（TP1 = UniProcExecutor）；装钩子时核对 pid，不同就整体不生效。
任何不一致 → 丢掉停车、冷算（绝不提供可疑的续算）。
"""
import atexit
import importlib.abc
import json
import os
import pickle
import struct
import sys
import contextlib
import threading
import time

ENV = os.environ
TURN_TOKEN = int(ENV.get('PAITON_FN_R8_TURN_TOKEN', '248045'))     # <|im_start|>
THINK_TOKEN, NL_TOKEN = 248068, 198                                 # <think>、"\n"（tokenizer.json）
MIN_TOKENS = int(ENV.get('PAITON_FN_R8_MIN_TOKENS', '4096'))
# R11 C1：多检查点。默认 1 = 现有单检查点行为（新开关默认关，上线前再定）。
CKPTS = max(1, min(int(ENV.get('PAITON_FN_R8_CKPTS', '1') or 1), 8))
CKPT_TAIL = int(ENV.get('PAITON_FN_R8_CKPT_TAIL', '64') or 0)
CKPT_GRID = int(ENV.get('PAITON_FN_R8_CKPT_GRID', '4096') or 0)
CKPT_MIN = int(ENV.get('PAITON_FN_R8_CKPT_MIN', '2048') or 0)
# R11 第 8 轮：检查点免切策略。只有落在"本来就会切的位置"才打额外检查点，否则丢弃（宁可少命中）：
#   a) 自然步边界 = start + j*NAT_MAX（调度器本来就在 --max-num-batched-tokens 处切块）；
#   b) 末尾 <= CKPT_TAIL 行的解码路径段内（切出来的尾巴 <=64 行，走解码路径，不搬冷专家）。
# NAT_MAX 必须与服务的 --max-num-batched-tokens 一致（生产 16384）。
NAT_MAX = int(ENV.get('PAITON_FN_R8_NAT_MAX', '16384') or 0)
CKPT_MODE = ENV.get('PAITON_FN_R8_CKPT', 'auto')                    # auto（阶段 2 默认）= 生成提示词以 <think>\n 结尾时 turn，否则 end；end = 提示词末尾；turn = 最后一个 <|im_start|> 之前（第一轮多切一刀）
CASE_A = ENV.get('PAITON_FN_R8_CASE_A', '1') == '1'                 # 允许从结束状态续算（还要求结束时没有在途步）
C_POLICY = ENV.get('PAITON_FN_R8_C_POLICY', 'keep')                 # 不匹配（情形 C）时：keep 保留停车 / drop 丢掉
LOG_EVERY = int(ENV.get('PAITON_FN_R8_LOG_EVERY', '1'))
# r8s1d：按层分段（R6-2）的最后一段 <= 64 行时，那一段的 MoE 走解码路径（fnx_experts.py:4855 `if m > 64` 的 else），
# 而 _pf_early 在非末段直接返回（:3836-3838）、末段又不走 prefill → 这一层的暂存块释放事件没记，后面的层会提前覆盖
# 还在被读的暂存块（推断）→ 整个提示词算错且不可复现。保护：凡是 ctx0 % R == 0、行数 > R 且 行数 % R ∈ [1, 64] 的 prefill 块，
# 把块截到 R 的整数倍，剩下 <= 64 行留给下一步（下一步是 <= 64 行的普通步）。默认开（只在模块加载时生效）。
LM_ON = ENV.get('PAITON_FN_R4_LAYER_MAJOR', '0') == '1'
LM_ROWS = int(ENV.get('PAITON_FN_R4_LM_ROWS', '4096') or 4096)
# R8 阶段 1（2026-11-30）：覆盖层 R9 的 TAILFIX 已从根上修掉这个缺陷 → 默认关（模块开着时切块与模块关时完全一样）
LM_TAIL_GUARD = ENV.get('PAITON_FN_R8_LM_TAIL_GUARD', '0') == '1'
DECODE_MAX_M = 64
# 问题 1：续算段 > 64 行时走 prefill 路径，要付一次 ~2.8 s 的冷专家搬运固定成本。可选：续算请求剩余 prompt <= RESUME_CAP 时，
# 每步最多排 RESUME_STEP 行（<= 64 → 走解码路径、不搬冷专家）。默认关（0）；请求可用 vllm_xargs.r8_resume_step 覆盖。
RESUME_STEP = int(ENV.get('PAITON_FN_R8_RESUME_STEP', '0') or 0)
RESUME_CAP = int(ENV.get('PAITON_FN_R8_RESUME_CAP', '512') or 512)
# R8 阶段 2：情形 A（不重算上一轮回答）。异步调度下请求停止时还有一步在途，它把运行状态推过了停止点（规格 §1(d)）。
# 做法：活请求（单请求、带计划）每一步开头，把它的递归状态（全部 state 组第 0 列）拷进 2 格轮换的快照，同时把 worker 侧
# GPU 上的 num_computed_tokens（= 已处理 token 数 P，含拒绝回退，post_update 在上一步 sample_tokens 里写的）拷进同一格。
# 停车后匹配时读出两格的 P：取 P <= 停车 token 数 - SNAP_MIN_RECOMP、新提示词以 tokens[:P] 开头的最大 P，从那里续算（重算 停止 token 附近 O(1) 个 + 新内容）。
# 每步代价 = 一次 ~123 MB 的显存内拷贝。SNAP=1 打开（默认见下）；请求可用 vllm_xargs.r8_snap=0/1 覆盖。
# R10 问题 2：PAITON_FN_R8_SNAP=cond（或请求 r8_snap=2）= 条件快照：每步开头只发一个小 Triton kernel，它在设备上读
# req_states.last_sampled_tokens（上一步最后一个被接受的 token），只有它是本请求的停止 token（EOS / stop_token_ids）时才拷；
# 不是 → 空跑（不碰 123 MB）。max_tokens 停止由调度器侧提前算出最后几步、传 force=1 无条件拷。不做主机同步。
# 覆盖不到的（回退情形 B = 检查点）：停止字符串（主机检测）、停止 token 落在 MTP 一步接受序列中间（快照 P > 停车 token 数）。
# R11 B2（r11w1 真缺陷）：快照拷的是"步开头"状态块，MTP 下它物理上还带着上一步的草稿尾巴（接受偏移记在 per-request 的
# num_accepted_tokens 里，没进快照；新请求入场时被重置为 1）。P 只数被接受的 token，所以 (状态, P) 可能比 P 超前最多 num_spec 个。
# 当 P == 停车 token 数时没有词元可重算，超前的尾巴直接被当成结果 → 第一个生成 token 就错（GATE-A ac32768_d74b3e FAIL）。
# 保守保护：匹配时至少留 SNAP_MIN_RECOMP 个停车词元重算（默认 1，排除 P == 停车 token 数那一格）；设 0 恢复旧行为。
SNAP_MODE = ENV.get('PAITON_FN_R8_SNAP', 'cond')                     # 兼容旧自测保留 cond 默认；生产/窗口/冒烟一律显式 PAITON_FN_R8_SNAP=0（零重算快照已放弃）
SNAP = SNAP_MODE in ('1', 'cond')
SNAP_COND = SNAP_MODE == 'cond'
SNAP_SLOTS = 2
# 遗留快照代码只用于对照调试；SNAP=0 时下面这些函数一次都不会被调用（selftest 专项检查）。
SNAP_MIN_RECOMP = int(ENV.get('PAITON_FN_R8_SNAP_MIN_RECOMP', '1') or 0)   # R11 B2：快照至少重算的停车词元数（0 = 旧行为）
COND_NS = 8                                                         # 停止 token 集合最多 8 个

# ---------------------------------------------------------------- R11 C3：多会话 + 跨会话共享前缀（默认关）
# MULTI=0 时下面所有值只参与 C3 分支，行为与第 8 轮 C1 版逐位相同。
MULTI = ENV.get('PAITON_FN_R8_MULTI', '0') == '1'
# R14 rt5（MB2，2026-12-04）：pinned 预算默认 auto —— 用 vstra_budget.plan() 的 c3_slab_gib；
# 显式数字只当上限（min(auto, 显式)）。模块没挂时退回 rt4 的原行为（PIN=4 / PAGE=4）并打 !!!。
HOST_PIN_RAW = (ENV.get('PAITON_FN_R8_HOST_PIN_GB', 'auto') or 'auto').strip()
try:
    HOST_PIN_REQ = None if HOST_PIN_RAW.lower() in ('auto', '') else float(HOST_PIN_RAW)
except ValueError:
    HOST_PIN_REQ = None
HOST_PIN_GB = float(HOST_PIN_REQ) if HOST_PIN_REQ is not None else 0.0   # 兼容旧读法；0 = auto
HOST_PAGE_SET = 'PAITON_FN_R8_HOST_PAGE_GB' in ENV
HOST_PAGE_GB = float(ENV.get('PAITON_FN_R8_HOST_PAGE_GB', '0') or 0)     # R14：默认 0（rt4 是 4）
BUDGET_POOL_GB = float(ENV.get('PAITON_FN_BUDGET_POOL_GB', '34.0') or 34.0)   # 冷池层数×每层（GiB）
VIT_HOST = ENV.get('PAITON_FN_VIT_HOST', '0') == '1'                     # 识图预算（视觉塔在主机）
HOST_SOFT = float(ENV.get('PAITON_FN_R8_HOST_SOFT', '0.85') or 0.85)    # 软水位（超过就先淘汰到这个比例）
HOST_VERIFY = ENV.get('PAITON_FN_R8_HOST_VERIFY', '0') == '1'          # D2H 后 / H2D 前逐位校验（调试窗口）
MULTI_VRAM = max(0, int(ENV.get('PAITON_FN_R8_MULTI_VRAM', '1') or 0))  # 保留在 VRAM 的最多会话数（其余下放主机）
SHARED_SLOTS = max(0, min(int(ENV.get('PAITON_FN_R8_SHARED_SLOTS', '3') or 0), 3))  # 每请求共享锚点数
SHARED_MAX = max(0, int(ENV.get('PAITON_FN_R8_SHARED_MAX', '8') or 0))  # 共享锚点表上限
SHARED_HASH = max(1024, int(ENV.get('PAITON_FN_R8_SHARED_HASH', '4096') or 4096))   # 索引哈希窗口
# C3 首轮开销（2026-12-02）：共享锚点只在"本请求自己就要多个检查点"时才加。
# r8_ckpts=1 是 PP16K 的单检查点对照臂，不能偷偷多拍一个 shared@K（否则 3:1 对照两边一样，判据失效）。
SHARED_MIN_CKPTS = max(1, int(ENV.get('PAITON_FN_R8_SHARED_MIN_CKPTS', '2') or 0))
# C3 排查（2026-12-02）：只打日志、默认关。每请求一行 R8TIMING：检查点保存、锚点拷主机、
# 本请求开始时后台搬运队列长度、各自毫秒数。关着时不取时间、不建表，行为与不开时完全一样。
TIMING = ENV.get('PAITON_FN_R8_TIMING', '0') == '1'
# R13 §2（P1）：调度出的一步里只要有 prefill 行（新请求或续算，非纯解码）且在途预写回，
# 就在本步任何专家 H2D / 模型前向之前同步等这些 D2H 完成（实测与 prefill 的 H2D 同时跑时 D2H 只有 0.77 GB/s，
# 单独拷 1.2 GiB 约 0.1 s）。默认 1；=0 完全回到 c3fix2（不等待、不打日志、计数器保持 0）。
PF_WAIT = ENV.get('PAITON_FN_R8_PF_WAIT', '1') == '1'
# R13 P1c（默认 1）：预写回的 pinned 主机缓冲池在**启动时**按 PAITON_FN_R8_HOST_PIN_GB 一次性预分配
# （一块 pinned 平板 + 触碰页），之后预写回只从平板切视图，请求路径上不再 cudaHostAlloc/页锁定
# （c3p1w3 实测：池冷时前 8 次预写回 offload_ms=1.0–13.2 s，池热后 42–63 ms）。=0 完全回到 P1b。
POOL_PREALLOC = ENV.get('PAITON_FN_R8_POOL_PREALLOC', '1') == '1'
# R14 rt5（MB2）：平板分配器 v2。=1（默认）归还时合并相邻空闲区间、启动早期用
# mmap(MAP_SHARED|MAP_ANONYMOUS)+MADV_DONTFORK+hipHostRegister 按精确字节分配（不走 torch 的
# 2 的幂取整），并按 vstra_budget 选余量最大节点做 MPOL_PREFERRED。=0 逐位回到 rt4。
SLAB_V2 = ENV.get('PAITON_FN_R8_SLAB_V2', '1') == '1'
# R14 rt5b/rt6b（2026-12-04 05:xx）：平板满时的处理。默认 evict = 绝不在平板外分配 pinned：
#   预写回前先按跨层 LRU 淘汰主机层会话/无主锚点直到平板放得下；仍放不下（单个会话 > 平板）
#   就放弃这次预写回/停车（现有 pre_refuse 路径，冷算兜底），打普通行 `C3 平板满：…`（不带 !!!）。
#   =alloc 逐位回到 rt5 旧行为（平板切不出就 torch.empty_like(pin_memory=True) 平板外分配）。
SLAB_OVERFLOW = (ENV.get('PAITON_FN_R8_SLAB_OVERFLOW', 'evict') or 'evict').strip().lower()
SLAB_KEEP_IN_SLAB = SLAB_V2 and SLAB_OVERFLOW != 'alloc'      # 平板生效时禁止平板外 pinned
# R14 rt6c（Fable 3 §1.2）：平板在读权重前预留并触碰；hipHostRegister 推迟到引擎初始化。
SLAB_EARLY = ENV.get('PAITON_FN_R8_SLAB_EARLY', '1') == '1'
SEG32_GIB = float(ENV.get('PAITON_FN_R8_SEG32_GIB', '1.35') or 1.35)   # 单段 32K 实测（可覆盖）
# node_plan 回退口径（MB1 v2 若给 service_node 则优先用它；没有该键时按 48 层/34 GiB 规划）
BUDGET_LAYER_GB = float(ENV.get('PAITON_FN_BUDGET_LAYER_GB', '0.71') or 0.71)
BUDGET_XCODE_GB = float(ENV.get('PAITON_FN_BUDGET_XCODE_GB', '1.4') or 1.4)
# R14 §2（2026-12-03，最小版）：原样重发时保留"续算用的那个检查点"（及更早仍有效的私有检查点）。
# 缺了它，命中后重新停车只按 start=续算点 规划，K<=续算点的检查点全被丢掉、只剩末尾 auto，
# 下一次原样重发就 L<=K 不命中 → 冷算，表现为首字时长一好一坏地交替（dsh 8.7K/17K/35K 实测）。
# =0 时逐位回到 59a3104 的行为（不保留、单检查点 need=1）。
RESEND_KEEP = ENV.get('PAITON_FN_R8_RESEND_KEEP', '1') == '1'
RESEND_KEEP_MAX = max(1, int(ENV.get('PAITON_FN_R8_RESEND_KEEP_MAX', '3') or 3))  # 每请求最多继承几个
# R14 B2-W4（2026-12-03，默认关）：消息边界切刀 + 完整几何退避保留。
#   PAITON_FN_R8_BOUNDARY=1  在系统提示词（+工具定义）那条消息结束处（第二个 <|im_start|>）切一个
#       msg@K 检查点，并登记成共享锚点（同一前缀只付一次切刀）。只在 chat 模板提示词
#       （tokens[0] == <|im_start|>）且 K >= MSG_MIN、P-K >= MSG_TAILGAP 时切；
#       关时一个字节都不扫，位置表与 rt3 逐位相同（r8_selftest / rt3 用例集对照）。
#   PAITON_FN_R8_GEOBACK=1   完整几何退避保留：命中私有检查点时把旧会话所有 K<=n 的私有检查点摘出来
#       继承，请求结束时与新拍的检查点合并，按 Radiance prefix.cpp:107-127 的绝对桶阶梯（I=GEOM_I）
#       保留 <=GEOM_MAX 个。它是 R14 RESEND_KEEP 最小版（只留续算用的 1 个）的完整版：
#       GEOBACK=1 时接管 _keep_pick（不再受 RESEND_KEEP_MAX 限制），GEOBACK=0 时逐位回到 rt3 的
#       RESEND_KEEP 行为。两个开关都关 = rt3（r8_selftest 用 rt3 的用例集对同一份代码跑 PASS）。
BOUNDARY = ENV.get('PAITON_FN_R8_BOUNDARY', '0') == '1'
GEOBACK = ENV.get('PAITON_FN_R8_GEOBACK', '0') == '1'
MSG_MIN = int(ENV.get('PAITON_FN_R8_MSG_MIN', '4096') or 0)
MSG_TAILGAP = int(ENV.get('PAITON_FN_R8_MSG_TAILGAP', '2048') or 0)
GEOM_I = max(512, int(ENV.get('PAITON_FN_R8_GEOM_I', '4096') or 4096))
GEOM_MAX = max(1, int(ENV.get('PAITON_FN_R8_GEOM_MAX', '8') or 8))
# R14 第二批 C3 修复（2026-12-03，默认开；每项 =0 逐位回到 609665b6 的行为）：
#   RECLAIM_IDLE       P0-1：分配失败时回收无主共享锚点（refs<=0 且 owner 已消失）+ 孤儿 R14 保留检查点
#   EVICT_IDLE_FIRST   P0-2：主机预算不够时先淘汰空闲锚点，再动停车会话（避免把下一段要用的会话当 LRU）
#   CONSUME_FREE_SHARED P0-1：命中消费（_forget_session）后 refs 归零的锚点立即释放 host/设备块
#   SLAB_STRIDED       P1-1：pinned 平板接受非连续源视图（按 numel 切连续块，copy_ 跨 stride）
#   ANCHOR_LOG         P1-3：锚点创建/淘汰行带 blocks/host/refs/owner；分配失败打印剩余锚点账
RECLAIM_IDLE = ENV.get('PAITON_FN_R8_RECLAIM_IDLE', '1') == '1'
EVICT_IDLE_FIRST = ENV.get('PAITON_FN_R8_EVICT_IDLE_FIRST', '1') == '1'
CONSUME_FREE_SHARED = ENV.get('PAITON_FN_R8_CONSUME_FREE_SHARED', '1') == '1'
SLAB_STRIDED = ENV.get('PAITON_FN_R8_SLAB_STRIDED', '1') == '1'
ANCHOR_LOG = ENV.get('PAITON_FN_R8_ANCHOR_LOG', '1') == '1'
# R14 rt6（2026-12-04，第 14 个窗口前；以 rt5 为底）：只改 NVMe 层的三处
# （Fable 咨询 2 §4 第 114–117 行）。DISK_DIR 为空时这三处一次都不会被调用，
# 因而与 rt5 逐位相同（r8_c3_probe 的「rt6 关盘 = rt5」用例证明）：
#   1) 主机热层锁页缓冲的 mbind：rt5 `_mbind_node1` 写死 node1 + MPOL_BIND(2)。
#      rt6 改为 vstra_budget.node_plan(0,1,0) 的余量（cap/remain）最大节点 +
#      MPOL_PREFERRED(1)；单节点/cpuset 只允许 1 个节点/探测失败 → 不 mbind（§10）。
#   2) 写盘不再走页缓存：fsync 之后 posix_fadvise(POSIX_FADV_DONTNEED)（选它而不是
#      O_DIRECT：pickle 流式写不要求对齐缓冲，且不会因未对齐 EINVAL；仍保留 fsync+原子改名）。
#   3) NVMe 读回的 pinned 化：rt5 在请求路径上 torch.empty_like(pin_memory=True)。
#      rt6 先从 pinned 平板切（arena.slab_take），没空间才退回按需分配，并累计计数 + 每次打印
#      （`C3 NVMe 读回：平板切不出…累计 N 次…`，不带 `!!!`，避免被错误行统计误判）。
#
# R14 rt6d（2026-12-04，第 15 个窗口 r14b14 Xd 崩溃后；以 rt6c 为底）：NVMe 层改成"原始字节流"，
# 不再 pickle 张量。根因（第 15 窗口 Xd，HOST_GB=2/DISK_GB=4）：rt6 的平板槽是整块 2 GiB 平板的
# `narrow()` 视图，pickle 一个 torch 张量会把**整个底层 storage**（2 GiB）写进文件、读回时又
# unpickle 成 2 GiB 的 pageable storage（`_disk_obj_bytes` 的 `.tobytes()` 再复制一次）。
# 结果是 1 个 0.55 GiB 会话的盘文件≈2 GiB、读回在请求路径上分配 2 GiB pageable；HOST_GB=2
# 时反复"淘汰落盘→读回"把主机拖进换页（Xd 测量段 pswpin 15.9 GiB / pswpout 22.9 GiB）。
# rt6d 的三条：
#   1) 写盘：自定义格式 C3NVME2（MAGIC + 定长 JSON 头 + 各张量原始字节）。写入用张量的
#      `memoryview` 直接 `os.write`（零 pageable 中转），逐字节算 sha256；写后 fsync +
#      posix_fadvise(DONTNEED)。不再 pickle，盘文件 = 实际字节。
#   2) 读回：先读 JSON 头拿每项 (dtype, shape, nbytes)，预检平板/淘汰，然后从平板切视图，
#      用 `os.readv` **直接读进平板**（零 pageable 中转），边读边算 sha256。
#   3) 任何 NVMe 路径的临时缓冲都走平板（已计入预算）；只有非 torch/非连续的自测回退才用
#      临时 pageable 缓冲，并计入 `_DISK_MEM['page']` 计数（生产路径恒为 0，probe 断言）。
# DISK_DIR 为空时整个模块一次都不会被调用（与 rt6c/rt5b 逐位相同；probe 的关盘用例证明）。
# 未选 O_DIRECT：原始字节流是顺序写，且不要求对齐缓冲；写后 DONTNEED 已让页缓存不驻留，
# 比 O_DIRECT 少一类"未对齐/短写"失败面（Fable 咨询 2 §4 允许二选一）。
#
# R15 L（2026-12-04，窗 7 前置；设计 §4.3）：改成 O_DIRECT 直读直写（C3NVME3）：
#   1) 写：从平板块的 4 KiB 对齐区域直接写（每项按 4 KiB 补齐，补齐字节也在板内），不经页缓存。
#   2) 读：直接读进平板里淘汰出来的空位（4 KiB 对齐），不经页缓存。
#   3) mode/dir/disk/过路缓冲字节全部从计划 items.nvme 读；节点从计划 place.service 读；
#      删掉 `_mbind_node1`。`_disk_repin` 不在请求路径新分配 pinned。
#   4) 目录不支持 O_DIRECT：计划 mode=buffered 时用记账的过路缓冲（统一分配器平板块）；
#      放不下或计划没给字节 → 关 NVMe 层。平板关（含迟分配 off）→ NVMe 层一起关。
#   5) 守护 G2 收缩：块上的会话先落 NVMe 再释放（`_r15_apply_shrink`）。
#
# R13 §3（P2，2026-12-03；R14 B2-W3 移植审核 2026-12-03）：停车 KV 的 NVMe 层。
# 层级 显存 → 主机锁页热层 → NVMe → 丢弃。
#   PAITON_FN_R8_DISK_DIR  NVMe 目录（VM 挂载点 /parkdisk）；空 = 关闭（行为与 P1/7c025d0 逐位相同，
#                          r8_c3_probe 的「DISK 关」用例证明不写/不读/不删、无 C3 NVMe 行）。
#   PAITON_FN_R8_DISK_GB   目录上限（GiB，默认 32）；超了按跨层 LRU 删最老的自己的文件。
#   PAITON_FN_R8_HOST_GB   主机热层总上限（GiB）。设了就把 PAITON_FN_R8_HOST_PIN_GB/PAGE_GB 合成的
#                          预算压到 HOST_GB：pinned = min(HOST_PIN_GB, HOST_GB)，pageable = HOST_GB - pinned。
#                          未设（0）= 沿用 PIN+PAGE（与 P1 完全一致）。判据要求 ≤6。
# 只搬到 NVMe 的会话整段为单位，共享前缀锚点只存一份（引用计数，与主机层同一套 refs/owner）。
# 写盘只在主机层淘汰时发生：后台线程顺序写，写完才释放主机槽；写的时候会话仍可从主机命中。
#
# 与 C3/R14 新逻辑的交互（R14 B2-W3 逐条核对；语义写在这里，代码里用 P2/R14 注释标出）：
#   · R14 重发保留（RESEND_KEEP，ed444a3）：keep 检查点先被 _detach_keep 从源会话的 sess.ckpts 摘出、
#     登记在 self.inherit[rid]，**不属于任何停车会话**，所以既不会被写进 NVMe 文件，也不会被盘淘汰挑走；
#     请求结束时它并进新会话的 ckpts（_finish_multi），此后就是普通私有检查点：_disk_enqueue 按
#     name/K 写盘、_disk_read 按 name/K 还原到 ck['host']，keep 标志原样保留（下次重发仍可 _keep_pick）。
#     _keep_pick 只认 ck['blocks'] 或 ck['host']；盘上会话命中前一定先 _disk_read（见 _admit_multi），
#     所以恢复后 keep 仍可继承。校验坏块的会话直接丢弃冷算，不会拿坏检查点续算。
#   · 锚点回收（P0-1/P0-2，7c025d0）：_shared_idle 要求 refs<=0 且 owner 不在多会话表；盘上会话仍在
#     sessions 里（state=PARKED），所以它的锚点不会被当成无主回收。锚点随 owner 整段落盘（_disk_move
#     清 sh['blocks']/sh['host']），_disk_read 只还原仍在本模块 shared 表、且 owner 仍是该会话的锚点；
#     表里已被 consume 释放/换成别的 owner 的锚点，读回时把对应槽直接还给 arena（不复活死锚点）。
#     _evict_idle_shared 先于会话淘汰（EVICT_IDLE_FIRST）只动无主锚点，不影响盘上会话的可命中性。
#   · pinned 平板（P1c，59a3104）：写盘读的是主机槽 slot['buf']（可能来自平板视图），只读不写；
#     _disk_move 释放槽时走 arena.free → slab_give 把字节还给平板；_disk_read 重新 alloc 后
#     _disk_repin 再尽量钉回锁页。平板非连续视图（SLAB_STRIDED）不影响，因为校验和/写盘按张量内容。
#   · 跨层 LRU：主机淘汰与盘满淘汰都用同一个 (last_used, sid) 口径；_disk_make_room 只挑
#     state=PARKED、pins=0、没有在途写盘的会话（搬运中的 PARKING/RESTORING 绝不作为牺牲者）。
DISK_DIR = (ENV.get('PAITON_FN_R8_DISK_DIR', '') or '').strip()
DISK_ON = bool(DISK_DIR)
DISK_GB = float(ENV.get('PAITON_FN_R8_DISK_GB', '32') or 32)
HOST_GB = float(ENV.get('PAITON_FN_R8_HOST_GB', '0') or 0)
DISK_PREFIX = 'c3park-'          # 只清/删本模块自己前缀的文件
# 会话 7（12-07）：停车后异步预写（盘上留副本、主机副本仍在；淘汰时直接释放、不再同步写）
DISK_PREWRITE = ENV.get('PAITON_FN_R8_DISK_PREWRITE', '1') == '1'
DISK_PREWRITE_DELAY_S = float(ENV.get('PAITON_FN_R8_DISK_PREWRITE_DELAY_S', '30') or 0)   # 主机副本完成后等这么久再写（dsh 逐步停车/命中，防磨盘）
DISK_PREWRITE_PRESS = float(ENV.get('PAITON_FN_R8_DISK_PREWRITE_PRESS', '0.25') or 0)   # pinned 余量 < 上限×此值 → 不等延迟
DISK_PREWRITE_INFLIGHT = max(1, int(ENV.get('PAITON_FN_R8_DISK_PREWRITE_INFLIGHT', '1') or 1))
DISK_UNLOCK_READ = ENV.get('PAITON_FN_R8_DISK_UNLOCK_READ', '1') == '1'   # 命中读盘的 I/O 段放开 CORE.lock
# 12-07 压测修（读回与写盘争盘 → 唤醒 3–18 s）：
DISK_KEEP_AFTER_READ = ENV.get('PAITON_FN_R8_DISK_KEEP_AFTER_READ', '1') == '1'   # 读回后盘文件留作副本（再淘汰不用重写）
DISK_PREWRITE_PRESS_LO = float(ENV.get('PAITON_FN_R8_DISK_PREWRITE_PRESS_LO', '0.25') or 0)  # pinned 余量 ≤ 此比例 → 立即预写
DISK_PREWRITE_PRESS_HI = float(ENV.get('PAITON_FN_R8_DISK_PREWRITE_PRESS_HI', '0.5') or 0)   # ≥ 此比例 → 等满延迟；中间线性
DISK_PAUSE_MAX_S = float(ENV.get('PAITON_FN_R8_DISK_PAUSE_MAX_S', '60') or 60)   # 让路最长等待（防异常死等）
DISK_FAIL_BACKOFF_S = float(ENV.get('PAITON_FN_R8_DISK_FAIL_BACKOFF_S', '120') or 0)
# 12-07 用户（§77）：会话在过去 DISK_RECENT_S（15 分钟）内被调用 ≥ DISK_RECENT_N（2）次才预写；不够的不预写，
# 淘汰时没有盘副本就直接丢弃（之后冷算），不当场同步写。调用 = 请求（按请求号去重）；续聊/重生成命中旧会话时，
# 新停车的会话继承被命中会话的调用记录。窗口或次数设为 0 = 关（回到 12-07 前的行为：都预写、淘汰时同步写）。
DISK_RECENT_S = float(ENV.get('PAITON_FN_R8_DISK_RECENT_S', '900') or 0)
DISK_RECENT_N = int(ENV.get('PAITON_FN_R8_DISK_RECENT_N', '2') or 0)
# §80：够次数的会话"答完静置 SETTLE_S 秒没被续写"就写盘（利用人打字的空当；代理工具循环 0–2 s 内就续写、会话马上被
# 消费，写了也作废——真实日志 80 次命中里 71 次 <5 s）。只在次数规则开启时生效；0 = 答完立即写。
DISK_SETTLE_S = float(ENV.get('PAITON_FN_R8_DISK_SETTLE_S', '5') or 0)
# §80：淘汰时会话还没有盘副本 → 0（默认）直接丢弃（之后冷算），不当场同步写（避免读写同时抢盘）；1 = 旧行为同步写。
DISK_SYNC_W = ENV.get('PAITON_FN_R8_DISK_SYNC_W', '0') == '1'


def _recent_on():
    return DISK_RECENT_S > 0 and DISK_RECENT_N > 0


def _calls_add(lst, rid, now):
    """调用记录 [(时刻, 请求号)]：同一请求只记一次；顺手丢掉窗口外的。"""
    lst = [x for x in (lst or ()) if DISK_RECENT_S <= 0 or now - x[0] <= DISK_RECENT_S]
    if not any(r == rid for _t, r in lst):
        lst.append((now, rid))
    return lst


def _calls_n(sess, now):
    return sum(1 for t, _r in (getattr(sess, 't_calls', None) or ()) if now - t <= DISK_RECENT_S)
GIB = float(2 ** 30)
NVME_TRANSIT_BYTES = int(2 * 1.45 * GIB)      # 计划没有时（旧路径）的过路缓冲默认值
# C3 首轮开销：只读诊断计数（不参与行为）。证明"不停车的请求 0 次哈希 / 0 次会话扫描"。
STAT = {'hash': 0, 'match': 0, 'scan_sess': 0, 'scan_shared': 0}

# R14 MB1/V C 的统一主机内存预算模块（VM 只读挂到 dist-packages）。**在模块导入时**导入，
# 让它在读权重之前做一次 snapshot()（MB1 自己缓存到 vstra_budget.SNAP），R8Core 初始化时
# 再用这份早期快照算 S；这样平板不再看"权重装完、页缓存塞满"之后的 MemAvailable。
try:
    import vstra_budget as _VBUDGET
    _VBUDGET_ERR = None
except Exception as _e:                                              # noqa: BLE001
    _VBUDGET = None
    _VBUDGET_ERR = repr(_e)


# ==== R15_R8_BEGIN（docs/R15-实施计划_20261204.md I4/I5）====
_R15R8 = {'tried': False, 'vb': None, 'plan': None}
R15_SLAB_MIN = int(float(ENV.get('PAITON_FN_R15_SLAB_MIN_GB', '2') or 2) * 2 ** 30)   # 守护收缩下限 S_min


def _r15_vb():
    """R15 模式：本进程是引擎且统一分配器已按计划完成预留 → vstra_boot 模块；否则 None（原行为）。

    导入时（每个 Python 进程都会导入 r8）必须先判"引擎进程 + MULTI"再碰 vstra_boot：
    非引擎进程或计划文件不存在时安静返回，不打 `!!!`（规划器进程会走到这里）。"""
    if not _R15R8['tried']:
        _R15R8['tried'] = True
        if ENV.get('PAITON_FN_BUDGET_DISABLE', '0') == '1' or not MULTI:
            return None
        if not _is_engine_proc():
            return None
        pp = ENV.get('PAITON_FN_VSTRA_PLAN', '/dev/shm/vstra_plan.json')
        if not pp or not os.path.isfile(pp):
            return None
        try:
            import vstra_boot
        except Exception as e:                                  # noqa: BLE001
            _log('!!! VSTRA R8 vstra_boot 不可用（%r）→ 原行为' % (e,))
            return None
        try:
            if vstra_boot.role() == 'engine' and vstra_boot.arena() is not None:
                _R15R8['vb'] = vstra_boot
                _R15R8['plan'] = vstra_boot.plan_read('r8', log=_log)
                _r15_apply_geoback(_R15R8['plan'])      # 计划降级到 GEOBACK=0 时按 0 跑
        except Exception as e:                                  # noqa: BLE001
            _log('!!! VSTRA R8 vstra_boot 异常（%r）→ 原行为' % (e,))
    return _R15R8['vb']


def _r15_seg32(plan, use_gib=None):
    """R15 每段 32K 字节：从计划 seg32k（字节）换算 GiB。返回 (计划 GiB, r8 使用 GiB)。

    计划缺失/非法 → (0.0, 0.0)：调用方必须按计划拒绝 C3 主机层，不自己猜 1.35。
    use_gib 只给自测模拟“r8 实际值 ≠ 计划值”用；生产不传，两者同源。
    """
    try:
        b = int((plan or {}).get('seg32k') or 0)
    except (TypeError, ValueError):
        b = 0
    g = (b / GIB) if b > 0 else 0.0
    return g, (g if use_gib is None else float(use_gib))


def _r15_seg32_line(pin_gb, plan, use_gib=None):
    """R15 启动行的可停车段数：段数 = floor(给 / 计划每段字节)，计划值与 r8 值不等时 bang。

    返回 (段数, 文本, bang)。非 R15 不走这里（逐位原行为）。
    """
    pg, ug = _r15_seg32(plan, use_gib=use_gib)
    segs = max(0, int(pin_gb / max(0.01, ug))) if ug > 0 else 0
    bang = pg <= 0 or abs(pg - ug) > 0.001
    return segs, '可停车段数=%d（每段 计划=%.2f GiB r8=%.2f GiB）' % (segs, pg, ug), bang


def _r15_nvme_plan(plan):
    """r8 读到的 NVMe 计划（设计 §4.3）：mode/bytes/disk/dir；没有计划 → None（旧路径）。"""
    if not plan:
        return None
    it = plan.get('items') or {}
    nv = it.get('nvme') or {}
    c3 = it.get('c3') or {}
    return {'mode': nv.get('mode') or 'off', 'bytes': int(nv.get('bytes') or 0),
            'disk': int(nv.get('disk') or 0), 'dir': nv.get('dir'),
            'c3': c3.get('mode') or 'off'}


def _r15_nvme_allowed(plan):
    """NVMe 层依赖主机热层（设计 §4.3）：计划 nvme 开且 c3 平板开才允许。"""
    nv = _r15_nvme_plan(plan)
    return bool(nv and nv['mode'] != 'off' and nv['c3'] == 'host')


def _r15_new_ckpt_cap():
    """r8 每次停车新拍的私有检查点上限 = 3（auto + turn + uturn|tail|grid）。

    `ckpt_positions`（r8:1057-1170）的私有位置最多这三个；n>1 只打开 turn/third，
    增加不了个数。shared@/msg@ 登记进共享表（r8:_register_shared），不算私有。
    MULTI=1 时全部位置再截到 6（r8:4093），仍高于 3。请求级 r8_ckpts 覆盖（1..8）
    也抬不高私有数。"""
    return 3


def _r15_ckpt_cap():
    """r8 实际每会话私有检查点上限（与规划器 ckpt_cap 同口径）。

    GEOBACK=1：`_ladder_merge` 裁到总数 ≤ GEOM_MAX（且不小于新拍上限）。
    GEOBACK=0：新拍 3 + `_keep_pick` 继承 ≤ RESEND_KEEP_MAX（RESEND_KEEP=0 时不继承）。
    """
    if GEOBACK:
        return max(_r15_new_ckpt_cap(), GEOM_MAX)
    keep = RESEND_KEEP_MAX if RESEND_KEEP else 0
    return _r15_new_ckpt_cap() + keep


def _r15_apply_geoback(plan):
    """计划驱动 GEOBACK：计划降级到 0 时，即使 env GEOBACK=1 也按 0 跑。返回计划值或 None。"""
    if not isinstance(plan, dict) or 'geoback' not in plan:
        return None
    try:
        want = bool(int(plan.get('geoback')))
    except (TypeError, ValueError):
        return None
    global GEOBACK
    if want != GEOBACK:
        GEOBACK = want
    return want


def _r15_ladder_actual():
    """r8 实际梯形深度：GEOBACK 开 = 6，关 = 3（GEOBACK 已按计划生效）。"""
    return 6 if GEOBACK else 3


def _r15_ladder_line(plan):
    """启动行：计划 ladder/geoback/ckpt_cap 与 r8 实际值（必须相等）。返回 (文本, bang)。

    计划与 env 的 GEOBACK 不同且计划不是"降级结果"→ bang；ckpt_cap 不同 → bang。
    """
    p = plan or {}
    pn = int(p.get('ladder') or 0)
    an = _r15_ladder_actual()
    bang = pn > 0 and pn != an
    env_gb = ENV.get('PAITON_FN_R8_GEOBACK', '0') == '1'
    plan_gb = bool(p.get('geoback')) if 'geoback' in p else env_gb
    degraded = any(d.get('feature') == 'ladder' for d in (p.get('degrade') or ()))
    if 'geoback' in p and plan_gb != env_gb and not (degraded and not plan_gb):
        bang = True
    cap_r8 = _r15_ckpt_cap()
    cap_plan = p.get('ckpt_cap')
    if cap_plan is not None and int(cap_plan) != cap_r8:
        bang = True
    txt = ('ladder 计划=%d 实际=%d geoback 计划=%s env=%d ckpt_cap 计划=%s r8=%d 每段=%s'
           % (pn, an, ('%d' % int(plan_gb)) if 'geoback' in p else '-',
              int(env_gb), cap_plan if cap_plan is not None else '-', cap_r8, p.get('seg32k', '?')))
    return txt, bang


def _r15_fit_at(off, nb, n, blk):
    """区间 [off, off+nb) 里放 n 字节且不跨 blk 边界的最小起点；放不下 None。blk=0 不限制。"""
    if n > nb:
        return None
    if not blk:
        return off
    if n > blk:
        return None
    p = off
    if p // blk != (p + n - 1) // blk:
        p = (p // blk + 1) * blk
    return p if p + n <= off + nb else None
# ==== R15_R8_END ====


def meminfo():
    """主机内存：返回 (MemTotal MiB, MemAvailable MiB)；读不到就 (None, None)。启动日志必须带上 MemAvailable。"""
    tot = avail = None
    try:
        with open('/proc/meminfo') as f:
            for ln in f:
                if ln.startswith('MemTotal:'):
                    tot = int(ln.split()[1]) // 1024
                elif ln.startswith('MemAvailable:'):
                    avail = int(ln.split()[1]) // 1024
    except OSError:
        pass
    return tot, avail


# ---------------------------------------------------------------- R14 rt5：统一主机预算 / 平板 v2
def _budget_mod(vb=None):
    """当前使用的 vstra_budget 模块（自测可把 R8._VBUDGET 换成假模块）。"""
    return _VBUDGET if vb is None else vb


def budget_plan(vb=None, pool_gib=None, vision=None, snap=None):
    """调 MB1 的 plan()。模块缺失/调用失败 → None（调用方退回 rt4 行为并打 !!!）。"""
    mod = _budget_mod(vb)
    if mod is None:
        return None
    pool = BUDGET_POOL_GB if pool_gib is None else float(pool_gib)
    vis = VIT_HOST if vision is None else bool(vision)
    try:
        return mod.plan(pool_gib=pool, engine_other_gib=8.5, vision=vis, mm_cache_gib=0.25,
                        nvme_pass_gib=(0.0 if not DISK_ON else float(
                            ENV.get('PAITON_FN_BUDGET_NVME_GB', '0') or 0)),
                        c3_extra_gib=0.5, c3_cap_gib=8.0, snap=snap)
    except Exception as e:                                          # noqa: BLE001
        _log('!!! vstra_budget.plan() 失败：%r → 主机热层退回原行为' % (e,))
        return None


def resolve_host_budget(env=None, vb=None):
    """决定 pinned/pageable（GiB）。返回 (pin, page, info)。

    R14 §19 第 4 条：`PAITON_FN_R8_HOST_PIN_GB` 默认 auto → S = plan()['c3_slab_gib']；
    显式数字只当上限；`HOST_PAGE_GB` 默认 0；模块缺失时退回 rt4 的 4+4 行为并打 !!!。
    info: req（要求）/pin/page/delta（差）/basis（依据，不含外层 BUDGET{}）/fallback/plan。
    """
    e = ENV if env is None else env
    if vb is None and _r15_vb() is not None:                        # R15：只读计划，不自己算
        p = _R15R8['plan'] or {}
        c3 = (p.get('items') or {}).get('c3') or {}
        pin = float(c3.get('bytes') or 0) / GIB if c3.get('mode') == 'host' else 0.0
        _pg, _ug = _r15_seg32(p)
        if pin > 0 and _pg <= 0:
            _log('!!! VSTRA R8 计划缺 seg32k（每段 32K 字节）→ 按计划拒绝 C3 主机层（不自己猜）')
            pin = 0.0
        page = float(e.get('PAITON_FN_R8_HOST_PAGE_GB') or 0) if 'PAITON_FN_R8_HOST_PAGE_GB' in e else 0.0
        return pin, page, {'req': pin, 'pin': pin, 'page': page, 'delta': 0.0, 'fallback': False,
                           'basis': 'R15 plan digest=%s c3=%s segs32k=%s' % (
                               p.get('digest'), c3.get('mode'), c3.get('segs32k')),
                           'plan': {'c3_slab_gib': pin, 'F_judge': (p.get('F') or {}).get('judge', 0) / GIB,
                                    'F_plan': (p.get('F') or {}).get('plan', 0) / GIB,
                                    'optional_total': float(p.get('optional_total') or 0) / GIB,
                                    'engine_other_gib': (p.get('engine') or {}).get('bytes', 0) / GIB,
                                    'vision_gib': ((p.get('items') or {}).get('vision') or {}).get('bytes', 0) / GIB,
                                    'nvme_gib': ((p.get('items') or {}).get('nvme') or {}).get('bytes', 0) / GIB,
                                    'notes': ['R15 计划文件'], 'fallbacks': []}}
    raw = (e.get('PAITON_FN_R8_HOST_PIN_GB', 'auto') or 'auto').strip()
    try:
        explicit = None if raw.lower() in ('auto', '') else float(raw)
    except ValueError:
        explicit = None
    pool_e = float(e.get('PAITON_FN_BUDGET_POOL_GB', BUDGET_POOL_GB) or BUDGET_POOL_GB)
    vis_e = e.get('PAITON_FN_VIT_HOST', '0') == '1'
    plan = budget_plan(vb=vb, pool_gib=pool_e, vision=vis_e)
    fallback = plan is None
    if fallback:
        req = 4.0 if explicit is None else explicit          # rt4 默认 PIN=4
        pin = req
        basis = 'FALLBACK vstra_budget=%s' % (_VBUDGET_ERR if vb is None else 'test-none')
    else:
        s = float(plan.get('c3_slab_gib') or 0.0)
        req = s if explicit is None else explicit
        pin = s if explicit is None else min(s, explicit)
        basis = ('pool=%.2f c3_slab=%.2f engine_other=8.5 vision=%s F=%s optional=%s fallbacks=%s' % (
            pool_e, s, vis_e, plan.get('F_judge', '?'), plan.get('optional_total', '?'),
            ','.join(plan.get('fallbacks') or ()) or '无'))
    # pageable：显式设了就用；模块可用时默认 0，模块缺失时退回 rt4 的默认 4。
    if 'PAITON_FN_R8_HOST_PAGE_GB' in e:
        page = float(e.get('PAITON_FN_R8_HOST_PAGE_GB') or 0)
    else:
        page = 4.0 if fallback else 0.0
    return pin, page, {'req': req, 'pin': pin, 'page': page,
                       'delta': max(0.0, req - pin), 'basis': basis,
                       'fallback': fallback, 'plan': plan}


def _node_avail_gib(nd):
    """从 MB1 快照的节点字典里取可用 GiB（容忍几种键名；file 页要扣掉 Shmem）。"""
    for k in ('avail_gib', 'avail_GiB', 'avail', 'available_gib'):
        v = nd.get(k)
        if isinstance(v, (int, float)):
            return float(v)
    if 'avail_bytes' in nd:
        try:
            return float(nd['avail_bytes']) / GIB
        except (TypeError, ValueError):
            pass
    if 'free_gib' in nd:
        try:
            return (float(nd.get('free_gib') or 0) + float(nd.get('file_gib') or 0)
                    - float(nd.get('shmem_gib') or 0))
        except (TypeError, ValueError):
            pass
    return 0.0


def _snap_nodes(snap):
    """快照里允许使用的内存节点 [(node_id, avail_gib), ...]（单节点/探测失败时可能空）。"""
    if not isinstance(snap, dict):
        return []
    raw = snap.get('nodes') or snap.get('node') or []
    if isinstance(raw, dict):
        items = []
        for i, (k, v) in enumerate(raw.items()):
            try:
                idx = int(k)
            except (TypeError, ValueError):
                idx = i
            items.append((idx, v))
        items.sort()
    else:
        items = list(enumerate(raw))
    allowed = snap.get('allowed_nodes') or snap.get('allowed')
    out = []
    for i, nd in items:
        if not isinstance(nd, dict) or nd.get('allowed') is False:
            continue
        if isinstance(allowed, (list, tuple, set)) and i not in allowed:
            continue
        out.append((int(i), _node_avail_gib(nd)))
    return out


def _service_node(vb=None, snap=None):
    """服务节点 = vstra_budget.node_plan(...) 的 'service_node'（MB1 v2）；没有该键时取
    规划后 remain_gib 最大的节点。少于 2 个可用节点 / 探测失败 / 模块缺失 → None（不绑）。

    R14 rt6c（Fable 3 §2.4）：平板、视觉塔、锁页暂存等只给显卡 DMA 用的块放服务节点；
    冷池/转码缓冲放计算节点（target_node）。不能用早期快照的 avail 最大节点（那正是 node0）。
    """
    mod = _budget_mod(vb)
    if mod is None:
        return None, 'no-budget'
    s = snap if snap is not None else getattr(mod, 'SNAP', None)
    if isinstance(s, dict):
        for k in ('service_node', 'slab_node'):
            v = s.get(k)
            try:
                iv = int(v)
            except (TypeError, ValueError):
                iv = -1
            if iv >= 0:
                return iv, 'snap.%s' % k
    layers = max(1, int(round(BUDGET_POOL_GB / max(0.05, BUDGET_LAYER_GB))))
    try:
        np = mod.node_plan(pool_layers=layers, layer_gib=BUDGET_LAYER_GB,
                           xcode_gib=BUDGET_XCODE_GB, snap=s)
    except TypeError:
        try:
            np = mod.node_plan(layers, BUDGET_LAYER_GB, BUDGET_XCODE_GB, snap=s)
        except Exception as e:                                      # noqa: BLE001
            _log('!!! vstra_budget.node_plan() 失败：%r → 主机热层不绑节点' % (e,))
            return None, 'node_plan-error'
    except Exception as e:                                          # noqa: BLE001
        _log('!!! vstra_budget.node_plan() 失败：%r → 主机热层不绑节点' % (e,))
        return None, 'node_plan-error'
    if not isinstance(np, dict) or np.get('single') or not np.get('nodes'):
        why = (np or {}).get('reason') if isinstance(np, dict) else 'no-dict'
        return None, 'single-or-unknown(%s)' % (why,)
    if 'service_node' in np:
        v = np.get('service_node')
        if isinstance(v, int) and v >= 0:
            return v, 'node_plan service_node%d' % v
        return None, 'node_plan service_node=%r' % (v,)
    best = None
    for n, nd in np['nodes'].items():
        if not isinstance(nd, dict):
            continue
        try:
            rem = float(nd.get('remain_gib') or 0.0)
        except (TypeError, ValueError):
            rem = 0.0
        try:
            idx = int(n)
        except (TypeError, ValueError):
            continue
        if best is None or rem > best[1] + 1e-9 or (abs(rem - best[1]) <= 1e-9 and idx < best[0]):
            best = (idx, rem)
    if best is None:
        return None, 'no-nodes'
    return best[0], 'node_plan remain node%d %.1fGiB' % (best[0], best[1])


def budget_slab_node(vb=None, snap=None):
    """平板放置节点：服务节点（vstra_budget v2 的 service_node；回退=规划后余量最大）。"""
    return _service_node(vb=vb, snap=snap)


def budget_headroom_node(vb=None, snap=None):
    """主机热层锁页缓冲的放置节点：与平板同一服务节点（Fable 3 §2.4）。"""
    return _service_node(vb=vb, snap=snap)


_MBINDW = {'n': 0}


def _mbind_warn(msg):
    """mbind 失败打 !!!（每个进程只打第一条，避免逐缓冲刷错误行；计数仍累计）。"""
    _MBINDW['n'] += 1
    if _MBINDW['n'] == 1:
        _log('!!! %s' % (msg,))


def _mbind_preferred(addr, nbytes, node):
    """给还没触碰的匿名映射设 MPOL_PREFERRED（软绑定；失败打 !!!，页照常可用）。

    R14 rt6c（Fable 3 §1.2）：libnuma 只导出 `mbind`，没有 `numa_mbind`；用 `mbind`，
    失败/符号缺失不再静默吞掉。"""
    try:
        import ctypes
        lib = ctypes.CDLL('libnuma.so.1', use_errno=True)
        fn = getattr(lib, 'mbind', None)
        if fn is None:
            _mbind_warn('C3 mbind：libnuma 没有 mbind 符号 → 平板/热层不绑节点（node%d，%d 字节）' % (
                int(node), int(nbytes)))
            return False
        mask = (ctypes.c_ulong * 16)()
        mask[int(node) // 64] |= 1 << (int(node) % 64)
        ctypes.set_errno(0)
        rc = fn(ctypes.c_void_p(int(addr)), ctypes.c_ulong(int(nbytes)),
                ctypes.c_int(1), mask, ctypes.c_ulong(1024), ctypes.c_uint(0))
        if rc != 0:
            _mbind_warn('C3 mbind 失败（node%d，%d 字节，errno=%d）→ 不绑，页照常可用' % (
                int(node), int(nbytes), ctypes.get_errno()))
            return False
        return True
    except Exception as e:                                          # noqa: BLE001
        _mbind_warn('C3 mbind 异常（node%d，%d 字节）：%r → 不绑' % (
            int(node), int(nbytes), e))
        return False


_HREG = {'fn': None, 'label': None, 'lib': None}


def _host_register(addr, nbytes):
    """把 mmap 的内存注册成锁页（ROCm: hipHostRegister；CUDA: cudaHostRegister）。返回 (ok, 说明)。"""
    import ctypes
    import ctypes.util
    if _HREG['fn'] is None:
        _cands = [None]                     # 先试已加载的全局符号（与 torch 用同一个 HIP runtime）
        for _base in ('amdhip64', 'cudart', 'hip'):
            _fl = ctypes.util.find_library(_base)
            if _fl:
                _cands.append(_fl)
        _cands += ['libamdhip64.so', 'libamdhip64.so.7', 'libamdhip64.so.6', 'libamdhip64.so.5',
                   'libcudart.so', 'libcudart.so.13', 'libcudart.so.12', 'libcudart.so.11']
        for cand in _cands:
            try:
                lib = ctypes.CDLL(cand)
            except Exception:                                      # noqa: BLE001
                continue
            for sym, label in (('hipHostRegister', 'hip'), ('cudaHostRegister', 'cuda')):
                try:
                    fn = getattr(lib, sym)
                except AttributeError:
                    continue
                _HREG.update(fn=fn, label=label, lib=lib)
                break
            if _HREG['fn'] is not None:
                break
    if _HREG['fn'] is None:
        return False, 'no-hip/cuda-runtime'
    try:
        rc = _HREG['fn'](ctypes.c_void_p(int(addr)), ctypes.c_size_t(int(nbytes)), ctypes.c_uint(0))
    except Exception as e:                                          # noqa: BLE001
        return False, repr(e)
    return int(rc) == 0, _HREG['label']


_SLAB_KEEP = {}      # data_ptr -> (mmap, tensor)：防止 mmap 被回收


def _slab_reserve(nbytes, node=None):
    """平板的第一阶段（读权重前）：mmap(MAP_SHARED|MAP_ANONYMOUS) + MADV_DONTFORK
    + [MPOL_PREFERRED] + 触碰页。**不导入 torch、不注册 hip**（注册推迟到引擎初始化）。
    返回 dict 或 (None, 原因)。"""
    try:
        import mmap as _mmap
        import ctypes
        n = int(nbytes)
        t0 = time.perf_counter()
        m = _mmap.mmap(-1, n)                       # Python: MAP_SHARED | MAP_ANONYMOUS
        try:
            m.madvise(_mmap.MADV_DONTFORK)          # fork 时不让子进程继承（驱动停队列风险）
            dontfork = True
        except Exception:                                          # noqa: BLE001
            dontfork = False
        addr = ctypes.addressof(ctypes.c_char.from_buffer(m))
        t1 = time.perf_counter()
        bound = None
        if node is not None:
            if _mbind_preferred(addr, n, node):
                bound = int(node)
        t2 = time.perf_counter()
        ctypes.memset(ctypes.c_void_p(addr), 0, n)  # 触碰页（读权重前落地）
        t3 = time.perf_counter()
        return {'mmap': m, 'addr': addr, 'cap': n, 'node': bound, 'dontfork': dontfork,
                't_mmap': t1 - t0, 't_mbind': t2 - t1, 't_touch': t3 - t2}
    except Exception as e:                                          # noqa: BLE001
        return None, repr(e)


def _slab_finish(early):
    """平板的第二阶段（引擎初始化）：hipHostRegister + torch.frombuffer。返回 (tensor, info)。"""
    try:
        import ctypes
        import torch
        n = int(early['cap'])
        addr = int(early['addr'])
        t0 = time.perf_counter()
        ok, api = _host_register(addr, n)
        if not ok:
            return None, 'host-register(%s)' % api
        t1 = time.perf_counter()
        flat = torch.frombuffer(early['mmap'], dtype=torch.uint8, count=n)
        _SLAB_KEEP[int(flat.data_ptr())] = (early['mmap'], flat)
        info = {'api': api, 'node': early.get('node'), 'dontfork': early.get('dontfork'),
                't_mmap': early.get('t_mmap', 0.0), 't_mbind': early.get('t_mbind', 0.0),
                't_touch': early.get('t_touch', 0.0), 't_reg': t1 - t0}
        return flat, info
    except Exception as e:                                          # noqa: BLE001
        return None, repr(e)


def _slab_mmap_alloc(nbytes, node=None):
    """精确字节的 pinned 平板（rt5 兼容入口）：reserve + finish 两步合并。"""
    early = _slab_reserve(nbytes, node)
    if not isinstance(early, dict):
        return None, early
    flat, info = _slab_finish(early)
    if flat is None:
        try:
            early['mmap'].close()
        except Exception:                                          # noqa: BLE001
            pass
        return None, info
    info['mode'] = 'mmap'
    return flat, info


_EARLY = {'slab': None, 'tried': False, 'why': ''}


def _is_engine_proc():
    """只让引擎进程做早期预留（.pth 在每个 Python 进程都会导入本模块）。

    vLLM 的 EngineCore 是独立进程；按 cmdline 识别（spawn_main / EngineCore / engine.core）。
    识别不到时不在本进程预留（R8Core 初始化时仍会正常分配），避免 API/tokenizer 进程各占一块。
    可用 PAITON_FN_R8_SLAB_EARLY_FORCE=1 强制，或用 PAITON_FN_R8_SLAB_EARLY_PROC=<子串> 指定。
    """
    if ENV.get('PAITON_FN_R8_SLAB_EARLY_FORCE', '0') == '1':
        return True
    want = (ENV.get('PAITON_FN_R8_SLAB_EARLY_PROC', '') or '').strip()
    try:
        with open('/proc/self/cmdline', 'rb') as f:
            cmd = f.read().replace(b'\0', b' ').decode('utf-8', 'replace')
    except OSError:
        return False
    if want and want in cmd:
        return True
    return any(k in cmd for k in ('spawn_main', 'EngineCore', 'engine_core', 'engine.core',
                                  'multiprocessing.spawn', 'VLLM::'))


def early_slab_reserve():
    """R14 rt6c（Fable 3 §1.2）：读权重前 mmap+绑节点+触碰平板；注册推迟到 R8Core 初始化。
    只在引擎进程、MULTI=1、SLAB_V2、POOL_PREALLOC 时执行。幂等（只试一次）。"""
    if _EARLY['tried']:
        return _EARLY['slab']
    _EARLY['tried'] = True
    if not (MULTI and POOL_PREALLOC and SLAB_V2 and SLAB_EARLY):
        _EARLY['why'] = 'off(MULTI/POOL_PREALLOC/SLAB_V2/SLAB_EARLY)'
        return None
    if ENV.get('PAITON_FN_R8_PARK', '0') != '1' and ENV.get('PAITON_FN_R8_SLAB_EARLY_FORCE', '0') != '1':
        _EARLY['why'] = 'off(PARK!=1)'
        return None
    if not _is_engine_proc():
        _EARLY['why'] = 'non-engine proc'
        return None
    if _r15_vb() is not None:
        _EARLY['why'] = 'R15（统一分配器已预留；平板迟分配）'
        return None
    pin_gb, _page_gb, binf = resolve_host_budget()
    if HOST_GB > 0:
        pin_gb = min(pin_gb, HOST_GB)
    cap = int(pin_gb * GIB)
    if cap <= 0:
        _EARLY['why'] = 'pin<=0'
        return None
    node, why = budget_slab_node()
    early = _slab_reserve(cap, node)
    if not isinstance(early, dict):
        _EARLY['why'] = 'reserve: %s' % (early,)
        _log('!!! C3 平板早期预留失败（%d 字节 %.2f GiB，%s）→ R8Core 初始化时再试' % (
            cap, cap / GIB, early))
        return None
    early.update({'why': why, 'budget': binf, 'node_why': why, 'pid': os.getpid()})
    _EARLY['slab'] = early
    _EARLY['why'] = 'ok'
    _log('C3 平板早期预留 字节=%d（%.2f GiB）mmap=%.1fms 绑节点=%s 触碰页=%.1fms'
         '（读权重前，pid=%d；hipHostRegister 推迟到引擎初始化；依据=%s）' % (
             cap, cap / GIB, early['t_mmap'] * 1000.0,
             early['node'] if early['node'] is not None else '不绑',
             early['t_touch'] * 1000.0, os.getpid(), why))
    return early


def _discard_early(why):
    e = _EARLY.get('slab')
    if not e:
        return
    try:
        e['mmap'].close()
    except Exception:                                              # noqa: BLE001
        pass
    _EARLY['slab'] = None
    _log('C3 平板早期预留丢弃（%s；%d 字节）→ R8Core 重新分配' % (why, int(e.get('cap') or 0)))


def prefix_key(tokens, K, h=SHARED_HASH, mm=()):
    """共享前缀索引键 = blake2b(tokens[K-h:K] + K [+ K 之前的图片签名])。只做索引，不做裁决（命中后必须逐 token 比较）。
    0.8.7 A：mm = 请求的图片签名 mmsig（见 _mmsig）。只并入 offset < K 的图，**带 offset 与 length**——
    同文字不同图的两个锚点必须是两个不同的键（否则后登记的会被当成"同一前缀"只加 refs，A 图的状态被 B 图复用）；
    同一张图出现在不同位置也是不同前缀（与 vLLM kv_cache_utils._gen_mm_extra_hash_keys 同规则）。
    mm 为空（纯文本，或图全在 K 之后）时哈希输入与改前逐字节相同 → 纯文本键不变。"""
    import hashlib
    import struct
    STAT['hash'] += 1
    seg = [int(x) for x in tokens[max(0, K - h):K]]
    hh = hashlib.blake2b(digest_size=16)
    if seg:
        hh.update(struct.pack('<%dq' % len(seg), *seg))
    hh.update(b'|%d' % int(K))
    if mm:
        for ident, off, ln in mm:
            if off < K:
                hh.update(('|mm|%s|%d|%d' % (ident, int(off), int(ln))).encode('utf-8', 'surrogatepass'))
    return hh.hexdigest()


# ---------------------------------------------------------------- 0.8.7 A：图片内容签名（mmsig）
# 签名 = tuple((identifier, offset, length), …) 按 offset 排序；identifier 是 vLLM 的图片内容哈希（带 LoRA 前缀），
# offset/length = 占位词元在提示词里的区间（PlaceholderRange）。纯文本请求 = ()。
# 规则（任何"在位置 K 命中"的判断）：
#   1) 只比 K 之前的图：mm_before(新, K) == mm_before(记录, K)，再走原来的逐 token / 检查点逻辑（逐 token 比较保留）；
#   2) 跨图边界：K 落在某张图的占位区间内部（offset < K < offset+length）→ 这个候选不能用。
#      理由：从 K 续算 = 新请求从半张图开始 prefill，识图插件（主机视觉塔 / mm_ids）要处理"前半张已在 KV 里、
#      后半张要算"的切片，这条路径从没验证过；而且 K 前的状态只含半张图，不能和"整张图在 K 前"的记录互换。
#      所以宁可退到更早且合法的检查点（没有就 miss）；建计划时也不在图内部切刀/拍检查点（_maybe_plan）。
MM_BYPASS = ENV.get('PAITON_FN_R8_MM_BYPASS', '0') == '1'      # 1 = 回到 0.8.6：带图请求整体旁路 r8


def _mmsig(req):
    """请求的图片签名。纯文本 → ()（只一次 getattr）；字段取不到 → None（调用方让本请求整体旁路，绝不猜）。"""
    mf = getattr(req, 'mm_features', None)
    if not mf:
        return ()
    try:
        out = []
        for f in mf:
            ident = getattr(f, 'identifier', None)
            pos = getattr(f, 'mm_position', None)
            if ident is None or pos is None:
                return None
            out.append((str(ident), int(pos.offset), int(pos.length)))
        out.sort(key=lambda x: (x[1], x[2], x[0]))
        return tuple(out)
    except Exception:                                                   # noqa: BLE001
        return None


def mm_before(sig, K):
    """签名里 offset < K 的那些图（K 处命中只看它们）。"""
    if not sig:
        return ()
    return tuple(x for x in sig if x[1] < K)


def mm_inside(sig, K):
    """K 是否落在某张图的占位区间内部（offset < K < offset+length）。"""
    for _i, off, ln in (sig or ()):
        if off < K < off + ln:
            return True
    return False


def mm_check(new, rec, K):
    """在 K 处用记录 rec 续算新请求 new 是否允许：None = 可以；'sig' = K 前的图不同；'span' = K 在图内部。"""
    if not new and not rec:
        return None
    if mm_before(new, K) != mm_before(rec, K):
        return 'sig'
    if mm_inside(new, K) or mm_inside(rec, K):
        return 'span'
    return None


def _mm_json(sig):
    """盘头里的签名 → tuple（旧格式没有该字段 → ()，见 _disk_read 的结论）。"""
    try:
        return tuple((str(a), int(b), int(c)) for a, b, c in (sig or ()))
    except (TypeError, ValueError):
        return None


def _bid(b):
    """块对象 → 张量下标。真实 vLLM 的 KVCacheBlock 不能直接当 index（r11w3b IndexError）；
    自测里传 int，原样返回。所有拿块当下标的地方都必须过这里。"""
    return getattr(b, 'block_id', b)


def stop_ids(req):
    """本请求的停止 token 集合（条件快照用）：sampling_params.all_stop_token_ids ∪ stop_token_ids ∪ eos（ignore_eos 时不加 eos）。"""
    sp = getattr(req, 'sampling_params', None)
    out = set()
    for k in ('all_stop_token_ids', 'stop_token_ids'):
        v = getattr(sp, k, None) if sp is not None else None
        if v:
            out |= {int(x) for x in v}
    e = getattr(req, 'eos_token_id', None)
    if e is not None and not getattr(sp, 'ignore_eos', False):
        out.add(int(e))
    return tuple(sorted(out))[:COND_NS]


def force_window(n_out, max_tokens, spec):
    """max_tokens 停止：调度这一步时（n_out = 已出 + 在途占位）离上限不到 2 步（每步最多 1+spec 个）→ 本步开头无条件拍。"""
    return max_tokens is not None and max_tokens - n_out <= 2 * (1 + max(0, spec))

FINISH_OK = ('FINISHED_STOPPED', 'FINISHED_LENGTH_CAPPED')


def _gib_fmt(b):
    try:
        return '%.2f' % (float(b) / GIB)
    except (TypeError, ValueError):
        return '?'


def _log(*a):
    print('[r8]', *a, file=sys.stderr, flush=True)


def _tb(tag):
    """出异常时补打 traceback（默认开；PAITON_FN_R8_TB=0 关）。r11w4 的 KeyError 日志里没有 traceback，只能靠猜。"""
    if ENV.get('PAITON_FN_R8_TB', '1') != '1':
        return
    import traceback
    _log('!!! traceback（%s）：\n%s' % (tag, traceback.format_exc()))


def step_has_prefill_out(so, plen):
    """worker 侧：这一步的调度结果里是否有 prefill 行（新请求、续算或分块 prefill，非纯解码）。

    SchedulerOutput 里的 num_computed_tokens 是**本步开始前**的值（调度器在构造输出之后才
    调 _update_after_schedule 把它加上本步的 num_scheduled_tokens），所以：
      · 新请求 / 续算入场：num_computed_tokens（= 命中长度）< prompt 长度 → 本步含提示词；
      · 分块 prefill 的后续块：在 scheduled_cached_reqs 里，num_computed_tokens < 记过的 prompt 长度。
    纯解码行的 num_computed_tokens 已 >= prompt 长度，不判 prefill。
    plen：{req_id: prompt 长度}，由 worker 在处理 scheduled_new_reqs 时登记（续算/分块用）。
    """
    nst = getattr(so, 'num_scheduled_tokens', None) or {}
    if not nst:
        return False
    for nr in (getattr(so, 'scheduled_new_reqs', None) or ()):
        rid = getattr(nr, 'req_id', None)
        if rid is None:
            continue
        p = getattr(nr, 'prompt_token_ids', None) or ()
        try:
            nc = int(getattr(nr, 'num_computed_tokens', 0) or 0)
        except (TypeError, ValueError):
            nc = 0
        if rid in nst and (nc == 0 or (len(p) > 0 and nc < len(p))):
            return True
    cr = getattr(so, 'scheduled_cached_reqs', None)
    if cr is not None:
        for rid, nc in zip(getattr(cr, 'req_ids', ()) or (),
                           getattr(cr, 'num_computed_tokens', ()) or ()):
            pl = (plen or {}).get(rid)
            try:
                if pl and int(nc) < int(pl):
                    return True
            except (TypeError, ValueError):
                continue
    return False


def common_prefix(a, b):
    """两个 token 序列的公共前缀长度（numpy 加速；没有 numpy 时退回纯 Python）。"""
    n = min(len(a), len(b))
    if n == 0:
        return 0
    try:
        import numpy as np
        x = np.asarray(a[:n], dtype=np.int64)
        y = np.asarray(b[:n], dtype=np.int64)
        d = np.nonzero(x != y)[0]
        return int(d[0]) if d.size else n
    except ImportError:                                               # pragma: no cover
        for i in range(n):
            if a[i] != b[i]:
                return i
        return n


def ckpt_position(prompt, mode=CKPT_MODE, turn_token=TURN_TOKEN):
    """检查点位置 K（状态 = 算完 prompt[:K] 之后）。turn：最后一个 turn_token 的下标；end：len(prompt)。0 = 不打。"""
    P = len(prompt)
    if mode == 'auto':
        # R8 阶段 2：生成提示词以 "<think>\n" 结尾（thinking 开）→ 客户端回传时多半去掉 reasoning、在 P-1 处就分叉 → 打 turn；
        # 否则（thinking 关："<\/think>\n\n" 结尾，聊天模板回传时逐 token 相同）打 end，第一轮不多切一刀
        mode = 'turn' if P >= 2 and prompt[-2] == THINK_TOKEN and prompt[-1] == NL_TOKEN else 'end'
    if mode == 'end':
        return P
    for i in range(P - 1, 0, -1):
        if prompt[i] == turn_token:
            return i
    return 0


def _turn_indices(prompt, turn_token=TURN_TOKEN, n=2):
    out = []
    for i in range(len(prompt) - 1, 0, -1):
        if prompt[i] == turn_token:
            out.append(i)
            if len(out) >= n:
                break
    return out


def msg_anchor(prompt, turn_token=TURN_TOKEN):
    """消息边界锚点：chat 模板提示词的第二个 <|im_start|> 下标（system/工具定义消息的结束处）。

    与 C1 的 turn 同口径：状态覆盖到它之前的全部词元（含 system 消息的 <|im_end|> 和换行）。
    非 chat 模板（tokens[0] != <|im_start|>）直接返回 0，一个字节都不扫；找不到第二个也返回 0。
    Qwen3 模板必然把 system 放在第一条，所以第二个 <|im_start|> 就是 system 的结束。切错位置
    的后果只是命中率下降（续算点永远在公共前缀以内，_match_multi 要求 K <= common_prefix），
    不会错算（设计稿 §2.2 第 3 层）。"""
    n = len(prompt)
    if n < 2 or int(prompt[0]) != turn_token:
        return 0
    try:
        return int(prompt.index(turn_token, 1))
    except (ValueError, AttributeError):
        for i in range(1, n):
            if int(prompt[i]) == turn_token:
                return i
    return 0


def ladder_select(pos, interval=GEOM_I, cap=GEOM_MAX):
    """几何退避阶梯（复刻 Radiance core/mem/prefix.cpp:107-127 的 select，interval 固定成 I）。

    pos：升序去重的候选位置；返回要保留的子集（升序）。桶是绝对词元区间 [j*S,(j+1)*S)：
    每次进来重算都得到同一把梯子，不会越丢越靠尾巴（prefix.cpp 的意图）。
    与 Radiance 的两处有意差异（设计稿 §1.6）：候选稀疏（每轮 3 个 + 16K 步边界 + 消息边界），
    阶梯大小是 min(候选数, log2(tip/I)+2)，实测 5–7 个；显存里最近 3 个不进本函数（无条件保留）。"""
    import bisect
    pos = sorted({int(x) for x in pos if int(x) > 0})
    if not pos:
        return []
    tip = pos[-1]
    mark = [0] * len(pos)
    mark[-1] = 1                                   # tip（最深的一个）永远保留
    s = max(1, int(interval))
    while True:
        b = tip // s                               # tip 所在的 S 桶
        for j in (b - 1, b):                       # 本桶 + 前一个桶
            if j < 0:
                continue
            i = bisect.bisect_left(pos, j * s)
            if i < len(pos) and pos[i] < (j + 1) * s:
                mark[i] = 1                        # 桶里最浅的那个
        if b == 0:                                 # 更粗的尺度全在桶 0
            break
        s *= 2
    keep = [pos[i] for i, m in enumerate(mark) if m]
    if cap and len(keep) > cap:                    # cap 截断：保留最深的 cap 个
        keep = keep[-cap:]
    return keep


def _ckpt_free(K, start, P, nat, tail, allow=()):
    """R11 第 8 轮：这个位置打检查点是否"免切"（不额外产生 >64 行的 prefill 步）。
    允许：终点 P；自然步边界 start + j*nat；末尾 <= tail 行（切出来的尾巴走解码路径）。
    R14 B2-W4：allow 里的位置允许切一刀（只有消息边界锚点会传进来；其余位置规则一字不改）。
    背景：多切一个 >64 行的步 = 该步 48 层各搬一次 725 MiB 冷专家（~2.6 s），r11w6 pp16 的 +1.9 s 就是这么来的。"""
    if K <= start or K > P:
        return False
    if K in allow:
        return True
    if K == P:
        return True
    if nat and (K - start) % nat == 0:
        return True
    return (P - K) <= tail


def ckpt_positions(prompt, mode=CKPT_MODE, n=CKPTS, turn_token=TURN_TOKEN,
                   tail=CKPT_TAIL, grid=CKPT_GRID, min_k=CKPT_MIN, start=0,
                   nat=None, dropped=None, shared=0, msg=0, msg_keys=None, mmsig=()):
    """一个请求的检查点位置，按优先级从高到低（auto 在最前）。n=1 时只返回 auto（默认 = 单检查点）。
    n>=2 追加：最后一个 turn_token（助手头，resend 用）；第三位在“最后一轮用户消息 <= tail+16”时取
    用户轮起点 uturn（若 uturn 落在末尾 tail 行内），否则取末尾 tail 行处的 tail 检查点；最后一轮用户消息
    更长时取 P-tail 以下最近的 grid 整数倍（仅当它是自然步边界）。所有额外位置都要过 _ckpt_free()，
    不满足就丢弃（dropped 里记原因）。
    shared>0（仅 C3 MULTI=1）：再追加最多 shared 个跨会话共享锚点，位置只允许自然步边界 NAT_MAX 的倍数
    （或末尾 <=tail 行），绝不额外切刀；名字 `shared@K`。预算不够时共享锚点先被丢（优先级最低）。
    msg>0（R14 B2-W4 BOUNDARY=1）：在 system/工具定义消息结束处追加 `msg@K`。这是唯一允许切一刀的位置
    （_ckpt_free 的 allow）；同一前缀已经登记过共享锚点（msg_keys 命中）就不再切。"""
    nat = NAT_MAX if nat is None else nat
    P = len(prompt)
    out = []
    auto = ckpt_position(prompt, mode, turn_token)
    if auto and auto > start:
        out.append(('auto', auto))
    if n <= 1 and not shared and not msg:
        return out
    min_k = max(min_k, MIN_TOKENS // 2)
    turns = _turn_indices(prompt, turn_token, 2)
    aturn = turns[0] if turns else 0
    uturn = turns[1] if len(turns) > 1 else 0
    used = {auto}
    if n > 1 and aturn and aturn != auto and aturn > start and aturn >= min_k:
        if _ckpt_free(aturn, start, P, nat, tail):
            out.append(('turn', aturn))
            used.add(aturn)
        elif dropped is not None:
            dropped.append(('turn', aturn, 'turn-%d>tail' % (P - aturn)))
    third = None
    # 最后一轮用户消息的长度 ≈ aturn - uturn（含 <|im_end|>/换行，给 16 个 token 余量）；不能直接用 P-uturn，
    # 因为 P 还包含助手头。
    ulen = (aturn - uturn) if aturn else (P - uturn)
    if n > 1 and uturn and uturn > start and uturn >= min_k and 0 < ulen <= tail + 16 and uturn not in used:
        if _ckpt_free(uturn, start, P, nat, tail):
            third = ('uturn', uturn)
        else:
            k = P - tail                      # 末尾 tail 行：切出来的尾巴 <=64 行，走解码路径
            if k > start and k >= min_k and k < P and k not in used and k != auto:
                third = ('tail', k)
            elif dropped is not None:
                dropped.append(('uturn', uturn, 'uturn-%d>tail' % (P - uturn)))
    elif n > 1 and grid > 0:
        g = ((P - tail) // grid) * grid
        if g > start and g >= min_k and g < P - tail and g not in used:
            # grid 与 turn 相距 < tail 会多切一个很小的段；grid 让位
            if aturn and abs(aturn - g) < tail:
                if dropped is not None:
                    dropped.append(('grid', g, 'near-turn'))
            elif _ckpt_free(g, start, P, nat, tail):
                third = ('grid', g)
            elif dropped is not None:
                dropped.append(('grid', g, 'grid-not-natural'))
    if third:
        out.append(third)
    # R14 B2-W4：消息边界锚点（优先级 auto > turn > uturn/tail > msg > shared）。只对 chat 模板提示词、
    # 长度 >=MSG_MIN、且离末尾 >=MSG_TAILGAP 时切；这是唯一允许切一刀的位置。
    if msg and n > 1:
        mk = msg_anchor(prompt, turn_token)
        if mk > start and mk >= MSG_MIN and (P - mk) >= MSG_TAILGAP and mk not in used:
            mkey = prefix_key(prompt, mk, mm=mmsig) if msg_keys is not None else None   # 0.8.7 A：键含 K 前图签名
            if mkey is not None and mkey in msg_keys:
                if dropped is not None:
                    dropped.append(('msg', mk, 'already-shared'))
            else:
                out.append(('msg@%d' % mk, mk))
                used.add(mk)
    # C3：跨会话共享锚点。只取自然步边界（NAT_MAX 的倍数）；末尾 <=tail 行的位置也允许（_ckpt_free 的 b 规则）。
    # 共享锚点排在最后：预算不够时先丢它们，绝不挤掉 auto（风险表第 6 条）。
    # 首轮开销（2026-12-02）：r8_ckpts=1 的请求（PP16K 的单检查点对照）不加共享锚点——否则两边都多拍
    # 一份 state，「多检查点 vs 单检查点」的对照失效，而且白白多一次 ~119 MB 的检查点保存/下放。
    if shared and n >= SHARED_MIN_CKPTS:
        step = nat or NAT_MAX or grid or 4096
        K, cnt = step, 0
        while K < P and cnt < shared:
            if K > start and K >= min_k and _ckpt_free(K, start, P, nat, tail):
                if K in used:
                    # 同一个位置已经被 grid/uturn/tail/turn 选中：把它升级成共享锚点（只加标记，不额外切刀）。
                    # msg@K 是消息边界锚点（不是自然步边界），保持 msg@ 名字不升级。
                    for i, (nm, kk) in enumerate(out):
                        if kk == K and nm in ('grid', 'uturn', 'tail', 'turn'):
                            out[i] = ('shared@%d' % K, K)
                            cnt += 1
                    K += step
                    continue
                if out and out[0][0] == 'auto' and out[0][1] == P and (P - K) <= tail:
                    # 共享锚点与 auto=end 只差 <=tail 行：用共享锚点替掉 auto。两者状态只差这几个 token，
                    # 续算多算它们（走解码路径，本来 CKPT_TAIL 就是这么设计的），换掉一份 119.3 MB 的
                    # state 保存和每次会话下放时同样多的主机流量。
                    out[0] = ('shared@%d' % K, K)
                    used.add(K)
                    cnt += 1
                    K += step
                    continue
                out.append(('shared@%d' % K, K))
                used.add(K)
                cnt += 1
            K += step
    seen, res = set(), []
    for name, K in out:
        if K in seen:
            continue
        seen.add(K)
        res.append((name, K))
    return res


def xarg(req, key):
    sp = getattr(req, 'sampling_params', None)
    ea = getattr(sp, 'extra_args', None) if sp is not None else None
    if ea and key in ea:
        try:
            return int(ea[key])
        except (TypeError, ValueError):
            return None
    return None


def wants_prompt_logprobs(req):
    sp = getattr(req, 'sampling_params', None)
    return sp is not None and getattr(sp, 'prompt_logprobs', None) is not None


class Park:
    __slots__ = ('rid', 'tokens', 'P', 'n_end', 'case_a', 'K', 'ckpt', 'blocks', 'ckpt_blocks', 'snap', 'snapP', 'ckpts',
                 'sid', 'state', 'vram', 'host_kv', 'bytes', 'last_used', 'uses', 'pins', 'ev', 'toknp',
                 'pre', 'pre_ev', 'pre_t0', 'host_ready', 'disk', 'disk_w', 'disk_copy', 't_host', 'disk_fail_t', 't_call', 't_calls',
                 'seg_kv', 'seg_state', 'seg_bytes', 'seg_inh', 'pin0',   # R15 C3SEG（窗 7 取数）
                 'mmsig')                                                # 0.8.7 A：本会话提示词的图片签名（纯文本 ()）

    def __init__(self, rid, tokens, P, n_end, case_a, K, ckpt, blocks, ckpt_blocks, snap=None, ckpts=None):
        self.rid, self.tokens, self.P, self.n_end, self.case_a = rid, tokens, P, n_end, case_a
        self.K, self.ckpt, self.blocks, self.ckpt_blocks = K, ckpt, blocks, ckpt_blocks
        # C1：所有已拍检查点（按优先级；auto 在最前）；K/ckpt_blocks 是第一个的兼容别名
        if ckpts is None:
            ckpts = [{'name': 'auto', 'K': K, 'blocks': ckpt_blocks}] if (ckpt and K and ckpt_blocks) else []
        self.ckpts = list(ckpts)
        self.snap, self.snapP = snap, None          # snap = {'blocks': [{gid: blk}] * SNAP_SLOTS, 'nc': 设备张量, 'seq': [...]}
        # C3 多会话（MULTI=1 才填）：状态机 ACTIVE/PARKING/PARKED/RESTORING/EVICTING。
        # 搬运完成前 state != 'PARKED' → _match_multi 不会选它（KV 还没就位）。
        self.sid = None
        self.state = 'PARKED'
        self.vram = bool(blocks)
        self.host_kv = None                          # {gid: [host slot, …]}（按 attn 块位置顺序；主机驻留时有效）
        self.bytes = 0
        self.last_used = 0
        self.uses = 0
        self.pins = 0
        self.ev = None
        self.toknp = None                            # tokens 的 int64 缓存（首次匹配时建；见 _match_multi）
        # R12 §12：预写回。pre=True 表示"停车时起的异步 D2H 还在途"；host_ready=True 表示主机副本
        # 已完成（此后可直接还显存块，零拷贝）。两者都成立期间会话仍是 PARKED、仍在 VRAM、仍可被命中。
        self.pre = False
        self.pre_ev = None
        self.pre_t0 = 0.0
        self.host_ready = False
        # R13 §3（P2）：disk = {'file','bytes','sha','layout'}，非 None 表示主机副本已移出到 NVMe；
        # disk_w = 正在后台写盘时的事件（此时主机副本仍在、仍可从主机命中）。
        self.disk = None
        self.disk_w = None
        # 会话 7：disk_copy = 预写完成的盘副本 meta（主机副本仍在、命中仍走主机）；t_host = 主机副本完成时刻
        self.disk_copy = None
        self.t_host = 0.0
        self.disk_fail_t = 0.0                             # 最近一次写盘失败时刻（淘汰退避用）
        self.t_call = time.time()                          # 12-07：最近一次被调用（停车/命中）的墙钟时刻
        self.t_calls = [(self.t_call, rid)]                 # §77：窗口内调用记录 [(时刻, 请求号)]
        # R15 C3SEG（窗 7）：本次 D2H 的块分类/字节、继承主机槽、pinned 起点（只记录）
        self.seg_kv = self.seg_state = 0
        self.seg_bytes = self.seg_inh = 0
        self.pin0 = 0
        self.mmsig = ()                                    # 0.8.7 A：停车时由 on_finish/_finish_multi 设


def park_ckpt_blocks(p):
    """Park 的所有检查点 state 块（扁平列表）；兼容只有 ckpt_blocks 的旧 Park。"""
    out = [b for c in (getattr(p, 'ckpts', None) or ()) for b in c.get('blocks', {}).values()]
    return out or list((getattr(p, 'ckpt_blocks', None) or {}).values())


def snap_blocks(snap):
    return [b for d in (snap or {}).get('blocks', ()) for b in d.values()]


# ====================================================================== C3 主机内存与搬运
class SlabFull(MemoryError):
    """平板放不下且策略禁止平板外分配（GpuXfer.offload 会回收自己已预留的槽后抛出）。"""


class HostArena:
    """C3 主机内存预算：pinned（热会话）与 pageable（冷会话）两段，按精确字节分槽。

    只有 OWNED 计入预算，RESERVED 是正在拷贝、还没落盘的字节。槽由搬运层写入 slot['buf']
    （主机侧张量列表），逻辑层只关心字节、引用计数与淘汰顺序。pinned 实际分配失败时由搬运层
    调 to_pageable() 降级（设计 §6.1：pinned 超过上限会饿死 OS）。"""

    TIERS = ('pinned', 'pageable')

    def __init__(self, pin_bytes=0, page_bytes=0, soft=HOST_SOFT, log=None):
        self.t = {k: {'cap': max(0, int(pin_bytes if k == 'pinned' else page_bytes)),
                      'owned': 0, 'reserved': 0, 'n': 0} for k in self.TIERS}
        self.slots = {}
        self.next = 1
        self.soft = soft
        self.log = log
        self.c = {'alloc': 0, 'fail': 0, 'free': 0, 'evict': 0, 'peak': 0, 'downgrade': 0}
        # R13 P1b（PF_WAIT=1）：pinned 主机缓冲复用池。fresh cudaHostAlloc 在这台机器上要
        # 0.5–1.9 s / 0.55 GiB（页锁定），而同一批 37 MiB 缓冲从池里复用只要 ~8 ms。池里的
        # 张量仍算在 pinned 物理预算内：pool_bytes + owned(pinned) <= cap（free 时 owned 减、
        # pool 加，总量不变；新槽从池里拿 -> pool 减、reserved/owned 加，总量也不变）。
        self.pool = {}
        self.pool_bytes = 0
        # R13 P1c（POOL_PREALLOC=1）：启动时一次性分配的 pinned 平板。所有 pinned 主机缓冲都从它切
        # （4096 对齐的视图），请求路径上不再付 cudaHostAlloc 的页锁定时间。平板字节固定为 pinned 上限，
        # 池/在槽的记账仍走 pool_bytes / owned（两者之和 ≤ cap 的约束不变）。
        self.slab = None
        self.slab_n = 0
        self.slab_cur = 0
        self.slab_free = []
        self.slab_map = {}
        self.slab_miss_logged = False          # rt4 兼容：v2 不再用它去重（每次都打）
        self.slab_meta = {}                    # v2：方式/节点/各阶段耗时
        self.c.update({'slab_take': 0, 'slab_miss': 0, 'slab_recycle': 0, 'slab_miss_bytes': 0})

    def cap(self, tier='pinned'):
        return self.t[tier]['cap']

    def used(self):
        return sum(v['owned'] for v in self.t.values())

    def reserved(self):
        return sum(v['reserved'] for v in self.t.values())

    def total_cap(self):
        return sum(v['cap'] for v in self.t.values())

    def room(self):
        return sum(v['cap'] - v['owned'] - v['reserved'] for v in self.t.values())

    def pin_room(self):
        """只算 pinned 段（R13 P1b：预写回只走 pinned；池里的缓冲可直接复用，不占 room）。"""
        v = self.t['pinned']
        return v['cap'] - v['owned'] - v['reserved']

    def pool_take(self, key):
        """从复用池取一组与 key 匹配的 pinned 主机缓冲（list of tensors）；没有就 None。"""
        lst = self.pool.get(key)
        if not lst:
            return None
        bufs = lst.pop()
        if not lst:
            self.pool.pop(key, None)
        self.pool_bytes -= _bufs_bytes(bufs)
        return bufs

    def pool_give(self, key, bufs):
        """把一组 pinned 主机缓冲放回复用池；超预算就丢掉（返回 False）。"""
        if not key or not bufs:
            return False
        nb = _bufs_bytes(bufs)
        cap = self.t['pinned']['cap']
        if cap <= 0 or self.pool_bytes + nb > cap:
            return False
        self.pool.setdefault(key, []).append(bufs)
        self.pool_bytes += nb
        return True

    def pool_trim(self, nbytes):
        """物理 pinned 预算不够时丢掉池里的缓冲（只丢引用计数为零的缓存副本，安全）。
        返回释放字节数。R13 P1b：签名不匹配的池缓冲不能挡 fresh cudaHostAlloc 的物理额度。"""
        freed = 0
        for key in list(self.pool.keys()):
            if freed >= nbytes:
                break
            lst = self.pool[key]
            while lst and freed < nbytes:
                bufs = lst.pop()
                nb = _bufs_bytes(bufs)
                freed += nb
                self.pool_bytes -= nb
                self.slab_give(bufs)                          # R13 P1c：平板切出的字节还给平板
            if not lst:
                self.pool.pop(key, None)
        return freed

    # ------------------------------------------------ R13 P1c：启动预分配的 pinned 平板
    def _slab_new(self, nbytes):
        """平板的物理分配。自测可替换（CPU 版 torch 不能真 pin_memory）。"""
        import torch
        return torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)

    def slab_prealloc(self):
        """启动时按 pinned 预算一次性分配平板并触碰页。失败打 !!! 并退回按需分配（= P1b 行为）。

        R14 rt5（SLAB_V2=1）：mmap(MAP_SHARED|MAP_ANONYMOUS)+MADV_DONTFORK+hipHostRegister 按**精确字节**
        分配（cap 就是预算，不经过 torch 的 2 的幂取整），放置按 vstra_budget 的余量最大节点做
        MPOL_PREFERRED（单节点不绑）。v2 失败打 !!! 后退回 torch 路径（rt4 行为）。
        """
        if not POOL_PREALLOC or self.slab is not None:
            return 0
        cap = int(self.t['pinned']['cap'])
        if cap <= 0:
            return 0
        if _r15_vb() is not None:
            return self._r15_attach(cap)
        t0 = time.perf_counter()
        if SLAB_V2:
            e = _EARLY.get('slab')
            if e is not None:
                if int(e.get('cap') or 0) == cap:
                    flat, info = _slab_finish(e)
                    if flat is not None:
                        self.slab, self.slab_n, self.slab_cur, self.slab_free = flat, cap, 0, []
                        self.slab_meta = dict(info)
                        self.slab_meta.update({'why': e.get('node_why') or e.get('why'), 'cap': cap,
                                               'mode': 'mmap-early', 'pid': e.get('pid')})
                        _EARLY['slab'] = None
                        _log('C3 pinned 池预分配 字节=%d（%.2f GiB）分配=%.1fms 触碰页=%.1fms 注册=%.1fms'
                             '（%d 页；方式=mmap+early 读权重前 节点=%s 依据=%s；之后预写回不再按需分配）' % (
                                 cap, cap / GIB, (info.get('t_mmap', 0) + info.get('t_mbind', 0)) * 1000.0,
                                 info.get('t_touch', 0) * 1000.0, info.get('t_reg', 0) * 1000.0,
                                 (cap + 4095) // 4096,
                                 info['node'] if info.get('node') is not None else '不绑',
                                 self.slab_meta.get('why')))
                        return cap
                    _discard_early('hipHostRegister 失败：%s' % (info,))
                else:
                    _discard_early('早预留 %d 字节 != 当前预算 %d' % (int(e.get('cap') or 0), cap))
            node, why = budget_slab_node()
            flat, info = _slab_mmap_alloc(cap, node)
            if flat is not None:
                self.slab, self.slab_n, self.slab_cur, self.slab_free = flat, cap, 0, []
                self.slab_meta = dict(info)
                self.slab_meta.update({'why': why, 'cap': cap, 'mode': 'mmap'})
                _log('C3 pinned 池预分配 字节=%d（%.2f GiB）分配=%.1fms 触碰页=%.1fms 注册=%.1fms'
                     '（%d 页；方式=mmap+%s MADV_DONTFORK=%s 节点=%s 依据=%s；之后预写回不再按需分配）' % (
                         cap, cap / GIB,
                         (info.get('t_mmap', 0) + info.get('t_mbind', 0)) * 1000.0,
                         info.get('t_touch', 0) * 1000.0, info.get('t_reg', 0) * 1000.0,
                         (cap + 4095) // 4096, info['api'], info['dontfork'],
                         info['node'] if info['node'] is not None else '不绑', why))
                return cap
            _log('!!! C3 pinned 池预分配 v2 失败（%s）→ 退回 torch 分配（2 的幂取整，可能比预算多）' % (
                info,))
        try:
            flat = self._slab_new(cap)
        except Exception as e:                                          # noqa: BLE001
            _log('!!! C3 pinned 池预分配失败（%d 字节 %.2f GiB）：%r → 退回按需分配（行为同 P1b）' % (
                cap, cap / GIB, e))
            return 0
        t1 = time.perf_counter()
        try:
            flat.zero_()                                                # 触碰页：逐页写一遍，确认页锁定后可用
        except Exception as e:                                          # noqa: BLE001
            _log('!!! C3 pinned 池预热失败（%d 字节 %.2f GiB）：%r → 退回按需分配（行为同 P1b）' % (
                cap, cap / GIB, e))
            return 0
        t2 = time.perf_counter()
        self.slab, self.slab_n, self.slab_cur, self.slab_free = flat, cap, 0, []
        self.slab_meta = {'mode': 'torch', 'cap': cap, 'node': None}
        _log('C3 pinned 池预分配 字节=%d（%.2f GiB）分配=%.1fms 触碰页=%.1fms 合计=%.1fms'
             '（%d 页；方式=torch；之后预写回不再按需分配）' % (
                 cap, cap / GIB, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0, (t2 - t0) * 1000.0,
                 (cap + 4095) // 4096))
        return cap

    def _r15_attach(self, cap):
        """R15：注册统一分配器预留的平板块，拼成一块连续视图。失败 → 主机热层关（不自己再分配）。"""
        import ctypes
        import torch
        a = _R15R8['vb'].arena()
        blocks = a.slab_live() if a is not None else []
        tot = sum(b.nbytes for b in blocks)
        if not blocks or tot != cap:
            _log('!!! VSTRA R8 平板块 %d 个 %.2f GiB 与迟分配 %.2f GiB 不符 → 主机热层关' % (
                len(blocks), tot / GIB, cap / GIB))
            self.t['pinned']['cap'] = 0
            return 0
        base = blocks[0].ptr
        bsz = blocks[0].nbytes
        for i, b in enumerate(blocks):
            if b.ptr != base + i * bsz or b.nbytes != bsz:
                _log('!!! VSTRA R8 平板块不连续（第 %d 块）→ 主机热层关' % i)
                self.t['pinned']['cap'] = 0
                return 0
        t0 = time.perf_counter()

        def _unreg(p):
            lib = _HREG.get('lib')
            fn = getattr(lib, 'hipHostUnregister', None) or getattr(lib, 'cudaHostUnregister', None)
            if fn is not None:
                fn(ctypes.c_void_p(int(p)))
        for b in blocks:
            if not b.register(lambda p, n: _host_register(p, n)[0], _unreg):
                _log('!!! VSTRA R8 平板块注册失败（%s）→ 主机热层关' % (_HREG.get('label'),))
                for x in blocks:
                    if x.registered and x.unregister:
                        x.unregister(x.ptr)
                        x.registered = False
                self.t['pinned']['cap'] = 0
                return 0
        flat = torch.frombuffer((ctypes.c_uint8 * tot).from_address(base), dtype=torch.uint8)
        self.slab, self.slab_n, self.slab_cur, self.slab_free = flat, tot, 0, []
        self.slab_blk = bsz
        self.t['pinned']['cap'] = tot               # 挂上时才给额度（迟分配 S'）
        self.slab_meta = {'mode': 'r15-arena', 'cap': tot, 'node': blocks[0].node, 'blocks': len(blocks),
                          'api': _HREG.get('label'), 'why': 'R15 plan'}
        _log('C3 pinned 池预分配 字节=%d（%.2f GiB）注册=%.1fms（R15 统一分配器 %d 块 × %.0f MiB，节点=%s，'
             '读权重前已触碰%s；之后预写回不再按需分配）' % (
                 tot, tot / GIB, (time.perf_counter() - t0) * 1000.0, len(blocks), bsz / 2 ** 20,
                 ','.join(sorted(set(str(b.node) for b in blocks))),
                 '，已锁页' if all(b.locked for b in blocks) else ''))
        return tot

    def _slab_room(self, nbytes):
        """在归还区间里 first-fit，否则从 bump 游标切；没有空间返回 None。
        R14 rt5：归还时已按地址排序并合并相邻区间（_slab_coalesce），所以这里的 first-fit 覆盖面更大。"""
        blk = getattr(self, 'slab_blk', 0)
        for i, (off, nb) in enumerate(self.slab_free):
            p = _r15_fit_at(off, nb, nbytes, blk)
            if p is not None:
                rest = [(off, p - off)] if p > off else []
                if off + nb > p + nbytes:
                    rest.append((p + nbytes, off + nb - p - nbytes))
                self.slab_free[i:i + 1] = rest
                self.c['slab_recycle'] += 1
                return p
        off = self.slab_cur
        p = _r15_fit_at(off, max(0, self.slab_n - off), nbytes, blk)
        if p is None:
            return None
        if p > off:
            self.slab_free.append((off, p - off))
        self.slab_cur = p + nbytes
        return p

    def _slab_coalesce(self):
        """R14 rt5（§19 第 3 条）：按地址排序并合并相邻/重叠空闲区间；顶端区间并回 bump 游标。
        rt4 的归还表不合并，多块碎片化后 first-fit 找不到连续区间 → 平板外分配（错误行）。
        SLAB_V2=0 时不调用本函数，行为与 rt4 逐位相同。"""
        if not self.slab_free:
            return
        self.slab_free.sort()
        out = []
        for off, nb in self.slab_free:
            off, nb = int(off), int(nb)
            if nb <= 0:
                continue
            if out and off <= out[-1][0] + out[-1][1]:
                a, b = out[-1]
                out[-1] = (a, max(b, off + nb - a))
            else:
                out.append((off, nb))
        while out and out[-1][0] + out[-1][1] == self.slab_cur:
            self.slab_cur = out[-1][0]
            out.pop()
        self.slab_free = out

    def slab_take(self, src):
        """按 src 的形状/类型从平板切一块 pinned CPU 张量；没平板/没空间 → None（调用方按需 alloc）。
        R14 P1-1：非连续源（KV 的 permute/stride 视图）也接受——按 numel 切一块**连续**缓冲，
        再 view(src.shape)；copy_ 支持跨 stride 源，目标不必同 stride。SLAB_STRIDED=0 回到旧行为（返回 None）。"""
        if self.slab is None:
            return None
        cont = True
        try:
            cont = bool(src.is_contiguous())
            if not cont and not SLAB_STRIDED:
                return None
            n = int(src.numel()) * int(src.element_size())
            if n <= 0:
                return None
            al = (n + 4095) & ~4095
            off = self._slab_room(al)
            if off is None:
                return None
            buf = self.slab.narrow(0, off, n).view(src.dtype).view(tuple(src.shape))
        except Exception:                                              # noqa: BLE001
            return None
        self.slab_map[int(buf.data_ptr())] = (off, al)
        self.c['slab_take'] += 1
        if not cont:
            self.c['slab_strided'] = self.c.get('slab_strided', 0) + 1
        return buf

    def slab_take_meta(self, nbytes, dtype, shape):
        """R14 rt6d：按 (字节数, dtype, shape) 从平板切一块连续张量（NVMe 读回直接落平板）。

        与 slab_take 的区别：不需要先有一个 pageable 模板张量（那正是 rt6 读回 2 GiB
        pageable 中转到来源）；没有平板/没空间 → None（调用方按策略回退或放弃）。"""
        if self.slab is None:
            return None
        try:
            n = int(nbytes)
            if n <= 0:
                return None
            al = (n + 4095) & ~4095
            off = self._slab_room(al)
            if off is None:
                return None
            buf = self.slab.narrow(0, off, n).view(dtype).view(tuple(int(x) for x in shape))
        except Exception:                                              # noqa: BLE001
            return None
        self.slab_map[int(buf.data_ptr())] = (off, al)
        self.c['slab_take'] += 1
        return buf

    def in_slab(self, buf):
        return self.slab is not None and int(buf.data_ptr()) in self.slab_map

    def slab_give(self, bufs):
        """把平板切出来的缓冲归还平板（池淘汰/丢弃时）；不是平板的（fresh alloc）忽略。
        R14 rt5：SLAB_V2=1 时按地址排序并合并相邻区间（含顶端并回 bump 游标）。"""
        if self.slab is None or not bufs:
            return 0
        n = 0
        for b in bufs:
            r = self.slab_map.pop(int(b.data_ptr()), None)
            if r is None:
                continue
            self.slab_free.append(r)
            n += 1
        if n:
            if SLAB_V2:
                self._slab_coalesce()
            else:
                self.slab_free.sort()
        return n

    def slab_free_bytes(self):
        """平板当前可用的总字节（空闲区间 + bump 余量）；没有平板 = 0。"""
        if self.slab is None:
            return 0
        return max(0, self.slab_n - self.slab_cur) + sum(int(nb) for _off, nb in self.slab_free)

    def slab_sizes_fit(self, sizes):
        """按 slab_take 的 first-fit + bump 顺序模拟一组（已 4096 对齐的）请求，能否全部放下。
        不修改分配状态；用于预写回前判断是否需要先淘汰主机层（R14 rt5b/rt6b）。"""
        if self.slab is None:
            return False
        free = list(self.slab_free)
        cur = int(self.slab_cur)
        blk = getattr(self, 'slab_blk', 0)
        for al in sizes or ():
            al = int(al)
            if al <= 0:
                continue
            hit = False
            for i, (off, nb) in enumerate(free):
                p = _r15_fit_at(off, nb, al, blk)
                if p is not None:
                    rest = [(off, p - off)] if p > off else []
                    if off + nb > p + al:
                        rest.append((p + al, off + nb - p - al))
                    free[i:i + 1] = rest
                    hit = True
                    break
            if not hit:
                p = _r15_fit_at(cur, max(0, self.slab_n - cur), al, blk)
                if p is not None:
                    if p > cur:
                        free.append((cur, p - cur))
                    cur = p + al
                    hit = True
            if not hit:
                return False
        return True

    def can_fit(self, nbytes, pin=True):
        if not pin and self.t['pageable']['cap'] > 0:
            return self.t['pageable']['cap'] - self.t['pageable']['owned'] - self.t['pageable']['reserved'] >= nbytes
        for k in (('pinned', 'pageable') if pin else ('pageable',)):
            v = self.t[k]
            if v['cap'] - v['owned'] - v['reserved'] >= nbytes:
                return True
        return False

    def alloc(self, nbytes, tag='', tier=None, pin=True):
        nbytes = int(nbytes)
        order = [tier] if tier else (['pinned', 'pageable'] if pin else ['pageable'])
        for k in order:
            v = self.t[k]
            if v['cap'] - v['owned'] - v['reserved'] >= nbytes:
                sid = self.next
                self.next += 1
                slot = {'id': sid, 'tier': k, 'bytes': nbytes, 'tag': tag, 'refs': 1, 'buf': None, 'owned': False}
                self.slots[sid] = slot
                v['reserved'] += nbytes
                v['n'] += 1
                self.c['alloc'] += 1
                return slot
        self.c['fail'] += 1
        return None

    def own(self, slot):
        """拷贝完成：RESERVED → OWNED（此后计入预算）。"""
        if slot is None or slot.get('owned') or slot.get('id') not in self.slots:
            return
        v = self.t[slot['tier']]
        v['reserved'] -= slot['bytes']
        v['owned'] += slot['bytes']
        slot['owned'] = True
        self.c['peak'] = max(self.c['peak'], self.used())

    def to_pageable(self, slot):
        """pinned 实际分配失败 → 记到 pageable 段。pageable 也放不下就返回 None（调用方释放并丢弃）。"""
        if slot is None:
            return None
        vp = self.t['pageable']
        if vp['cap'] - vp['owned'] - vp['reserved'] < slot['bytes']:
            self.free(slot)
            return None
        old = self.t[slot['tier']]
        if slot['owned']:
            old['owned'] -= slot['bytes']
        else:
            old['reserved'] -= slot['bytes']
        slot['tier'] = 'pageable'
        vp['reserved'] += slot['bytes']
        slot['owned'] = False
        self.c['downgrade'] += 1
        return slot

    def retain(self, slot, n=1):
        if slot is not None:
            slot['refs'] += n

    def free(self, slot):
        if slot is None or slot.get('id') not in self.slots:
            return 0
        slot['refs'] -= 1
        if slot['refs'] > 0:
            return 0
        v = self.t[slot['tier']]
        nb = slot['bytes']
        if slot['owned']:
            v['owned'] -= nb
        else:
            v['reserved'] -= nb
        if slot.get('buf') is not None and slot['tier'] == 'pinned':
            if slot.get('bkey'):
                if not self.pool_give(slot['bkey'], slot['buf']):   # R13 P1b：pinned 缓冲留作复用
                    self.slab_give(slot['buf'])                     # R13 P1c：池不要了 → 字节还给平板
            elif self.slab is not None:
                # R15 Q：NVMe 读回（_disk_read）建的槽没有 bkey；以前这里既不进池也不还平板，
                # 该会话再次被淘汰时平板字节永久泄漏（Xd 1 段在 hit A 后 hit B 就卡在这）。
                self.slab_give(slot['buf'])
        slot['buf'] = None
        self.slots.pop(slot['id'], None)
        v['n'] -= 1
        self.c['free'] += 1
        return nb

    def stats(self):
        return 'pinned %.2f/%.2f GiB pageable %.2f/%.2f GiB 槽 %d/%d 峰值 %.2f GiB' % (
            self.t['pinned']['owned'] / GIB, self.t['pinned']['cap'] / GIB,
            self.t['pageable']['owned'] / GIB, self.t['pageable']['cap'] / GIB,
            len(self.slots), self.t['pinned']['n'] + self.t['pageable']['n'], self.c['peak'] / GIB)


class _NoXfer:
    """没有搬运层时的占位（只记账，不拷数据；句柄立即完成）。真实配置用 GpuXfer，自测注入 MemXfer。"""

    def __init__(self):
        self.warned = False

    def bytes_of(self, gid, bid):
        return 0

    def host_sizes(self, ops):
        return []

    def offload(self, ops, arena, tag='', **kw):
        items = []
        for gid, bid in ops:
            slot = arena.alloc(0, tag='%s g%d b%s' % (tag, gid, bid))
            if slot is None:
                return None
            items.append((gid, slot, bid))
        return {'items': items, 'ev': None, 'done': True, 'kind': 'off'}

    def restore_host(self, items, arena, tag='', **kw):
        return {'items': list(items), 'ev': None, 'done': True, 'kind': 'res'}

    def done(self, h):
        return h is None or h.get('done', True) or h.get('ev') is None or bool(h['ev'].query())

    def wait(self, h):
        return None

    def sync(self, h):
        return None

    def verify_off(self, h):
        return 0


def cmp_tensor(a, b):
    """逐位比较两个 CPU 张量（verify_off 用；纯函数，便于 realtype 离线测试）：返回 (状态, 详情)。

    'same' = 逐位相同；'nan' = 两侧 NaN 位置一致、非 NaN 位逐位相同（没写到的空区域，复制是逐字节的，
    不算坏块）；'bad' = 真的不一致（形状/类型不符，或有限位有差）。"""
    import torch
    if tuple(a.shape) != tuple(b.shape) or a.dtype != b.dtype:
        return 'bad', '形状/类型不符（%s %s vs %s %s）' % (tuple(a.shape), a.dtype, tuple(b.shape), b.dtype)
    if torch.equal(a, b):
        return 'same', ''
    if a.is_floating_point() and b.is_floating_point():
        na, nb = torch.isnan(a), torch.isnan(b)
        if bool(torch.equal(na, nb)):
            fin = ~na
            if bool(torch.equal(a[fin], b[fin])):
                return 'nan', 'NaN %d 个（两侧同位置）' % int(na.sum())
        d = (a.float() - b.float()).abs()
        m = torch.isfinite(d)
        md = float(d[m].max()) if bool(m.any()) else float('inf')
        return 'bad', '差异 %d 位 max|Δ|=%.3e NaN %d/%d' % (int((d != 0).sum()), md, int(na.sum()), int(nb.sum()))
    return 'bad', '整型差异 %d 位' % int((a != b).sum())


def _bufs_bytes(bufs):
    """一组主机缓冲的字节数（torch 张量用 numel*element_size；自测的极简张量退回 len）。"""
    n = 0
    for b in bufs or ():
        try:
            n += int(b.numel()) * int(b.element_size())
        except AttributeError:
            try:
                n += int(b.numel())
            except AttributeError:
                n += len(b)
    return n


def _buf_key(ts):
    """一组设备张量的形状/类型签名：pinned 池按它匹配可复用的主机缓冲。"""
    key = []
    for t in ts:
        shp = getattr(t, 'shape', None)
        if shp is None:
            shp = (getattr(t, 'numel', lambda: 0)(),)
        else:
            shp = tuple(int(x) for x in shp)
        key.append((shp, str(getattr(t, 'dtype', ''))))
    return tuple(key)


def _bufs_match(bufs, ts):
    """池里取出的缓冲与目标张量组是否同形同类型（防止复用错尺寸）。"""
    if len(bufs) != len(ts):
        return False
    for b, t in zip(bufs, ts):
        shp = getattr(t, 'shape', None)
        if shp is not None and tuple(int(x) for x in getattr(b, 'shape', ())) != tuple(int(x) for x in shp):
            return False
        if str(getattr(b, 'dtype', '')) != str(getattr(t, 'dtype', '')):
            return False
    return True


class GpuXfer:
    """C3 的 GPU↔主机搬运：专用 copy_stream（低优先级）+ 每批一个 event，不做主机同步。

    与覆盖层的权重 H2D 争 PCIe：同一时刻只允许一个 offload（_offload_busy），restore 与解码重叠。
    真实张量在 runner 的 static_forward_context 里；scheduler 与 worker 同进程（TP1），用 _RUN['self'] 取。
    """

    def __init__(self, get_runner):
        self.get_runner = get_runner
        self.stream = None
        self.n = {'off': 0, 'res': 0, 'bytes_off': 0, 'bytes_res': 0}

    def _st(self):
        if self.stream is None:
            import torch
            self.stream = torch.cuda.Stream(priority=0)      # 默认优先级；不与解码流抢
        return self.stream

    def _order(self):
        """跨流拷贝前先对齐：copy_stream 等计算流上已排队的写（检查点抓取、上一步 KV 写、块回收）落地。
        跨流拷贝没有隐含顺序（CUDA 语义，PyTorch 不会自动排），不排这一下 D2H 可能读到写了一半的块。"""
        import torch
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream())
        self._st().wait_event(ev)

    def _tensors(self, gid):
        r = self.get_runner()
        if r is None:
            raise RuntimeError('C3 搬运：worker runner 还没出现（不能在第一个请求前下放）')
        return _group_tensors(r, gid)

    def bytes_of(self, gid, bid):
        return sum(t[_bid(bid)].numel() * t[_bid(bid)].element_size() for t in self._tensors(gid))

    def host_sizes(self, ops):
        """预写回要按平板逐张量切的（4096 对齐）字节列表；`_prewrite` 用它模拟平板是否放得下。"""
        out = []
        cache = {}
        for gid, bid in ops:
            ts = cache.get(gid)
            if ts is None:
                ts = cache[gid] = self._tensors(gid)
            for t in ts:
                n = int(t[_bid(bid)].numel()) * int(t[_bid(bid)].element_size())
                out.append((n + 4095) & ~4095)
        return out

    def _host_buf(self, arena, slot, src, nbytes=0):
        """pinned 槽的主机缓冲（R13 P1c）：先从启动预分配的平板切一块（只建视图，不页锁定）。

        R14 rt5b/rt6b：平板生效且 `SLAB_OVERFLOW=evict`（默认）时**绝不**在平板外分配 pinned：
        切不出就抛 SlabFull，由 `_prewrite` 按"放弃这次预写回"处理（调用方已先按 LRU 淘汰腾过）。
        `SLAB_OVERFLOW=alloc` 才回到 rt5 的 torch.empty_like(pin_memory=True) 旧行为。"""
        import torch
        if slot['tier'] == 'pinned':
            if getattr(arena, 'r15_defer', False) and arena.slab is None:
                # R15 平板迟分配还没挂上：绝不退回 torch.empty_like(pin_memory=True) 在计划外分配。
                raise SlabFull('R15 平板迟分配未完成（pinned 额度暂为 0）')
            buf = arena.slab_take(src)
            if buf is not None:
                return buf
            try:
                nb = int(getattr(src, 'numel', lambda: 0)()) * int(getattr(src, 'element_size', lambda: 1)())
            except Exception:                                      # noqa: BLE001
                nb = int(nbytes or 0)
            if arena.slab is not None and SLAB_KEEP_IN_SLAB:
                arena.c['slab_full'] = arena.c.get('slab_full', 0) + 1
                arena.c['slab_full_bytes'] = arena.c.get('slab_full_bytes', 0) + max(0, nb)
                _log('C3 平板满：单块切不出（%s，%d 字节；累计 %d 次 %.2f MiB）→ 放弃本次预写回，'
                     '不在平板外分配 pinned（平板空闲 %.2f MiB）' % (
                         tuple(getattr(src, 'shape', ())), nb, arena.c['slab_full'],
                         arena.c['slab_full_bytes'] / 2 ** 20, arena.slab_free_bytes() / 2 ** 20))
                raise SlabFull('slab full: %d bytes (free %d)' % (nb, arena.slab_free_bytes()))
            arena.c['slab_miss'] += 1
            arena.c['slab_miss_bytes'] = arena.c.get('slab_miss_bytes', 0) + max(0, nb)
            # R14 rt5（§19 第 3 条）：平板外分配每次都要打一行（rt4 只打第一次），带累计次数/字节。
            # 判据把 `!!! C3 预分配池未命中` 算错误行；默认 evict 策略下这里只在 alloc 旧行为时出现。
            if arena.slab is not None:
                _log('!!! C3 预分配池未命中（%s，%d 字节；累计 %d 次 %.2f MiB）：退回按需分配（看预分配行与 HOST_PIN_GB）' % (
                    tuple(getattr(src, 'shape', ())), nb, arena.c['slab_miss'],
                    arena.c['slab_miss_bytes'] / 2 ** 20))
        try:
            return torch.empty_like(src, device='cpu', pin_memory=(slot['tier'] == 'pinned'))
        except (RuntimeError, TypeError):                            # pinned 配额不足 → 降级 pageable
            if arena.to_pageable(slot) is None:
                raise MemoryError('pinned/pageable 都放不下（%d 字节）' % nbytes)
            return torch.empty_like(src, device='cpu')

    def offload(self, ops, arena, tag='', **kw):
        import torch
        items, pending = [], []
        # R13 P1b：pin_only=True（PF_WAIT=1）时预写回只走 pinned 池——池里有就复用（~8 ms），
        # 没有才 fresh cudaHostAlloc。fresh 分配在这台机器上要 0.5–1.9 s / 0.55 GiB，放在
        # update_from_output 里会直接顶高本请求 TTFT，所以不能每步都付。
        pin_only = bool(kw.get('pin_only')) and arena.cap('pinned') > 0
        try:
            self._order()                                          # copy_stream 先等计算流的写落地（跨流无隐含顺序）
            with torch.cuda.stream(self._st()):
                ev0 = torch.cuda.Event(enable_timing=True)         # 只量 D2H 本身（不含主机侧分配/收尾）
                ev0.record(self._st())
                for gid, bid in ops:
                    nbytes = self.bytes_of(gid, bid)
                    slot = arena.alloc(nbytes, tag='%s g%d b%s' % (tag, gid, bid),
                                       tier=('pinned' if pin_only else None))
                    if slot is None:
                        raise MemoryError('主机预算不够（%d 字节，g%d b%s）' % (nbytes, gid, bid))
                    pending.append(slot)
                    bufs = None
                    key = None
                    if slot['tier'] == 'pinned':
                        key = _buf_key(self._tensors(gid))
                        bufs = arena.pool_take(key)
                        if bufs is not None and not _bufs_match(bufs, self._tensors(gid)):
                            if not arena.pool_give(key, bufs):
                                arena.slab_give(bufs)
                            bufs = None
                    if bufs is not None:
                        slot['buf'] = bufs
                        slot['bkey'] = key
                        for src, buf in zip((t[_bid(bid)] for t in self._tensors(gid)), bufs):
                            buf.copy_(src, non_blocking=True)
                    else:
                        if slot['tier'] == 'pinned':
                            # 池里没有同签名的缓冲：按需分配前先把池压到物理额度以内
                            arena.pool_trim(max(0, arena.pool_bytes - arena.pin_room()))
                        bufs = []
                        for t in self._tensors(gid):
                            src = t[_bid(bid)]
                            buf = self._host_buf(arena, slot, src, nbytes)   # R13 P1c：平板优先
                            if slot['tier'] == 'pinned' and DISK_ON and not arena.in_slab(buf):
                                _mbind_plan_node(buf)                # R15 L：节点从计划 place.service 读（失败退回）
                            buf.copy_(src, non_blocking=True)
                            bufs.append(buf)
                        slot['buf'] = bufs
                        slot['bkey'] = key if slot['tier'] == 'pinned' else None
                    items.append((gid, slot, bid))
                    self.n['off'] += 1
                    self.n['bytes_off'] += nbytes
                ev = torch.cuda.Event(enable_timing=True)          # 与 ev0 配对量 D2H（都要开 timing）
                ev.record(self._st())
        except Exception:                                          # noqa: BLE001
            for s in pending:
                arena.free(s)
            raise
        return {'items': items, 'ev': ev, 'ev0': ev0, 'done': False, 'kind': 'off'}

    def restore_host(self, items, arena, tag='', **kw):
        import torch
        try:
            self._order()                                          # 目标块可能刚还池/还在被计算流写：先对齐
            with torch.cuda.stream(self._st()):
                for gid, slot, dst in items:
                    ts = self._tensors(gid)
                    bufs = slot.get('buf') or []
                    if len(bufs) != len(ts):
                        raise RuntimeError('C3 恢复：槽内容与组 %d 张量数不符（%d != %d）' % (gid, len(bufs), len(ts)))
                    for t, buf in zip(ts, bufs):
                        t[_bid(dst)].copy_(buf, non_blocking=True)
                    self.n['res'] += 1
                    self.n['bytes_res'] += slot['bytes']
                ev = torch.cuda.Event()
                ev.record(self._st())
        except Exception:                                          # noqa: BLE001
            return None
        return {'items': list(items), 'ev': ev, 'done': False, 'kind': 'res'}

    def done(self, h):
        return h is None or h.get('done', True) or h.get('ev') is None or bool(h['ev'].query())

    def wait(self, h):
        """worker pre 里在计算流上等 event（hipStreamWaitEvent 语义，不做主机同步）。"""
        if h is None or h.get('ev') is None:
            return
        import torch
        torch.cuda.current_stream().wait_event(h['ev'])

    def sync(self, h):
        """只有"需要显存/必须腾出 VRAM/命中正在预写回的会话"时才调用：主机等 D2H 事件完成（R12 §12）。"""
        if h is None or h.get('ev') is None:
            return
        h['ev'].synchronize()

    def verify_off(self, h):
        """调试（PAITON_FN_R8_HOST_VERIFY=1）：D2H 事件完成后逐张量比较设备块与主机槽。返回坏块数。

        2026-12-01（c3s1 冒烟）：旧写法用 torch.equal，NaN != NaN 把"两侧同位置都是 NaN 的空区域"也算坏块，
        每个 offload 稳定报 1 个；改用 cmp_tensor：同位置 NaN 跳过（只记一行提示，不带 `!!!`），
        真差异才报 `!!!` 并打出 gid / 块号 / 张量号 / 有限位差数量 / max|Δ|。"""
        if not HOST_VERIFY:
            return 0
        ev = h.get('ev')
        if ev is not None:
            ev.synchronize()                                  # 只在校验模式下做主机同步
        r = self.get_runner()
        bad, nan_only, nv = 0, 0, 0
        for gid, slot, bid in (h.get('items') or ()):
            bufs = slot.get('buf') or []
            for ti, (t, buf) in enumerate(zip(_group_tensors(r, gid), bufs)):
                nv += 1
                st, why = cmp_tensor(t[_bid(bid)].detach().cpu(),
                                     buf.detach().cpu() if hasattr(buf, 'detach') else buf)
                if st == 'same':
                    continue
                if st == 'nan':
                    nan_only += 1
                    continue
                bad += 1
                _log('!!! C3 搬运校验：g%d 块 %s 张量 %d 不一致（%s；槽 %s）' % (
                    gid, _bid(bid), ti, why, (slot.get('tag') or '-')))
        if nan_only:
            _log('C3 搬运校验：%d 个张量两侧同位置是 NaN（未写区域，跳过；坏块 %d）' % (nan_only, bad))
        if bad:
            _log('!!! C3 搬运校验（R8_HOST_VERIFY=1）：%d 个张量与主机槽不一致' % bad)
        elif nv:
            # 正面证据（R12）：干净时也打一行，判据据此确认 HOST_VERIFY 真的跑过（坏块 0）。
            _log('C3 搬运校验：%d 个张量与主机槽逐位相同（坏块 0）' % nv)
        return bad


# ====================================================================== R13 §3（P2）：NVMe 层
# 主机槽的 buf 是"每个 KV 层一个张量"的列表（生产 = torch CPU 张量，自测 = Buf）。磁盘层只碰这份
# 主机副本，不碰显存；校验和只覆盖张量内容（写入前算、读回后重算），与主机层一样整段会话为单位。
_MBIND = {'done': False, 'ok': None}


def _disk_obj_nbytes(o):
    """一个主机张量（或自测 Buf）的字节数。只用于预算记账，不读内容。"""
    if hasattr(o, 'numel') and hasattr(o, 'element_size'):
        try:
            return int(o.numel()) * int(o.element_size())
        except (TypeError, ValueError):
            return 0
    v = getattr(o, 'v', None)
    if isinstance(v, (list, tuple)):
        return 8 * len(v)
    return 0


def _disk_obj_bytes(o):
    """一个主机张量的原始字节（校验和/写盘都用它）。生产走 torch.uint8 视图，自测 Buf 走 struct。"""
    if hasattr(o, 'detach') and hasattr(o, 'element_size'):
        try:
            import torch
            t = o.detach().cpu().contiguous()
            return t.view(torch.uint8).numpy().tobytes()
        except Exception:                                          # noqa: BLE001
            return pickle.dumps(o, protocol=4)
    v = getattr(o, 'v', None)
    if isinstance(v, (list, tuple)):
        return struct.pack('<%dd' % len(v), *[float(x) for x in v])
    return pickle.dumps(o, protocol=4)


def _disk_hash(bufs):
    """按顺序对每个槽的每个张量做内容哈希：写入前算、读回后重算，必须一致。"""
    import hashlib
    h = hashlib.sha256()
    for lst in bufs:
        h.update(b'|%d' % len(lst))
        for o in lst:
            try:
                shp = '%s' % (tuple(o.shape), o.dtype) if hasattr(o, 'shape') else 'v%d' % len(getattr(o, 'v', ()))
            except Exception:                                      # noqa: BLE001
                shp = '?'
            h.update(shp.encode('ascii', 'replace'))
            h.update(_disk_obj_bytes(o))
    return h.hexdigest()


def _disk_fadvise_dontneed(f):
    """R14 rt6 第 2 处：写盘 fsync 后丢弃该文件的页缓存副本（posix_fadvise DONTNEED）。

    选它而不是 O_DIRECT：原始字节流是顺序写、不要求对齐缓冲；DONTNEED 不改变文件内容，
    失败（平台不支持）只返回 False，调用方照常继续（原子改名/校验和不变）。
    """
    try:
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        return True
    except (AttributeError, OSError):
        return False


# ---- R15 L：C3NVME3 原始字节流 + O_DIRECT 直读直写 -------------------------------
# 文件 = MAGIC + <u64 头长> + JSON 头 + 对齐填充 + 各张量原始字节（每项 4 KiB 对齐）。
# 头字段：magic/sid/bytes/sizes/layout/per_slot/items/sha/align。
#   sizes    = 每槽记账字节（与 _disk_enqueue 的 _disk_obj_nbytes 一致；arena 用它记账）
#   items    = 逐张量 {'k':'t'|'v'|'p','n':字节数,'d':dtype,'s':shape}（'p' 仅自测兜底）
#   per_slot = 每个槽包含几个张量（按 items 顺序切分）
#   align    = 4096 = 每项按 4 KiB 补齐（O_DIRECT 可读写）；0 = 紧凑（无 O_DIRECT 的兜底）
# 盘文件只含真实字节，不再包含整个 pinned 平板 storage。
# O_DIRECT：写从平板块（slab）的 4 KiB 对齐区域直接写（补齐字节也在同一块内），读直接读进
# 平板淘汰出来的空位；都不经页缓存。目录不支持 O_DIRECT 时按计划退到记账的过路缓冲。
_DISK_MAGIC = b'C3NVME3\n'
_DISK_MAX_HEADER = 64 << 20
DISK_ALIGN = 4096
_O_DIRECT = int(getattr(os, 'O_DIRECT', 0) or 0)


def _disk_round4k(n):
    return (int(n) + DISK_ALIGN - 1) & ~(DISK_ALIGN - 1)


def _disk_odirect_probe(path):
    """在目录里试一页 O_DIRECT 写+读：返回 (可用, 说明)。每次启动都实测（计划探测可能过时）。"""
    import mmap
    if not _O_DIRECT:
        return False, 'os.O_DIRECT 不存在'
    if not path or not os.path.isdir(path):
        return False, '目录不存在'
    p = os.path.join(path, '.c3-odirect-probe-%d' % os.getpid())
    fd = None
    try:
        fd = os.open(p, os.O_RDWR | os.O_CREAT | os.O_TRUNC | _O_DIRECT, 0o600)
        buf = mmap.mmap(-1, DISK_ALIGN)
        buf.write(b'v' * DISK_ALIGN)
        if os.write(fd, buf) != DISK_ALIGN:
            return False, '短写'
        os.lseek(fd, 0, os.SEEK_SET)
        out = mmap.mmap(-1, DISK_ALIGN)
        if os.readv(fd, [memoryview(out)]) != DISK_ALIGN or out[:4] != b'v' * 4:
            return False, '读回不一致'
        return True, 'ok'
    except OSError as e:
        return False, 'errno=%s' % (e.errno,)
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            os.unlink(p)
        except OSError:
            pass


def _disk_pwrite(fd, mv, off):
    pos, n = 0, len(mv)
    while pos < n:
        k = os.pwrite(fd, mv[pos:], int(off) + pos)
        if k <= 0:
            raise OSError('short pwrite (%d/%d)' % (pos, n))
        pos += k


def _disk_pread(fd, mv, off):
    pos, n = 0, len(mv)
    while pos < n:
        k = os.preadv(fd, [mv[pos:]], int(off) + pos)
        if k <= 0:
            raise OSError('short pread (%d/%d)' % (pos, n))
        pos += k


# ---- 会话 7（12-07）：C3NVME4 并发直读直写 + 分片校验 ------------------------------------
# 文件 = MAGIC4 + <u64 头长> + JSON 头 + 补齐到 4 KiB + 各项原始字节（每项 4 KiB 对齐，与 C3NVME3 相同布局）。
# 每项切成 DISK_PIECE（8 MiB）一片；N 个线程各写/读一段连续的片（O_DIRECT pwrite/pread，长度 4 KiB 对齐）。
# 校验：每片的真实字节（不含补齐）各算一个 64 位值（xxh3 / crc32 / sha256 截 64 位 / off），
#       头里 'pcks' 存全部片值；'sha'（名字沿用）= 对 头元数据 + 全部片值 再算一次（会话 meta 里比对它）。
# 写顺序：数据（多线程）→ fsync → 头 → fsync → 调用方原子改名。头最后写：写到一半的文件没有有效头（magic 不对）、
#       也不会被改名成正式文件，永远不会被当成有效数据。
_DISK_MAGIC4 = b'C3NVME4\n'
DISK_PIECE = int(float(ENV.get('PAITON_FN_R8_DISK_PIECE_MB', '8') or 8) * (1 << 20)) & ~(DISK_ALIGN - 1) or (8 << 20)
DISK_IO_N = max(1, int(ENV.get('PAITON_FN_R8_DISK_IO_N', '4') or 4))
DISK_CKSUM_REQ = (ENV.get('PAITON_FN_R8_DISK_CKSUM', 'auto') or 'auto').strip().lower()


def _disk_cksum_name(req=None):
    """auto → 有 xxhash 用 xxh3，否则 zlib crc32；sha256 只作调试；off = 不校验（只验结构）。"""
    r = (req or DISK_CKSUM_REQ)
    if r in ('auto', 'xxh3'):
        try:
            import xxhash                                   # noqa: F401
            return 'xxh3'
        except ImportError:
            return 'crc32' if r == 'auto' else 'crc32'
    if r in ('crc32', 'sha256', 'off'):
        return r
    return 'crc32'


def _disk_cksum_fn(name):
    if name == 'xxh3':
        import xxhash
        return lambda mv: xxhash.xxh3_64(mv).intdigest()
    if name == 'crc32':
        import zlib
        return lambda mv: zlib.crc32(mv) & 0xffffffff
    if name == 'sha256':
        import hashlib
        return lambda mv: int.from_bytes(hashlib.sha256(mv).digest()[:8], 'little')
    return lambda mv: 0


def _disk_pieces(sizes, hpad, aligned=True, piece=None):
    """[(项号, 项内偏移, 文件偏移, 写读长度, 校验长度)]。aligned：每项占 round4k(n) 字节，片长 4 KiB 对齐。"""
    piece = int(piece or DISK_PIECE)
    out = []
    off = int(hpad)
    for i, n in enumerate(sizes):
        n = int(n)
        al = _disk_round4k(n) if aligned else n
        pos = 0
        while pos < al:
            ln = min(piece, al - pos)
            out.append((i, pos, off + pos, ln, max(0, min(ln, n - pos))))
            pos += ln
        off += al
    return out


def _disk_split(npieces, nth):
    """把片按顺序切成 nth 段连续区间（每个线程顺序读写一段）。"""
    nth = max(1, min(int(nth), npieces or 1))
    q, r = divmod(npieces, nth)
    out, a = [], 0
    for t in range(nth):
        b = a + q + (1 if t < r else 0)
        out.append((a, b))
        a = b
    return out


def _disk_run_par(nth, pieces, job, stop=None):
    """nth 个线程，每个线程顺序处理一段连续的片；job(idx) 抛异常 → 收集后整体抛出。stop：事件置位时剩余片放弃。"""
    errs = []
    rngs = _disk_split(len(pieces), nth)

    def run(a, b):
        try:
            for i in range(a, b):
                if errs or (stop is not None and stop()):
                    return
                job(i)
        except Exception as e:                              # noqa: BLE001
            errs.append(e)
    if len(rngs) == 1:
        run(*rngs[0])
    else:
        ths = [threading.Thread(target=run, args=r, name='c3-nvme-io%d' % k, daemon=True)
               for k, r in enumerate(rngs)]
        for t in ths:
            t.start()
        for t in ths:
            t.join()
    if errs:
        raise errs[0]


def _disk_digest(cname, hdr_meta, pcks):
    import hashlib
    h = hashlib.sha256()
    h.update(json.dumps(hdr_meta, sort_keys=True, separators=(',', ':')).encode('utf-8'))
    h.update(cname.encode())
    for v in pcks:
        h.update(struct.pack('<Q', int(v) & 0xffffffffffffffff))
    return h.hexdigest()


def _disk_meta_for_digest(hdr):
    d = {k: hdr.get(k) for k in ('sid', 'bytes', 'sizes', 'layout', 'per_slot', 'items', 'align', 'piece')}
    if 'mmsig' in hdr:                     # 0.8.7 A：带图会话的签名也进摘要；纯文本记录不写该字段 → 摘要与改前相同
        d['mmsig'] = hdr.get('mmsig')
    return d


def _disk_write_record(path, hdr, items, spans, direct, nthreads=None, cksum=None, pause=None, timing=None):
    """写一个 C3NVME4 记录（N 路并发 pwrite，分片校验）。spans = [(memoryview, n)]，direct=True 时每项视图长度
    ≥ round4k(n)（补齐字节也在平板块内）。返回总摘要（存进会话 meta['sha'] 比对）。
    pause()：返回 True 时写线程每片之间让路（命中读盘期间暂停预写），最多等 2 s/片。不 import torch。"""
    import mmap
    nth = int(nthreads or DISK_IO_N)
    cname = _disk_cksum_name(cksum)
    fn = _disk_cksum_fn(cname)
    hdr = dict(hdr)
    hdr['ver'] = 4
    hdr['align'] = DISK_ALIGN if direct else 0
    hdr['piece'] = DISK_PIECE
    hdr['cks'] = cname
    sizes = [int(n) for _mv, n in spans]
    if len(sizes) != len(items):
        raise ValueError('items/spans 数量不符')
    npieces = len(_disk_pieces(sizes, 0, aligned=direct))
    hdr['pcks'] = ['%016x' % 0] * npieces                 # 定宽占位：头长度不随数值变
    hdr['sha'] = '0' * 64
    raw = json.dumps(hdr, sort_keys=True, separators=(',', ':')).encode('utf-8')
    hpad = _disk_round4k(16 + len(raw))
    pieces = _disk_pieces(sizes, hpad, aligned=direct)
    for (mv, n), m in zip(spans, items):
        want = _disk_round4k(n) if direct else int(n)
        if len(mv) < want:
            raise OSError('item 视图 %d < %d' % (len(mv), want))
    pck = [0] * len(pieces)
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | (_O_DIRECT if direct else 0)
    fd = os.open(path, flags, 0o600)
    t0 = time.perf_counter()
    try:
        def job(k):
            i, ioff, foff, ln, cl = pieces[k]
            if pause is not None:
                w0 = time.perf_counter()
                while pause() and time.perf_counter() - w0 < DISK_PAUSE_MAX_S:
                    time.sleep(0.005)
                if timing is not None:
                    timing['paused'] = timing.get('paused', 0.0) + (time.perf_counter() - w0)
            mv = spans[i][0]
            _disk_pwrite(fd, mv[ioff:ioff + ln], foff)
            if cname != 'off' and cl > 0:
                pck[k] = fn(mv[ioff:ioff + cl])
        _disk_run_par(nth, pieces, job)
        t1 = time.perf_counter()
        os.fsync(fd)
        hdr['pcks'] = ['%016x' % v for v in pck]
        hdr['sha'] = _disk_digest(cname, _disk_meta_for_digest(hdr), pck)
        raw2 = json.dumps(hdr, sort_keys=True, separators=(',', ':')).encode('utf-8')
        if len(raw2) != len(raw):
            raise OSError('header length drift %d != %d' % (len(raw2), len(raw)))
        hb = mmap.mmap(-1, max(DISK_ALIGN, hpad))
        hmv = memoryview(hb)
        struct.pack_into('<8sQ', hmv, 0, _DISK_MAGIC4, len(raw2))
        hmv[16:16 + len(raw2)] = raw2
        _disk_pwrite(fd, hmv[:hpad], 0)                  # 头最后写
        os.fsync(fd)
        if timing is not None:
            timing['io'] = timing.get('io', 0.0) + (t1 - t0)
            timing['fsync_hdr'] = timing.get('fsync_hdr', 0.0) + (time.perf_counter() - t1)
    finally:
        os.close(fd)
    return hdr['sha']


def _disk_read_header(path, direct):
    """只读记录头（C3NVME4；仍认 C3NVME3 头以便诊断），文件不合法抛异常。"""
    import mmap
    flags = os.O_RDONLY | (_O_DIRECT if direct else 0)
    fd = os.open(path, flags)
    try:
        hb = mmap.mmap(-1, DISK_ALIGN)
        _disk_pread(fd, memoryview(hb), 0)
        magic, ln = struct.unpack_from('<8sQ', hb, 0)
        if magic not in (_DISK_MAGIC4, _DISK_MAGIC):
            raise ValueError('magic（没有有效头：写到一半/不是本模块的文件）')
        if ln <= 0 or ln > _DISK_MAX_HEADER:
            raise ValueError('header size %d' % ln)
        hpad = _disk_round4k(16 + ln)
        if hpad > DISK_ALIGN:
            hb = mmap.mmap(-1, _disk_round4k(hpad))
            _disk_pread(fd, memoryview(hb), 0)
        hdr = json.loads(bytes(memoryview(hb)[16:16 + ln]).decode('utf-8'))
        hdr['_hpad'] = hpad
        hdr['_fsize'] = os.fstat(fd).st_size
        return hdr
    finally:
        os.close(fd)


def _disk_read_record(path, direct, make_sink, transit=None, timing=None, nthreads=None, io_ctx=None, hdr=None):
    """读一个 C3NVME4 记录。make_sink(m, n, al) -> (可写 memoryview[长度 ≥ al(直读) / n], 对象)。

    三段：① 读头、逐项建落点（make_sink 可能动平板 → 调用方持锁）；② 在 io_ctx()（调用方可借此放锁）里
    N 路并发 pread + 分片校验；③ 返回 (hdr, objs, 总摘要)。校验不符返回的摘要与写时不同（调用方判 bad）。
    transit：非直读且落点不是 4 KiB 补齐时用（旧路径；生产直读不用）。不 import torch。"""
    import contextlib
    if hdr is None:
        hdr = _disk_read_header(path, direct)
    hdr = dict(hdr)
    hpad = int(hdr.pop('_hpad', 0))
    fsize = int(hdr.pop('_fsize', 0) or 0)
    if int(hdr.get('ver') or 0) != 4:
        raise ValueError('不是 C3NVME4 记录（ver=%s）' % hdr.get('ver'))
    items = hdr.get('items') or []
    align = int(hdr.get('align') or 0)
    if direct and align != DISK_ALIGN:
        raise ValueError('直读记录 align=%d' % align)
    cname = hdr.get('cks') or 'off'
    fn = _disk_cksum_fn(cname)
    sizes = [max(0, int(m.get('n') or 0)) for m in items]
    pieces = _disk_pieces(sizes, hpad, aligned=(align == DISK_ALIGN), piece=int(hdr.get('piece') or DISK_PIECE))
    want_end = (pieces[-1][2] + pieces[-1][3]) if pieces else hpad
    if fsize and fsize < want_end:
        raise ValueError('文件短 %d < %d（写到一半）' % (fsize, want_end))
    pcks_w = [int(x, 16) for x in (hdr.get('pcks') or [])]
    if len(pcks_w) != len(pieces):
        raise ValueError('pcks 数 %d ≠ 片数 %d' % (len(pcks_w), len(pieces)))
    sinks, objs = [], []
    for m, n in zip(items, sizes):
        al = _disk_round4k(n) if align == DISK_ALIGN else n
        sink = make_sink(m, n, al)
        if sink is None:
            raise _SlabFullRead(al)
        mv, obj = sink
        need_len = al if direct else n
        if len(mv) < need_len:
            raise ValueError('sink %d < %d' % (len(mv), need_len))
        sinks.append(mv)
        objs.append(obj)
    use_transit = (not direct) and transit is not None
    if use_transit:
        nth = 1                                            # 过路缓冲只有一块：串行
    else:
        nth = int(nthreads or DISK_IO_N)
    pck = [0] * len(pieces)
    flags = os.O_RDONLY | (_O_DIRECT if direct else 0)
    fd = os.open(path, flags)
    try:
        def job(k):
            i, ioff, foff, ln, cl = pieces[k]
            mv = sinks[i]
            if direct:
                _disk_pread(fd, mv[ioff:ioff + ln], foff)
            elif use_transit and ln <= len(transit):
                tmv = memoryview(transit)[:ln]
                _disk_pread(fd, tmv, foff)
                mv[ioff:ioff + cl] = tmv[:cl]
            else:
                _disk_pread(fd, mv[ioff:ioff + cl], foff)
            if cname != 'off' and cl > 0:
                pck[k] = fn(mv[ioff:ioff + cl])
        t0 = time.perf_counter()
        with (io_ctx() if io_ctx is not None else contextlib.nullcontext()):
            _disk_run_par(nth, pieces, job)
        if timing is not None:
            timing['pread'] = timing.get('pread', 0.0) + (time.perf_counter() - t0)   # 读 + 分片校验（并发重叠）
            timing['sha'] = timing.get('sha', 0.0)
    finally:
        os.close(fd)
    if cname != 'off' and pck != pcks_w:
        bad = sum(1 for a, b in zip(pck, pcks_w) if a != b)
        return hdr, objs, 'bad:%d/%d 片校验不符' % (bad, len(pieces))
    return hdr, objs, _disk_digest(cname, _disk_meta_for_digest(hdr), pck)


# 生产路径应为 0；自测的非 torch/非连续回退才累加（probe 用它断言"HOST_GB 很小反复落盘读回不增长"）。
_DISK_MEM = {'page': 0, 'page_n': 0, 'tmp_contig': 0, 'repin_miss': 0}


def _disk_page_note(nbytes, why=''):
    """记一笔生产路径上的临时 pageable 缓冲（应当为 0；非 0 时每次打印一条普通日志）。"""
    try:
        n = int(nbytes)
    except (TypeError, ValueError):
        return
    if n <= 0:
        return
    _DISK_MEM['page'] += n
    _DISK_MEM['page_n'] += 1
    try:
        _log('C3 NVMe 临时 pageable 缓冲 %s：本次 %d 字节，累计 %.3f MiB（%d 次）' % (
            why or '-', n, _DISK_MEM['page'] / 2 ** 20, _DISK_MEM['page_n']))
    except Exception:                                              # noqa: BLE001
        pass


class _SlabFullRead(Exception):
    """rt6d 读回时平板切不出单块（strict 策略）→ 调用方保留盘上文件、冷算。"""


_DISK_BUF_FACTORY = None          # 自测可设（probe 设成自己的 Buf 类，保持 isinstance 语义）


class _DiskBuf:
    """自测用主机张量的读回替身（与原 Buf 同接口：`.v` / numel / element_size / copy_）。"""
    __slots__ = ('v',)

    def __init__(self, vals):
        self.v = list(vals)

    def numel(self):
        return len(self.v)

    def element_size(self):
        return 8

    def copy_(self, other):
        self.v = list(getattr(other, 'v', other))


def _disk_make_buf(vals):
    f = _DISK_BUF_FACTORY
    if f is not None:
        try:
            return f(vals)
        except Exception:                                          # noqa: BLE001
            pass
    return _DiskBuf(vals)


def _disk_is_tensor(o):
    return hasattr(o, 'detach') and hasattr(o, 'element_size') and hasattr(o, 'numel')


def _disk_dtype_name(dt):
    s = str(dt)
    return s[len('torch.'):] if s.startswith('torch.') else s


def _disk_item_meta(o):
    """一个主机对象的元数据（写/读共用）。不复制数据。"""
    if _disk_is_tensor(o):
        t = o.detach()
        return {'k': 't', 'n': int(t.numel()) * int(t.element_size()),
                'd': _disk_dtype_name(t.dtype), 's': [int(x) for x in tuple(t.shape)]}
    v = getattr(o, 'v', None)
    if isinstance(v, (list, tuple)):
        return {'k': 'v', 'n': 8 * len(v)}
    return {'k': 'p', 'n': len(pickle.dumps(o, protocol=4))}


def _disk_item_view(o):
    """一个主机对象的可写/可读字节视图（零拷贝优先）。
    torch 张量：detach→(必要时空转 CPU/连续)→reshape(-1)→uint8 视图→numpy memoryview；
    自测 Buf/未知对象：临时 bytes（只在自测/兜底路径出现，计入页缓存外的 Python 分配）。"""
    if _disk_is_tensor(o):
        t = o.detach()
        if getattr(getattr(t, 'device', None), 'type', 'cpu') != 'cpu':
            t = t.cpu()
            _disk_page_note(int(t.numel()) * int(t.element_size()), '张量不在主机')
        if not t.is_contiguous():
            nb = int(t.numel()) * int(t.element_size())
            t = t.contiguous()
            _DISK_MEM['tmp_contig'] += 1
            _disk_page_note(nb, '非连续张量转连续')
        import torch
        t = t.reshape(-1)
        if t.dtype != torch.uint8:
            t = t.view(torch.uint8)
        return memoryview(t.numpy())
    v = getattr(o, 'v', None)
    if isinstance(v, (list, tuple)):
        return memoryview(struct.pack('<%dd' % len(v), *[float(x) for x in v]))
    return memoryview(pickle.dumps(o, protocol=4))


def _disk_mv_for_tensor(t):
    """torch 张量 → 可写 uint8 memoryview（读回直接写进平板视图时用）。"""
    import torch
    t = t.reshape(-1)
    if t.dtype != torch.uint8:
        t = t.view(torch.uint8)
    return memoryview(t.numpy())


def _disk_sha_meta(h, m):
    """哈希里加入元数据，保证"同内容不同形状"也不会被当成同一检查点。"""
    h.update(('%s|%d|' % (m.get('k', '?'), int(m.get('n') or 0))).encode('ascii'))
    if m.get('k') == 't':
        h.update(('%s|%s;' % (m.get('d', ''), ','.join(str(int(x)) for x in (m.get('s') or [])))
                  ).encode('ascii'))
    else:
        h.update(b';')


def _disk_header_bytes(hdr):
    b = json.dumps(hdr, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return b, struct.pack('<Q', len(b)) + b


def _disk_write_all(fd, mv):
    off = 0
    n = len(mv)
    while off < n:
        k = os.write(fd, mv[off:])
        if k <= 0:
            raise OSError('short write (%d/%d)' % (off, n))
        off += k


def _disk_read_all(fd, mv, h=None):
    off = 0
    n = len(mv)
    while off < n:
        k = os.readv(fd, [mv[off:]])
        if k <= 0:
            raise OSError('short read (%d/%d)' % (off, n))
        if h is not None:
            h.update(mv[off:off + k])
        off += k


def _disk_prepare(bufs):
    """把 [[obj,…], …] 展平成 (per_slot, items, views)。views 与主机对象共享内存（零拷贝）。"""
    per_slot, items, views = [], [], []
    for lst in bufs:
        per_slot.append(len(lst))
        for o in lst:
            items.append(_disk_item_meta(o))
            views.append(_disk_item_view(o))
    return per_slot, items, views


def _disk_read_view(m, arena):
    """读回时为一个 item 准备落点：torch 张量优先进平板（slab_take_meta），否则按需 pageable。
    返回 (obj, writable_memoryview, bytes)；obj 暂为 None（'v' 读完才构造）。失败抛异常，调用方释放。"""
    n = int(m.get('n') or 0)
    if m.get('k') != 't':
        b = bytearray(max(0, n))
        return None, memoryview(b), b
    import torch
    dt = getattr(torch, m.get('d') or 'uint8', None)
    if dt is None:
        raise ValueError('dtype %r' % (m.get('d'),))
    shp = tuple(int(x) for x in (m.get('s') or []))
    if arena is not None and getattr(arena, 'r15_defer', False) and arena.slab is None:
        return None, None, None                       # R15 迟分配未完成：不回退计划外 pinned
    buf = None
    if arena is not None and arena.slab is not None:
        buf = arena.slab_take_meta(n, dt, shp)
        if buf is None and SLAB_KEEP_IN_SLAB:
            return None, None, None                       # 调用方按"保留文件、冷算"处理
    if buf is None:
        if arena is not None and (_r15_vb() is not None or SLAB_KEEP_IN_SLAB):
            try:
                arena.c['nvme_repin_miss'] = arena.c.get('nvme_repin_miss', 0) + 1
                _log('C3 NVMe 读回：平板切不出（累计 %d 次）：不新分配 pinned %d 字节' % (
                    arena.c['nvme_repin_miss'], n))
            except Exception:                                      # noqa: BLE001
                pass
            return None, None, None
        try:
            buf = torch.empty(shp, dtype=dt, pin_memory=True)
        except Exception:                                          # noqa: BLE001
            buf = torch.empty(shp, dtype=dt)
    mv = _disk_mv_for_tensor(buf)
    if len(mv) != n:
        raise ValueError('view %d != %d' % (len(mv), n))
    return buf, mv, n


def _disk_repin(bufs, arena=None, strict=False):
    """NVMe 读回的主机副本重新钉在锁页内存里（unpickle 出来的是普通页）。

    R14 rt6 第 3 处（Fable 咨询 2 §4）：**先从 pinned 平板切**（arena.slab_take，
    请求路径上零新分配、精确字节）；平板没空间才退回 `torch.empty_like(pin_memory=True)`，
    并累计计数 + 每次打印（`C3 NVMe 读回：平板切不出…累计 N 次…`；不带 `!!!`）。
    arena=None（旧调用/自测）→ 完全按 rt5 的按需分配路径。失败就原样用。
    strict=True（R14 rt5b/rt6b）：平板切不出时返回 None（调用方保留盘上文件、冷算），
    绝不在平板外分配 pinned。
    """
    out = []
    if arena is not None and getattr(arena, 'r15_defer', False) and arena.slab is None:
        return None if strict else bufs        # R15 迟分配未完成：不碰按需 pinned
    for lst in bufs:
        nl = []
        for o in lst:
            if hasattr(o, 'detach') and hasattr(o, 'element_size'):
                p = None
                if arena is not None:
                    try:
                        p = arena.slab_take(o)
                    except Exception:                              # noqa: BLE001
                        p = None
                    if p is not None:
                        try:
                            p.copy_(o)
                            nl.append(p)
                            continue
                        except Exception:                          # noqa: BLE001
                            try:
                                arena.slab_give([p])
                            except Exception:                      # noqa: BLE001
                                pass
                if p is None and strict and arena is not None and arena.slab is not None:
                    # rt5b/rt6b：策略禁止平板外 pinned → 读回失败（调用方保留盘上文件、冷算）
                    try:
                        _nb = int(o.numel()) * int(o.element_size())
                        arena.c['slab_full'] = arena.c.get('slab_full', 0) + 1
                        arena.c['slab_full_bytes'] = arena.c.get('slab_full_bytes', 0) + _nb
                        _log('C3 平板满：NVMe 读回单块切不出（%d 字节；累计 %d 次）→ 不读回'
                             '（保留文件、冷算；不在平板外分配 pinned，平板空闲 %.2f MiB）' % (
                                 _nb, arena.c['slab_full'], arena.slab_free_bytes() / 2 ** 20))
                    except Exception:                              # noqa: BLE001
                        pass
                    return None
                if p is None and arena is not None:
                    # R15 L：请求路径绝不新分配 pinned；平板切不出就保留原对象/放弃。
                    try:
                        arena.c['nvme_repin_miss'] = arena.c.get('nvme_repin_miss', 0) + 1
                        _log('C3 NVMe 读回：平板切不出（累计 %d 次）：不新分配 pinned %d 字节' % (
                            arena.c['nvme_repin_miss'], int(o.numel()) * int(o.element_size())))
                    except Exception:                          # noqa: BLE001
                        pass
            nl.append(o)
        out.append(nl)
    return out


def _mbind_plan_node(buf):
    """主机热层的锁页缓冲 mbind 到**计划里的服务节点**（设计 §4.3：节点从计划读）。

    R15 L：删掉 `_mbind_node1`（rt5 写死 node1+BIND）。没有 R15 计划时（非 R15 旧路径）
    回退到 vstra_budget 的服务节点；单节点/探测失败 → 不绑。策略 MPOL_PREFERRED，只试一次。
    """
    if _MBIND['done']:
        return _MBIND['ok']
    _MBIND['done'] = True
    try:
        if not hasattr(buf, 'data_ptr'):
            _MBIND['ok'] = False
            _log('C3 主机热层 mbind：跳过（缓冲不是 torch 张量）；不改变语义')
            return False
        p = _R15R8.get('plan') or {}
        node = ((p.get('place') or {}).get('service'))
        why = '计划 place.service'
        if node is None:
            node, why = budget_headroom_node()
        _MBIND['node'] = node
        _MBIND['why'] = why
        if node is None:
            _MBIND['ok'] = False
            _log('C3 主机热层 mbind：跳过（%s；单节点/探测失败不绑，缓冲照常可用）' % (why,))
            return False
        addr = int(buf.data_ptr())
        ln = int(buf.numel() * buf.element_size())
        ok = _mbind_preferred(addr, ln, int(node))                  # MPOL_PREFERRED，不搬页
        _MBIND['ok'] = ok
        if ok:
            _log('C3 主机热层 mbind：ok（node%s，MPOL_PREFERRED；首个缓冲 %d 字节；依据=%s）' % (
                node, ln, why))
        else:
            _log('C3 主机热层 mbind：失败→退回原分配（node%s，%s；缓冲照常可用）' % (node, why))
    except Exception as e:                                          # noqa: BLE001
        _MBIND['ok'] = False
        _log('C3 主机热层 mbind：失败→退回原分配（%r）' % (e,))
    return _MBIND['ok']


def _disk_lru_index(sessions, sid, skip_writing=False):
    """该会话在全部停车会话里的 LRU 序号（0 = 最老），跨层统一按 (last_used, sid) 排。
    skip_writing=True：正在后台写盘的会话不算（它已经是本次淘汰的对象，不能再删）。"""
    order = sorted(sessions.values(), key=lambda s: (s.last_used, s.sid))
    seq = 0
    for s in order:
        if skip_writing and (s.disk_w is not None or s.pins > 0):
            continue
        if s.sid == sid:
            return seq
        seq += 1
    return -1


class R8Core:
    """纯逻辑：停车、匹配、转交、检查点计划、按需释放、计数。块对象只要求有 .block_id / .ref_cnt / .is_null。

    适配层提供：
      pool_free(blocks)            把块还给块池（逆序由调用方保证）
      pool_get(n) -> list|None     从块池拿 n 个新块（不够返回 None）
      pool_free_count() -> int
      group_kinds: list[('attn', block_size) | ('state', None)]，下标 = KV cache 组号；
        attn  = 按位置追加的 KV（FullAttention 一类：可按 n 截断）；
        state = 每请求固定块数、内容只代表"最新位置"的状态（Mamba 的递归态、QSA 的环形缓冲）：整套转交，情形 B 要从检查点恢复
    """

    def __init__(self, group_kinds, pool_get, pool_free, pool_free_count, multi=False, xfer=None):
        self.kinds = list(group_kinds)
        self.mamba_gids = [g for g, (k, _) in enumerate(self.kinds) if k == 'state']   # 名字沿用：所有 state 组
        self.pool_get, self.pool_free, self.pool_free_count = pool_get, pool_free, pool_free_count
        self.park = None
        self.plans = {}            # rid -> {'K':int, 'dst':{gid:block}, 'src':{gid:bid}|None, 'captured':bool, 'dead':bool}
        self.restore = {}          # rid -> [(gid, src_ckpt_bid, dst_bid)]（worker 在该请求第一步前执行）
        self.installed = {}        # rid -> (case, n)（转交已完成；同一请求再次入场时保持幂等）
        self.inherit = {}          # R14：rid -> [检查点]（命中时从旧会话/旧停车摘出来，请求结束时并进新停车）
        self.call_hist = {}        # §77：rid -> 命中会话的调用记录（请求结束时并进新停车会话）
        self.call_tombs = []       # §77：被整段丢掉的会话留的"墓碑"（tokens + 调用记录，窗口内、≤64 个）
        self.deferred = []         # 下一步开头才还给块池的块（restore 拷贝的源）
        self.rmm = {}              # 0.8.7 A：rid -> 入场时的图片签名（只记带图请求；结束停车时用、并核对）
        self.c = {k: 0 for k in ('park', 'park_refused', 'hit_A', 'hit_B', 'miss', 'evict', 'drop', 'plan',
                                 'plan_nofree', 'captured', 'tokens_reused', 'restore', 'snap_tail_skip',
                                 'ckpt_drop')}
        self.lock = threading.RLock()
        self.rflags = {}           # rid -> _flags(request)（入场时记；worker 侧按步把 r8_pfdec / r8_rstat 交给覆盖层）
        self.force = set()         # R10：本步要无条件拍条件快照的 rid（调度器侧按 max_tokens 算；worker 侧读）
        # ---- C3 多会话（MULTI=1 才用；MULTI=0 下 sessions 永远空、counters 不变）
        self.multi = bool(multi and MULTI)
        self.xfer = xfer
        self.sessions = {}         # sid -> Park（停车会话）
        self.sid = 0
        self.shared = {}           # prefix_key -> {'key','K','tok','blocks','host','owner','refs','uses','last_used','skey'}
        self.host_pending = []     # 未完成的搬运：[{'h','kind','sess','consume','unpin'}]
        self.pf_plen = {}          # R13 P1b：{req_id: prompt 长度}，worker 判分块 prefill 用（结束即清）
        self.arena = None
        self.tick = 0
        self.r15 = {'frozen': False, 'pend': 0, 'off': False, 'done': 0,
                    'late': False, 'late_done': False, 'late_off': False, 'geom_done': False}
        _vb0 = _r15_vb()                                            # R15：打 PLAN-READ who=r8（有计划时）
        self.r15['late'] = _vb0 is not None
        # R12 §12：请求结束即预写回（MULTI=1 才用）。deferred（上面的块列表）与它无关：
        #   host_pending 里的 kind='pre' = 正在做的异步 D2H；完成时只标记 host_ready，不动 VRAM。
        # 只在 multi 下有意义；MULTI=0 时这些结构永远空、行为与 C1 版逐位相同。
        if self.multi:
            pin_gb, page_gb, binf = resolve_host_budget()           # R14 §19：默认 auto（vstra_budget）
            if HOST_GB > 0:                                        # P2：主机热层总上限（判据 ≤6）
                pin_gb = min(pin_gb, HOST_GB)
                page_gb = max(0.0, HOST_GB - pin_gb)
            self.arena = HostArena(pin_gb * GIB, page_gb * GIB)
            if _vb0 is not None:
                # 平板迟分配：挂上之前 pinned 额度必须为 0（禁止计划外按需分配）。
                self.arena.t['pinned']['cap'] = 0
                self.arena.r15_defer = True
            self.xfer = xfer or _NoXfer()
            if binf['fallback']:
                _log('!!! C3 主机热层：vstra_budget 不可用（%r）→ 退回 rt4 原行为 pinned %.2f + pageable %.2f GiB' % (
                    _VBUDGET_ERR if not binf.get('plan') else 'none', pin_gb, page_gb))
            else:
                r = binf.get('plan') or {}
                _log('R14 BUDGET pool=%.2f engine_other=%.2f F_judge=%.2f F_plan=%.2f'
                     ' optional_total=%.2f vision_gib=%.2f nvme_gib=%.2f c3_slab_gib=%.2f'
                     ' page_gib=%.2f fallbacks=%s notes=%s' % (
                         BUDGET_POOL_GB, float(r.get('engine_other_gib', 8.5) or 8.5),
                         float(r.get('F_judge', 0.0) or 0.0),
                         float(r.get('F_plan', r.get('F_judge', 0.0)) or 0.0),
                         float(r.get('optional_total', 0.0) or 0.0),
                         float(r.get('vision_gib', 0.0) or 0.0),
                         float(r.get('nvme_gib', 0.0) or 0.0),
                         float(r.get('c3_slab_gib', 0.0) or 0.0),
                         float(r.get('page_gib', 0.0) or 0.0),
                         '; '.join(r.get('fallbacks') or ()) or '无',
                         '; '.join(r.get('notes') or ()) or '无'))
            # R13 P1c / R14 §19 第 3 条 / rt6c：非 R15 时尽早采用读权重前的早预留平板并注册。
            # R15：平板迟分配（服务健康后由 r8 第一次 step_begin 触发），这里不分配、不注册回调。
            if _vb0 is None:
                self.arena.slab_prealloc()
            _node = (self.arena.slab_meta or {}).get('node')
            if _vb0 is not None:
                _svc = ((_R15R8['plan'] or {}).get('place') or {}).get('service')
                _node = int(_svc) if _svc is not None else None
            _node_s = ('node%d' % _node) if _node is not None else '不绑'
            _segs = max(0, int(pin_gb / max(0.01, SEG32_GIB)))
            if _vb0 is not None:
                # 第 10 条：R15 每段 32K 字节从计划读（seg32k，字节），不再用 SEG32_GIB；
                # 启动行同时打印计划值与 r8 实际使用值，两者必须相等。
                _segs, _seg_txt, _seg_bang = _r15_seg32_line(pin_gb, _R15R8['plan'])
                if _seg_bang:
                    _pg, _ug = _r15_seg32(_R15R8['plan'])
                    if _pg <= 0:
                        _log('!!! VSTRA R8 计划缺 seg32k → 拒绝 C3 主机层，可停车段数=0（不自己猜）')
                    else:
                        _log('!!! VSTRA R8 每段字节与计划不一致 计划=%.2f r8=%.2f' % (_pg, _ug))
                _lad_txt, _lad_bang = _r15_ladder_line(_R15R8['plan'])
                if _lad_bang:
                    _log('!!! VSTRA R8 %s（计划与 r8 实际不一致）' % _lad_txt)
                _log('C3 主机热层 要求=%.2f 给=%.2f 差=%.2f 节点=%s %s 迟分配：等服务健康'
                     ' 依据=BUDGET{%s}（pageable=%.2f）%s' % (
                         binf['req'], pin_gb, max(0.0, binf['req'] - pin_gb), _node_s, _seg_txt,
                         binf['basis'], page_gb, ('；' + _lad_txt) if not _lad_bang else ''))
            else:
                _log('C3 主机热层 要求=%.2f 给=%.2f 差=%.2f 节点=%s 可停车段数=%d'
                     '（按单段 32K 实测 %.2f GiB 估）依据=BUDGET{%s}（pageable=%.2f）' % (
                         binf['req'], pin_gb, max(0.0, binf['req'] - pin_gb), _node_s, _segs,
                         SEG32_GIB, binf['basis'], page_gb))
            self.c.update({k: 0 for k in ('host_offload', 'host_restore', 'host_evict', 'host_refuse',
                                         'restore_fail', 'shared_hit', 'shared_ckpt', 'xfer_wait',
                                         'pre_start', 'pre_done', 'pre_refuse',
                                         'rel_ready', 'rel_wait', 'rel_vram',
                                         'hit_wait', 'evict_wait', 'pf_wait', 'pf_wait_ms',
                                         'disk_write', 'disk_read', 'disk_evict', 'disk_bad', 'disk_bytes_w',
                                         'disk_fadv', 'msg_cut', 'msg_hit', 'ladder_keep', 'ladder_drop',
                                         'disk_pre', 'disk_pre_bytes', 'disk_pre_fail', 'disk_demote', 'disk_copy_drop',
                                         'disk_sync_w', 'disk_fail_drop', 'disk_stale_drop', 'disk_nosync_drop',
                                         'slab_evict', 'slab_full')})
            self.c['rel_wait_ms'] = 0.0
            self.c['hit_wait_ms'] = 0.0
            self.c['evict_wait_ms'] = 0.0
            self.c['pf_wait_ms'] = 0.0
            tot, avail = meminfo()
            _log('C3 多会话：MULTI=1；主机预算 pinned %.2f GiB + pageable %.2f GiB（软水位 %.0f%%）= 实际可分配 %.2f GiB；'
                 'MemAvailable %s MiB / MemTotal %s MiB；VRAM 保留 %d 段；共享锚点 ≤%d（自然步 %d）；SNAP=%s（强制关）CASE_A=0' % (
                     pin_gb, page_gb, HOST_SOFT * 100, self.arena.total_cap() / GIB,
                     avail if avail is not None else '?', tot if tot is not None else '?',
                     MULTI_VRAM, SHARED_SLOTS, NAT_MAX, SNAP_MODE))
            if HOST_GB > 0:
                _log('C3 主机热层：PAITON_FN_R8_HOST_GB=%.2f → pinned %.2f + pageable %.2f GiB'
                     '（未设时沿用 PAITON_FN_R8_HOST_PIN_GB/PAGE_GB；判据要求 ≤6）' % (
                         HOST_GB, pin_gb, page_gb))
            if RESEND_KEEP and (pin_gb < 5 or RESEND_KEEP_MAX > 1):
                # R14 P0-2：3 段 32K 同时驻留约 3.66 GiB，再加 keep/锚点余量，4 GiB 贴线（multi_3211 的
                # 5 次 FAIL）。建议 pinned 5 GiB 且每请求只保留 1 个续算检查点（语义不变，最省）。
                _log('C3 预算建议：3 段 32K 建议 PAITON_FN_R8_HOST_PIN_GB=5 且 '
                     'PAITON_FN_R8_RESEND_KEEP_MAX=1（当前 PIN=%.1f GiB MAX=%d；4 GiB 在 3 段场景贴线）' % (
                         pin_gb, RESEND_KEEP_MAX))
            if SNAP or CASE_A:
                _log('!!! MULTI=1：快照路径强制关闭（SNAP=%s CASE_A=%s；零重算快照不做）' % (SNAP_MODE, CASE_A))
            # 平板已在上面（arena 建好后立刻）预分配，这里不再重复。
            self.disk_on = False
            self.disk_dir = ''
            self.disk_cap = 0
            self.disk_used = 0
            self.disk_pending = 0
            self.disk_meta = {}
            self.disk_tokens = []
            self.disk_seq = 0
            self.disk_rate_t = time.time()
            self.disk_t0 = self.disk_rate_t
            self.disk_rate_bytes = 0
            self.disk_bytes_total = 0
            self.disk_rate_logged = False
            self.disk_lock = threading.RLock()
            self._last_disk_read = None
            self.disk_mode = 'off'
            self.disk_odirect_ok = False
            self.disk_plan = _r15_nvme_plan(_R15R8['plan']) if _vb0 is not None else None
            self.disk_transit = None
            self.disk_transit_buf = None
            self.disk_transit_bytes = 0
            if _vb0 is not None:
                # R15 L：NVMe 的 mode/dir/disk/过路缓冲全部从计划读；平板关 → NVMe 一起关。
                if self.disk_plan and _r15_nvme_allowed(_R15R8['plan']):
                    self.enable_disk(self.disk_plan['dir'], self.disk_plan['disk'] / GIB,
                                     plan=self.disk_plan)
                    atexit.register(self._disk_exit_log)
                else:
                    _log('VSTRA ITEM nvme mode=off transit=0（计划：nvme=%s c3=%s；NVMe 层依赖主机热层）' % (
                        (self.disk_plan or {}).get('mode', '无计划'),
                        (self.disk_plan or {}).get('c3', '无计划')))
            elif DISK_ON:
                self.enable_disk(DISK_DIR, DISK_GB)
                atexit.register(self._disk_exit_log)
        else:
            self.disk_on = False
            self.disk_dir = ''
            self.disk_cap = 0
            self.disk_used = 0
            self.disk_pending = 0
            self.disk_meta = {}
            self.disk_tokens = []
            self.disk_seq = 0
            self.disk_rate_t = time.time()
            self.disk_t0 = self.disk_rate_t
            self.disk_rate_bytes = 0
            self.disk_bytes_total = 0
            self.disk_rate_logged = False
            self.disk_lock = threading.RLock()
            self._last_disk_read = None
        self.tim = {} if (TIMING and self.multi) else None   # TIMING 关：None，所有计时函数立即返回
        if self.multi and (_R15R8.get('plan') or {}).get('c3geom'):
            # 起服务即核对引擎实际组几何（runner 还没出现时由第一次 step_begin 重试）
            try:
                self._r15_c3geom_check()
            except Exception as e:                              # noqa: BLE001
                _log('!!! VSTRA R8 c3geom 核对异常 %r（按不一致处理）' % (e,))
                self._r15_close_host('c3geom 核对异常')

    # ---------------------------------------------------------------- C3 排查计时（默认关）
    def _tim_start(self, rid):
        """请求入场：记住本请求开始时后台搬运队列长度。TIMING 关时不建表。"""
        if self.tim is None:
            return
        if rid not in self.tim:
            self.tim[rid] = {'q': len(self.host_pending), 'ck': 0.0, 'nck': 0,
                             'an': 0.0, 'nan': 0, 'ab': 0, 'ashn': 0, 'ashb': 0}

    def _tim_add(self, rid, key, t0, n=0, nbytes=0, shn=0, shb=0):
        """累加一项计时（key=ck 检查点保存 / an 会话与共享锚点拷主机）。t0 关时不会传进来。"""
        if self.tim is None:
            return
        ms = (time.perf_counter() - t0) * 1000.0
        t = self.tim.get(rid)
        if t is None:                                  # 请求已结束、搬运是后来才触发的：单独补一行
            _log('R8TIMING late req=%s %s_ms=%.1f n=%d mb=%.1f anchor_n=%d anchor_mb=%.1f' % (
                rid, key, ms, n, nbytes / 2 ** 20, shn, shb / 2 ** 20))
            return
        if key == 'ck':
            t['ck'] += ms
            t['nck'] += n
        else:
            t['an'] += ms
            t['nan'] += n
            t['ab'] += nbytes
            t['ashn'] += shn
            t['ashb'] += shb

    def _tim_print(self, rid):
        """请求结束：一行 R8TIMING。TIMING 关时不打。"""
        if self.tim is None:
            return
        t = self.tim.pop(rid, None)
        if t is None:
            return
        _log('R8TIMING req=%s q_start=%d ckpt_ms=%.1f ckpt_n=%d offload_ms=%.1f offload_n=%d '
             'offload_mb=%.1f anchor_n=%d anchor_mb=%.1f q_end=%d slab_miss=%d slab_miss_mb=%.3f' % (
                 rid, t['q'], t['ck'], t['nck'], t['an'], t['nan'], t['ab'] / 2 ** 20,
                 t['ashn'], t['ashb'] / 2 ** 20, len(self.host_pending),
                 (self.arena.c.get('slab_miss', 0) if self.arena else 0),
                 ((self.arena.c.get('slab_miss_bytes', 0) if self.arena else 0) / 2 ** 20)))

    # ---------------------------------------------------------------- 入场
    def on_admit(self, rid, prompt, req_flags):
        """新请求（num_computed == 0）。返回 (case, n, blocks_per_group | None)。case ∈ {'A','B',None}。
        req_flags: dict(plp=bool, resume=int|None, park=int|None)。"""
        if self.multi:
            return self._admit_multi(rid, prompt, req_flags)
        with self.lock:
            if rid in self.installed:                                  # 上次分配失败、这次重入
                case, n = self.installed[rid]
                return case, n, None
            out = (None, 0, None)
            p = self.park
            allow = req_flags.get('resume')
            msig = req_flags.get('mmsig') or ()                        # 0.8.7 A：图片签名（纯文本 ()）
            if msig:
                self.rmm[rid] = msig
            rej0 = self._mm_rej_snap()
            if p is not None and allow != 0 and (not req_flags.get('plp') or allow == 1):
                case, n = self.match(prompt, p, msig)
                if case is None:
                    self.c['miss'] += 1
                    _log('miss req=%s common=%d parked(P=%d n_end=%d K=%s)%s' % (
                        rid, common_prefix(prompt, p.tokens), p.P, p.n_end, p.K, self._mm_txt(msig, 0)))
                    if C_POLICY == 'drop':
                        self.drop('miss(policy drop)')
                else:
                    blocks, why = self._handover(p, case, n, rid)
                    if blocks is None:
                        self.drop('handover inconsistent: %s' % why)
                    else:
                        self.installed[rid] = (case, n)
                        self.c['hit_' + case[0]] = self.c.get('hit_' + case[0], 0) + 1
                        self.c['tokens_reused'] += n
                        _hitck = next((c for c in self.inherit.get(rid, ()) if c.get('K') == n), None)
                        if _hitck:
                            self.c['keep_hit'] = self.c.get('keep_hit', 0) + 1
                        _log('hit %s req=%s n=%d prompt=%d (from %s; recompute %d; parked tokens %d K=%s n_end=%d snapP=%s%s)%s' % (
                            'A' if case[0] in 'AS' else case, rid, n, len(prompt), p.rid, len(prompt) - n,
                            len(p.tokens), p.K, p.n_end, p.snapP,
                            '；用的是保留的旧检查点 K=%d' % n if (_hitck and _hitck.get('keep')) else '',
                            self._mm_txt(msig, n)))
                        out = (case, n, blocks)
            if msig or self._mm_rej_snap() != rej0:
                self._mm_admit_log(rid, msig, out[1], rej0)
            self._maybe_plan(rid, prompt, req_flags, start=out[1])
            return out

    # ---------------------------------------------------------------- 0.8.7 A：图片签名的计数 / 日志
    _MM_REJ = ('mm_rej_sess', 'mm_rej_shared', 'mm_rej_span')

    def _mm_rej_snap(self):
        return tuple(self.c.get(k, 0) for k in self._MM_REJ)

    def _mm_inc(self, key):
        self.c[key] = self.c.get(key, 0) + 1

    def _mm_txt(self, msig, n):
        """命中/未命中/停车行的后缀：纯文本请求返回空串（日志与改前逐字相同）。"""
        if not msig:
            return ''
        return '；带图 %d 张（K 前 %d 张）' % (len(msig), len(mm_before(msig, n))) if n else '；带图 %d 张' % len(msig)

    def _mm_admit_log(self, rid, msig, n, rej0):
        """每个带图请求入场一行（不按步刷屏）；纯文本请求只在真的发生了签名拒绝时才打。"""
        r1 = self._mm_rej_snap()
        d = [a - b for a, b in zip(r1, rej0)]
        if not msig and not any(d):
            return
        if msig:
            self._mm_inc('mm_hit' if n else 'mm_miss')
        _log('VSTRA R8 mmsig req=%s imgs=%d result=%s n=%d before=%d rej_sess=%d rej_shared=%d rej_span=%d '
             '（累计 hit=%d miss=%d rej_sess=%d rej_shared=%d rej_span=%d rej_host=%d rej_disk=%d plan_drop=%d）' % (
                 rid, len(msig), 'hit' if n else 'miss', n, len(mm_before(msig, n)) if n else 0, d[0], d[1], d[2],
                 self.c.get('mm_hit', 0), self.c.get('mm_miss', 0), r1[0], r1[1], r1[2],
                 self.c.get('mm_rej_host', 0), self.c.get('mm_rej_disk', 0), self.c.get('mm_plan_drop', 0)))

    def _finish_mmsig(self, rid, req_flags):
        """停车用的签名：入场时记的为准（结束时 mm_features 若被清空也不会把带图会话当纯文本停）；
        两边都有却不同 → None（调用方不停车）。纯文本：两次 dict 查找，返回 ()。"""
        a = self.rmm.pop(rid, None)
        b = tuple(req_flags.get('mmsig') or ())
        if a is None:
            return b
        if b and b != a:
            return None
        return a

    # ---------------------------------------------------------------- C3 多会话（MULTI=1）
    def _keep_pick(self, ckpts, n):
        """R14：可从旧停车/旧会话继承的私有检查点（K <= 续算点 n，已拍，有设备块或主机副本）。
        GEOBACK=1（仅 MULTI=1）：完整几何退避——所有 K<=n 的私有检查点都摘出来，请求结束时由
        _ladder_merge 按绝对桶阶梯裁到 <=GEOM_MAX（取代 RESEND_KEEP 的最小版）。
        GEOBACK=0：rt3 的 RESEND_KEEP 最小版，按 K 从大到小取前 RESEND_KEEP_MAX 个。
        状态/KV 只覆盖 [0,K)，与后续生成无关，所以复用它安全；共享锚点是别的前缀、不继承。"""
        if GEOBACK and self.multi:
            out = []
            for ck in (ckpts or ()):
                K = ck.get('K') or 0
                if not K or K > n or ck.get('skey') or ck.get('captured') is False:
                    continue
                if not (ck.get('blocks') or ck.get('host')):
                    continue
                out.append(ck)
            out.sort(key=lambda c: -int(c.get('K') or 0))
            return out
        if not RESEND_KEEP:
            return []
        out = []
        for ck in (ckpts or ()):
            K = ck.get('K') or 0
            if not K or K > n or ck.get('skey') or ck.get('captured') is False:
                continue
            if not (ck.get('blocks') or ck.get('host')):
                continue
            out.append(ck)
        out.sort(key=lambda c: -int(c.get('K') or 0))
        return out[:RESEND_KEEP_MAX]

    def _detach_keep(self, sess, n, rid):
        """R14：把要继承的检查点从源停车/会话里摘出来（不释放块/主机槽），登记到 self.inherit[rid]，
        并打一行日志。返回摘出的列表。源会话随后 _forget_session 不会再碰它们。"""
        keep = self._keep_pick(getattr(sess, 'ckpts', None), n)
        if not keep:
            return []
        ks = {id(c) for c in keep}
        sess.ckpts = [c for c in (getattr(sess, 'ckpts', None) or ()) if id(c) not in ks]
        for c in keep:
            c['keep'] = True
        self.inherit.setdefault(rid, []).extend(keep)
        self.c['resend_keep'] = self.c.get('resend_keep', 0) + len(keep)
        _log('R14 重发保留 req=%s 源=%s K=%s（%d 个；续算点 n=%d）' % (
            rid, getattr(sess, 'rid', None), [c.get('K') for c in keep], len(keep), n))
        return keep

    def _free_kept(self, kept):
        """R14：释放继承来的检查点（设备块还池、主机槽还给 arena）。"""
        for ck in (kept or ()):
            bl = list((ck.get('blocks') or {}).values())
            if bl:
                self.pool_free(bl)
            ck['blocks'] = {}
            if self.arena is not None:
                for slot in (ck.get('host') or {}).values():
                    self.arena.free(slot)
            ck['host'] = None

    def _inherit_free(self, rid):
        """R14：请求没有停车时释放继承来的检查点（self.inherit 里的那一份）。"""
        self._free_kept(self.inherit.pop(rid, ()) or ())

    def _ladder_merge(self, rid, ckpts):
        """R14 B2-W4 GEOBACK=1：合并"新拍的检查点"与"继承来的检查点"，按几何阶梯裁剪。

        · 同 K 去重（新拍的优先：它的状态来自本请求，链更近）；
        · 新拍的检查点无条件保留（C1 最近 <=3 个在显存里，不进 select 的淘汰面）；
        · 继承来的（纯主机或旧设备块）按 ladder_select 的绝对桶阶梯保留，总数 <=GEOM_MAX；
        · 丢弃的继承检查点把设备块/主机槽还回去（不碰共享锚点）。
        GEOBACK=0 时原样返回（逐位回到 rt3）。"""
        if not GEOBACK or not ckpts:
            return ckpts
        idx, ordered, dups = {}, [], []
        for c in ckpts:
            try:
                K = int(c.get('K') or 0)
            except (TypeError, ValueError):
                continue
            if not K:
                continue
            if K in idx:
                j = idx[K]
                if ordered[j].get('keep') and not c.get('keep'):
                    dups.append(ordered[j])      # 旧的主机检查点让位给新拍的
                    ordered[j] = c
                elif c.get('keep'):
                    dups.append(c)               # 重复的继承检查点：释放它的主机槽/设备块
                continue
            idx[K] = len(ordered)
            ordered.append(c)
        keepk = set(ladder_select([int(c['K']) for c in ordered], GEOM_I, GEOM_MAX))
        out, drop = [], list(dups)
        for c in ordered:
            if c.get('keep') and int(c['K']) not in keepk:
                drop.append(c)
            else:
                out.append(c)
        while len(out) > GEOM_MAX:                       # 理论上只有"继承的"会被裁；兜底
            victim = next((c for c in out if c.get('keep')), None)
            if victim is None:
                break
            out.remove(victim)
            drop.append(victim)
        if drop:
            self._free_kept(drop)
        _log('C3 阶梯 req=%s 保留 K=%s 丢弃 K=%s（候选 %d，上限 %d，I=%d）' % (
            rid, [c.get('K') for c in out], [c.get('K') for c in drop],
            len(ordered), GEOM_MAX, GEOM_I))
        self.c['ladder_keep'] = self.c.get('ladder_keep', 0) + len(out)
        self.c['ladder_drop'] = self.c.get('ladder_drop', 0) + len(drop)
        return out

    def _ck_host_full(self, ck):
        """私有检查点的主机副本是否已覆盖全部 state 组（是 → 预写回不重复 D2H 它）。"""
        if not self.mamba_gids:
            return False
        h = ck.get('host') or {}
        return all(g in h for g in self.mamba_gids)

    def _admit_multi(self, rid, prompt, req_flags):
        with self.lock:
            self.tick += 1
            self._tim_start(rid)
            if rid in self.installed:                                  # 上次分配失败、这次重入
                case, n = self.installed[rid]
                return case, n, None
            out = (None, 0, None)
            self._last_disk_read = None
            allow = req_flags.get('resume')
            msig = req_flags.get('mmsig') or ()                        # 0.8.7 A：图片签名（纯文本 ()）
            if msig:
                self.rmm[rid] = msig
            rej0 = self._mm_rej_snap()
            if allow != 0 and (not req_flags.get('plp') or allow == 1):
                hit = self._match_multi(prompt, msig)
                if hit is not None and getattr(hit[2], 'disk', None) is not None:
                    # P2：命中 NVMe 上的会话 → 先读回主机槽（校验和）；失败当未命中、冷算。
                    if not self._disk_read(hit[2]):
                        hit = None
                if hit is None:
                    self.c['miss'] += 1
                    # 诊断最多 common 只在 DEBUG 下算：它对每个停车会话各做一次 O(P) 的逐 token 比较，
                    # 是"不停车请求也要付"的唯一 O(会话数×P) 路径（C3 首轮开销排查）。
                    cm = max([common_prefix(prompt, s.tokens) for s in self.sessions.values()] or [0]) if DEBUG else -1
                    _log('miss req=%s common=%s 多会话=%d（PARKED %d；共享锚点 %d）%s' % (
                        rid, cm if cm >= 0 else '?', len(self.sessions),
                        sum(1 for s in self.sessions.values() if s.state == 'PARKED'), len(self.shared),
                        self._mm_txt(msig, 0)))
                    self._calls_from_tomb(rid, prompt)
                    if C_POLICY == 'drop':
                        self._drop_lru('miss(policy drop)')
                else:
                    case, n, sess, ck = hit
                    # R12 §12：命中用显存那份，不用换回；但预写回还在途时必须先等它读完，
                    # 否则新请求续算会改写正被 D2H 拷贝的块（主机副本也就坏了）。
                    self._await_pre(sess)
                    if ck.get('skey'):                              # 共享锚点：KV/状态都复制，源会话不动
                        th0 = time.perf_counter()
                        blocks = self._copy_in(sess, ck, n, rid, consume=False, msig=msig)
                        h2d_ms = (time.perf_counter() - th0) * 1000.0
                        how = '共享锚点 %s' % ck['skey'][:8]
                    elif sess.vram and ck.get('blocks'):            # 同会话私有检查点：整块转交（C1 路径）
                        th0 = time.perf_counter()
                        blocks = self._handover_b(sess, n, rid)
                        h2d_ms = (time.perf_counter() - th0) * 1000.0
                        how = '私有检查点（转交）'
                    else:                                           # 主机驻留会话/继承来的主机检查点：从主机拷回，源会话随后作废
                        th0 = time.perf_counter()
                        blocks = self._copy_in(sess, ck, n, rid, consume=True, msig=msig)
                        h2d_ms = (time.perf_counter() - th0) * 1000.0
                        how = '主机 %s' % ('KV+检查点' if sess.host_kv else '检查点')
                    if ck.get('keep'):
                        how += '；用的是保留的旧检查点 K=%d' % n
                        self.c['keep_hit'] = self.c.get('keep_hit', 0) + 1
                    if ck.get('skey') and (self.shared.get(ck['skey']) or {}).get('msg'):
                        how += '；消息边界锚点'
                        self.c['msg_hit'] = self.c.get('msg_hit', 0) + 1
                    dk = self._last_disk_read
                    if dk is not None and dk.get('ok'):
                        _log('C3 NVMe 读回 sid=%s 字节=%d 读=%.1fms GiB/s=%.2f H2D=%.1fms 校验=ok 盘占用=%.2fGiB' % (
                            dk['sid'], dk['bytes'], dk['ms'], dk['gbs'], h2d_ms,
                            self.disk_used / GIB))
                        # 窗 7 只记录：命中耗时含淘汰写盘；三段分开（evict=把占位会话落盘腾平板）
                        _log('VSTRA NVMEHIT sid=%s bytes=%d total_ms=%.1f evict_write_ms=%.1f pread_ms=%.1f '
                             'sha_ms=%.1f h2d_ms=%.1f unlocked_ms=%.1f io_n=%d cks=%s sync_w=%d' % (
                                 dk['sid'], dk['bytes'], dk['ms'], dk.get('evict_ms', 0.0),
                                 dk.get('pread_ms', 0.0), dk.get('sha_ms', 0.0), h2d_ms,
                                 dk.get('unlocked_ms', 0.0), DISK_IO_N, _disk_cksum_name(), dk.get('sync_w', 0)))
                    if blocks is None:
                        self.c['restore_fail'] += 1
                        _log('!!! C3 恢复失败 req=%s n=%d sid=%s → 冷算' % (rid, n, sess.sid))
                    else:
                        self.installed[rid] = (case, n)
                        self.c['hit_' + case[0]] = self.c.get('hit_' + case[0], 0) + 1
                        self.c['tokens_reused'] += n
                        if ck.get('skey'):
                            self.c['shared_hit'] += 1
                            self.shared[ck['skey']]['uses'] += 1
                            self.shared[ck['skey']]['last_used'] = self.tick
                        sess.uses += 1
                        sess.last_used = self.tick
                        sess.t_call = time.time()
                        sess.t_calls = _calls_add(getattr(sess, 't_calls', None), rid, sess.t_call)
                        self.call_hist[rid] = list(sess.t_calls)
                        _log('hit %s req=%s n=%d prompt=%d (from %s sid=%s; %s; recompute %d; parked tokens %d)%s' % (
                            case, rid, n, len(prompt), sess.rid, sess.sid, how, len(prompt) - n, len(sess.tokens),
                            self._mm_txt(msig, n)))
                        out = (case, n, blocks)
            if msig or self._mm_rej_snap() != rej0:
                self._mm_admit_log(rid, msig, out[1], rej0)
            if out[0] is None:
                # R12 §12：没有命中、又需要显存 → 释放预写回会话的显存块。主机副本已完成的直接还
                # （零拷贝），还在途的只等剩下那部分（_release_for_need 按 LRU、先挑已完成的）。
                need = self._need_blocks(len(prompt))
                if self.pool_free_count() < need:
                    self._release_for_need(need)
            self._maybe_plan(rid, prompt, req_flags, start=out[1])
            return out

    def _match_multi(self, prompt, msig=()):
        """跨所有 PARKED 会话与共享锚点表取最大 K（K <= 公共前缀且 K < 新提示词长度，至少重算 1 个）。
        搬运中的会话（PARKING / RESTORING / EVICTING）不参与。返回 (case, n, sess, ck) 或 None。
        0.8.7 A：msig = 新请求的图片签名。候选 K 在逐 token 通过、且会改善当前最优时，再要求
        mm_check(新, 记录, K) 通过（K 前的图逐项相同、K 不在图内部）；不通过的候选跳过并计数
        （mm_rej_sess / mm_rej_shared / mm_rej_span），自然退到更早且合法的检查点，都没有就 miss。
        纯文本新请求 + 纯文本记录：只多一次空元组判断，结果与改前逐位相同。"""
        L = len(prompt)
        best = (None, 0, None, None)
        STAT['match'] += 1
        STAT['scan_sess'] += len(self.sessions)
        STAT['scan_shared'] += len(self.shared)
        # 首轮开销（2026-12-02）：提示词只转一次 int64 数组，会话/锚点各缓存一份；旧写法每次 common_prefix
        # 都把 16K/32K 的提示词重新 asarray 一遍（18 会话 + 8 锚点 ≈ 26 次拷贝、40 ms 级）。
        pa, np = prompt, None
        try:
            import numpy as _np
            np = _np
            pa = _np.asarray(prompt, dtype=_np.int64)
        except ImportError:                                              # pragma: no cover
            pass
        for s in list(self.sessions.values()):
            if s.state != 'PARKED':
                continue
            t = s.toknp
            if t is None and np is not None:
                t = np.asarray(s.tokens, dtype=np.int64)
                s.toknp = t
            c = common_prefix(pa, t if t is not None else s.tokens)
            ssig = getattr(s, 'mmsig', ())
            for ck in (s.ckpts or ()):
                K = ck.get('K') or 0
                if not K or ck.get('skey') or ck.get('captured') is False:
                    continue
                if K < CKPT_MIN or L <= K or c < K:
                    continue
                if K > best[1]:
                    if msig or ssig:
                        why = mm_check(msig, ssig, K)
                        if why is not None:
                            self._mm_inc('mm_rej_span' if why == 'span' else 'mm_rej_sess')
                            continue
                    best = ('B', K, s, ck)
        for key, sh in list(self.shared.items()):
            K = sh['K']
            if K < CKPT_MIN or L <= K:
                continue
            owner = self.sessions.get(sh['owner'])
            if owner is None or owner.state != 'PARKED':            # 源会话必须可读（VRAM/主机/NVMe）
                continue
            on_disk = getattr(owner, 'disk', None) is not None
            if not on_disk and not (sh.get('host') or sh.get('blocks')):
                continue
            if not on_disk and not owner.vram and not owner.host_kv:
                continue
            t = sh.get('toknp')
            if t is None and np is not None:
                t = np.asarray(sh['tok'], dtype=np.int64)
                sh['toknp'] = t
            if common_prefix(pa, t if t is not None else sh['tok']) < K:
                continue
            if K > best[1] or (K == best[1] and best[2] is not owner):
                hsig = sh.get('mmsig') or ()
                osig = getattr(owner, 'mmsig', ())
                if msig or hsig or osig:
                    # 锚点自己的签名 + KV 源（owner 会话）的签名都要对得上：attn KV 是从 owner 拷的。
                    why = mm_check(msig, hsig, K)
                    if why is None and mm_before(osig, K) != hsig:
                        why = 'sig'
                    if why is not None:
                        self._mm_inc('mm_rej_span' if why == 'span' else 'mm_rej_shared')
                        continue
                best = ('B', K, owner, sh)                          # 同 K 时共享锚点优先
        return best if best[0] else None

    def _alloc_out(self, n):
        """按 n 个 token 申请新请求的块：attn ceil(n/bs)，state 每组 1 块。失败返回 None（已申请的还池）。"""
        out = []
        for g, (kind, bs) in enumerate(self.kinds):
            want = -(-n // bs) if kind == 'attn' else 1
            bl = self.pool_get(want)
            if not bl:
                if out:
                    self.pool_free(list(reversed([b for gg in out for b in gg])))
                return None
            out.append(list(bl))
        return out

    def _copy_in(self, sess, ck, n, rid, consume, msig=()):
        """从会话/共享锚点把 [0,n) 的 KV 与检查点状态复制到新块（不共享可写块）。
        consume=True：源会话本次作废（槽在 H2D 完成后才释放）；False：源保持不动（只加 pin / 共享引用）。
        0.8.7 A：主机层回迁 / 锚点复制的"使用前校验"——KV 源会话（共享锚点时是 owner）与锚点本身的
        K 前图签名必须与新请求一致，否则不拷（mm_rej_host，返回 None → 调用方冷算）。正常情况下
        _match_multi 已挡住，这里防的是"匹配之后 owner 被换 / 会话对象被复用"一类的不一致。"""
        ssig = getattr(sess, 'mmsig', ())
        hsig = (ck.get('mmsig') or ()) if ck.get('skey') else ssig
        if msig or ssig or hsig:
            why = mm_check(msig, ssig, n) or mm_check(msig, hsig, n)
            if why is not None:
                self._mm_inc('mm_rej_host')
                _log('VSTRA R8 mmsig host-reject req=%s sid=%s n=%d why=%s 新=%d 张 源=%d 张（累计 %d）→ 不拷，冷算' % (
                    rid, getattr(sess, 'sid', None), n, why, len(mm_before(msig, n)),
                    len(mm_before(ssig, n)), self.c.get('mm_rej_host', 0)))
                return None
        out = self._alloc_out(n)
        if out is None:
            return None
        dev_ops, host_ops = [], []
        src_h = ck.get('host') or {}
        src_b = ck.get('blocks') or {}
        for g in self.mamba_gids:
            if g in src_h:
                host_ops.append((g, src_h[g], _bid(out[g][0])))
            elif g in src_b:
                dev_ops.append((g, _bid(src_b[g]), _bid(out[g][0])))
            else:
                self.pool_free(list(reversed([b for gg in out for b in gg])))
                return None
        unpin = None
        if sess.vram and sess.blocks:
            for g, (kind, bs) in enumerate(self.kinds):
                if kind != 'attn':
                    continue
                need = len(out[g])
                if len(sess.blocks[g]) < need:
                    self.pool_free(list(reversed([b for gg in out for b in gg])))
                    return None
                dev_ops += [(g, _bid(sess.blocks[g][i]), _bid(out[g][i])) for i in range(need)]
            if not consume:
                sess.pins += 1
                unpin = sess
        else:
            for g, (kind, bs) in enumerate(self.kinds):
                if kind != 'attn':
                    continue
                slots = (sess.host_kv or {}).get(g) or []
                need = len(out[g])
                if len(slots) < need:
                    self.pool_free(list(reversed([b for gg in out for b in gg])))
                    return None
                host_ops += [(g, slots[i], _bid(out[g][i])) for i in range(need)]
            if not consume:                                   # H2D 还在读源槽：期间不许淘汰/下放该会话
                sess.pins += 1
                unpin = sess
        h = None
        if host_ops:
            try:
                h = self.xfer.restore_host(host_ops, self.arena, 'restore rid=%s sid=%s' % (rid, sess.sid))
            except Exception as e:                                      # noqa: BLE001
                _log('!!! C3 restore_host 失败（rid=%s sid=%s）：%r' % (rid, sess.sid, e))
                h = None
            if h is None:
                self.pool_free(list(reversed([b for gg in out for b in gg])))
                return None
        self.restore[rid] = (dev_ops, [], h, unpin)
        self.c['restore'] += 1
        skey = ck.get('skey')
        if skey and skey in self.shared:
            self.shared[skey]['refs'] += 1              # 本次 H2D/设备拷贝期间不许淘汰该共享锚点
        if consume:
            sess.state = 'RESTORING'                                  # 拷完之前不再被匹配
            if RESEND_KEEP:                                      # R14：留下续算用的那个检查点（主机槽不释放）
                self._detach_keep(sess, n, rid)
            if sess.vram and sess.blocks:                        # 同会话但检查点只在主机：KV 设备块用完后下一步还池
                self.deferred += [b for g in sess.blocks for b in g]
                sess.blocks = None
            self.host_pending.append({'h': h, 'kind': 'res', 'sess': sess, 'consume': True,
                                      'unpin': None, 'shared': skey})
        elif h is not None or unpin is not None or skey:
            self.host_pending.append({'h': h, 'kind': 'res', 'sess': sess, 'consume': False,
                                      'unpin': unpin, 'shared': skey})
        return out

    def _handover_b(self, sess, n, rid):
        """同会话私有检查点：整块转交（C1 语义）。会话随后从多会话表移除。"""
        if not sess.blocks or len(sess.blocks) != len(self.kinds):
            return None
        ck = next((c for c in (sess.ckpts or ()) if c.get('K') == n and c.get('blocks')), None)
        if ck is None:
            return None
        out, extra = [], []
        for g, (kind, bs) in enumerate(self.kinds):
            bl = list(sess.blocks[g])
            if kind == 'attn':
                need = -(-n // bs)
                if len(bl) < need:
                    return None
                extra += bl[need:]
                bl = bl[:need]
            elif not bl:
                return None
            out.append(bl)
        src = ck['blocks']
        if set(src) != set(self.mamba_gids):
            return None
        self._detach_keep(sess, n, rid)                       # R14：源块不释放、不重拍
        hold = [b for c in (sess.ckpts or ()) for b in (c.get('blocks') or {}).values()] + snap_blocks(sess.snap)
        self.restore[rid] = ([(g, _bid(src[g]), _bid(out[g][0])) for g in self.mamba_gids], hold, None)
        self.c['restore'] += 1
        if extra:
            self.pool_free(list(reversed(extra)))
        self._forget_session(sess, consumed=True)
        return out

    def _register_shared(self, sess):
        """把本会话拍到的 shared@K 检查点登记进共享锚点表（同一前缀只存一份，只加 refs）。"""
        for ck in (sess.ckpts or ()):
            name = ck.get('name') or ''
            if not (name.startswith('shared@') or name.startswith('msg@')) or not ck.get('blocks'):
                continue
            K = ck['K']
            is_msg = name.startswith('msg@')
            ssig = getattr(sess, 'mmsig', ())
            bsig = mm_before(ssig, K)                                  # 0.8.7 A：锚点只认 K 前的图
            # 哈希在 _maybe_plan 里按"免切位置"算一次（ck['skey']，已含 K 前图签名）；这里只兜底旧调用方，
            # 同一个锚点绝不重复哈希。
            key = ck.get('skey') or prefix_key(sess.tokens, K, mm=ssig)
            ck['skey'] = key
            sh = self.shared.get(key)
            if sh is not None and sh['K'] == K and (sh.get('host') or sh.get('blocks')):
                if tuple(sess.tokens[:K]) != sh['tok'] or (sh.get('mmsig') or ()) != bsig:
                    ck.pop('skey', None)                               # 哈希碰撞 → 不当共享（保留私有块）
                    continue
                self.pool_free(list(ck['blocks'].values()))
                ck['blocks'] = {}
                sh['refs'] += 1
                sh['last_used'] = self.tick
            else:
                sh = {'key': key, 'skey': key, 'K': K, 'tok': tuple(sess.tokens[:K]),
                      'blocks': dict(ck['blocks']), 'host': None, 'owner': sess.sid,
                      'refs': 1, 'uses': 0, 'last_used': self.tick, 'msg': is_msg, 'mmsig': bsig}
                self.shared[key] = sh
                ck['blocks'] = {}
                self.c['shared_ckpt'] += 1
                if is_msg:
                    self.c['msg_cut'] = self.c.get('msg_cut', 0) + 1
                    _log('C3 消息边界锚点 key=%s K=%d 首切=1（sid=%s；表内 %d 个；blocks=%d host=%d refs=%d owner=%s）' % (
                        key[:8], K, sess.sid, len(self.shared), len(sh.get('blocks') or {}),
                        len(sh.get('host') or {}), int(sh.get('refs') or 0), sh.get('owner')))
                else:
                    _log('C3 共享锚点 key=%s K=%d（sid=%s；表内 %d 个；blocks=%d host=%d refs=%d owner=%s）' % (
                        key[:8], K, sess.sid, len(self.shared), len(sh.get('blocks') or {}),
                        len(sh.get('host') or {}), int(sh.get('refs') or 0), sh.get('owner')))
        self._trim_shared()

    def _trim_shared(self):
        """共享锚点表上限：无人引用（refs<=0 或 owner 消失）的按 LRU 丢，保留最近 SHARED_MAX 个。"""
        if SHARED_MAX <= 0:
            return
        idle = [(sh.get('last_used', 0), k) for k, sh in self.shared.items()
                if (sh.get('owner') is None or sh['refs'] <= 0) and not sh.get('_dead_blocks')]
        idle.sort()
        while len(self.shared) > SHARED_MAX and idle:
            _, k = idle.pop(0)
            sh = self.shared.pop(k, None)
            if sh:
                for slot in (sh.get('host') or {}).values():
                    self.arena.free(slot)
                for b in (sh.get('blocks') or {}).values():
                    self.pool_free([b])
                _log('C3 共享锚点淘汰 key=%s K=%d' % (k[:8], sh['K']))

    def _shared_idle(self, sh):
        """R14 P0-1：可回收的无主共享锚点 = 没有在途引用（refs<=0）且 owner 已消失（不在多会话表）。
        refs>0 的锚点可能正被 H2D 读取；_dead_blocks 是等 D2H 完成才还的块——两者都绝不动。"""
        if not sh or sh.get('_dead_blocks'):
            return False
        if int(sh.get('refs') or 0) > 0:
            return False
        own = sh.get('owner')
        return own is None or own not in self.sessions

    def _shared_ledger(self):
        """R14 P1-3：锚点账（每个锚点一行字段）：key/K/blocks/host/refs/owner。"""
        if not ANCHOR_LOG:
            return ''
        rows = []
        for k, sh in sorted(self.shared.items(), key=lambda kv: (kv[1].get('last_used', 0), kv[0])):
            rows.append('%s K=%d blocks=%d host=%d refs=%d owner=%s' % (
                k[:8], int(sh.get('K') or 0), len(sh.get('blocks') or {}), len(sh.get('host') or {}),
                int(sh.get('refs') or 0), sh.get('owner')))
        return '；'.join(rows)

    def _evict_idle_shared(self, need=0, room=None, base=None):
        """R14 P0-1/P0-2：回收无主共享锚点（不受 SHARED_MAX 限制）。need>0 时够用即停。
        返回 (释放的设备块数, 从 room 口径释放的字节数)。"""
        room = room or self.arena.room
        base = room() if base is None else base
        freed = 0
        nblk = 0
        idle = sorted((sh.get('last_used', 0), k) for k, sh in self.shared.items() if self._shared_idle(sh))
        for _, k in idle:
            if need and base + freed >= need:
                break
            sh = self.shared.pop(k, None)
            if sh is None:
                continue
            hb = 0
            for slot in (sh.get('host') or {}).values():
                self.arena.free(slot)
                hb += 1
            bb = list((sh.get('blocks') or {}).values())
            if bb:
                self.pool_free(bb)
            nblk += len(bb)
            freed = room() - base
            self.c['shared_reclaim'] = self.c.get('shared_reclaim', 0) + 1
            if ANCHOR_LOG:
                _log('C3 共享锚点回收 key=%s K=%d（无主；blocks=%d host=%d refs=%d owner=%s；表内剩 %d 个）' % (
                    k[:8], int(sh.get('K') or 0), len(bb), hb, int(sh.get('refs') or 0),
                    sh.get('owner'), len(self.shared)))
            else:
                _log('C3 共享锚点回收 key=%s K=%d（无主；blocks=%d host=%d）' % (
                    k[:8], int(sh.get('K') or 0), len(bb), hb))
        return nblk, freed

    def _reclaim_orphan_keep(self):
        """R14 P0-1：回收无主的 R14 保留检查点（inherit 里 rid 已不在 installed/plans/多会话表）。
        仍属于活请求的 keep 绝不动。返回释放的设备块数。"""
        if not RESEND_KEEP or not self.inherit:
            return 0
        live = set(self.installed) | {rid for rid, pl in self.plans.items() if not pl.get('dead')}
        live |= {s.rid for s in self.sessions.values()}
        n = 0
        for rid in list(self.inherit.keys()):
            if rid in live:
                continue
            kept = self.inherit.pop(rid, ()) or ()
            before = sum(len(c.get('blocks') or {}) for c in kept)
            self._free_kept(kept)
            n += before
            _log('C3 回收 R14 保留检查点 req=%s（无主；%d 个检查点 %d 块）' % (rid, len(kept), before))
        return n

    def _forget_session(self, sess, consumed=False):
        """会话作废（转交 / 恢复完成 / 淘汰）：释放主机槽与共享引用，不碰已转交给请求的块。"""
        if getattr(sess, 'disk_copy', None) is not None:
            self._disk_drop_copy(sess, '会话作废（命中/转交）')
        if sess.host_kv:
            for slots in sess.host_kv.values():
                for slot in slots:
                    self.arena.free(slot)
            sess.host_kv = None
        for ck in (sess.ckpts or ()):
            for slot in (ck.get('host') or {}).values():
                self.arena.free(slot)
            ck['host'] = None
        keys = {c.get('skey') for c in (sess.ckpts or ()) if c.get('skey')}
        for key in keys:
            sh = self.shared.get(key)
            if sh is not None:
                sh['refs'] = max(0, sh['refs'] - 1)
                if sh.get('owner') == sess.sid:
                    sh['owner'] = None
                    for cand in self.sessions.values():           # 换一个同前缀的停车会话当 KV 源
                        K = sh['K']
                        if cand is sess:
                            continue
                        if (cand.state == 'PARKED' and len(cand.tokens) >= K and tuple(cand.tokens[:K]) == sh['tok']
                                and mm_before(getattr(cand, 'mmsig', ()), K) == (sh.get('mmsig') or ())):
                            # 0.8.7 A：新 owner 的 KV 要当锚点的 attn 源 → K 前的图也必须相同
                            sh['owner'] = cand.sid
                            break
                # R14 P0-1：命中消费后 refs 归零且无 owner 的锚点，host 槽与设备块立即回收。
                # 以前只有 _drop_session 才做，consume 路径（_copy_in consume=True）会永久占着。
                if (CONSUME_FREE_SHARED and int(sh.get('refs') or 0) <= 0
                        and sh.get('owner') is None and not sh.get('_dead_blocks')):
                    self.shared.pop(key, None)
                    hb = 0
                    for slot in (sh.get('host') or {}).values():
                        self.arena.free(slot)
                        hb += 1
                    bb = list((sh.get('blocks') or {}).values())
                    if bb:
                        self.pool_free(bb)
                    sh['host'], sh['blocks'] = None, {}
                    self.c['shared_reclaim'] = self.c.get('shared_reclaim', 0) + 1
                    if ANCHOR_LOG:
                        _log('C3 共享锚点释放（consume）key=%s K=%d blocks=%d host=%d refs=%d owner=%s' % (
                            key[:8], int(sh.get('K') or 0), len(bb), hb,
                            int(sh.get('refs') or 0), sh.get('owner')))
        if self.sessions.pop(sess.sid, None) is not None and not consumed:
            self.c['host_evict'] += 1

    def _calls_tomb(self, sess):
        """§77：会话整段丢掉时留墓碑，后续请求（续聊/重生成）冷算时还能接上这段对话的调用次数，
        否则"被挤掉 → 冷算 → 新会话又只有 1 次 → 又不预写"会一直循环。只在 NVMe 层开、按次数规则生效时记。"""
        if not (getattr(self, 'disk_on', False) and _recent_on()):
            return
        now = time.time()
        calls = [x for x in (getattr(sess, 't_calls', None) or ()) if now - x[0] <= DISK_RECENT_S]
        toks = getattr(sess, 'tokens', None)
        if not calls or not toks:
            return
        try:
            import numpy as np
            t = getattr(sess, 'toknp', None)
            if t is None:
                t = np.asarray(toks, dtype=np.int64)
        except ImportError:                                               # pragma: no cover
            return
        self.call_tombs = [x for x in self.call_tombs if now - x['t'] <= DISK_RECENT_S][-63:]
        self.call_tombs.append({'t': now, 'tok': t, 'calls': calls, 'sid': getattr(sess, 'sid', None)})

    def _calls_from_tomb(self, rid, prompt):
        """§77：没命中的请求若几乎完整包含某个墓碑会话（公共前缀 ≥ 其长度 90%）→ 接上它的调用记录。"""
        if not self.call_tombs or not _recent_on():
            return None
        now = time.time()
        self.call_tombs = [x for x in self.call_tombs if now - x['t'] <= DISK_RECENT_S]
        best = None
        pa = None
        for tb in self.call_tombs:
            n = len(tb['tok'])
            if n == 0 or len(prompt) < int(0.9 * n):
                continue
            if pa is None:
                import numpy as np
                pa = np.asarray(prompt, dtype=np.int64)              # 只转一次
            cp = common_prefix(pa, tb['tok'])
            if cp >= int(0.9 * n) and (best is None or cp > best[0]):
                best = (cp, tb)
        if best is None:
            return None
        tb = best[1]
        self.call_hist[rid] = _calls_add(tb['calls'], rid, now)
        self.c['call_tomb_hit'] = self.c.get('call_tomb_hit', 0) + 1
        _log('C3 调用记录接上 req=%s ← 已丢弃的 sid=%s（公共前缀 %d/%d；%.0f s 内调用 %d 次）' % (
            rid, tb['sid'], best[0], len(tb['tok']), DISK_RECENT_S, len(self.call_hist[rid])))
        return self.call_hist[rid]

    def _drop_session(self, sess, reason):
        """整段淘汰：KV 与私有检查点块全部还池，主机槽释放，共享锚点只减引用。返回释放的 VRAM 块数。
        搬运中的会话不能立刻还块（拷贝还在读）：打 pending 的 dead 标记，等事件完成后再还。
        R12 §12：预写回在途时也不能立刻还块（D2H 还在读同一批块），先等它完成再按普通会话淘汰。"""
        if getattr(sess, 'disk', None) is not None:
            self._disk_unlink(sess, '淘汰')
        if getattr(sess, 'disk_copy', None) is not None:
            self._disk_drop_copy(sess, '会话淘汰')
        self._calls_tomb(sess)
        if getattr(sess, 'pre', False):
            t0 = time.perf_counter()
            self.xfer.sync(sess.pre_ev)
            self._reap_host()
            ms = (time.perf_counter() - t0) * 1000.0
            self.c['evict_wait'] += 1
            self.c['evict_wait_ms'] += ms
            _log('C3 淘汰等待预写回 sid=%s 剩余=%.1fms（%s）' % (sess.sid, ms, reason))
        if sess.state == 'PARKING':
            for e in self.host_pending:
                if e.get('sess') is sess:
                    e['dead'] = True
            for sh in self.shared.values():                  # 共享锚点的块已随本次下放进入 items，等事件完成再还
                if sh.get('owner') == sess.sid and sh.get('blocks') and not sh.get('host'):
                    sh['_dead_blocks'] = dict(sh['blocks'])
                    sh['blocks'] = {}
            self._forget_session(sess, consumed=True)
            self.c['host_evict'] += 1
            _log('C3 淘汰 sid=%s（%s）：搬运中，等事件完成再还块' % (sess.sid, reason))
            return 0
        n = 0
        # 实际释放的主机块与字节（R12 §8.1）：主机驻留会话的 KV 在主机槽里、VRAM 块早已还池，
        # 以前只打 VRAM 块数，host evict 时永远是"0 块"，与真正释放的 1.1 GiB 不符。
        hb = hbytes = 0
        for slots in (sess.host_kv or {}).values():
            for slot in slots:
                hb += 1
                hbytes += int(slot.get('bytes') or 0)
        for ck in (sess.ckpts or ()):
            for slot in (ck.get('host') or {}).values():
                hb += 1
                hbytes += int(slot.get('bytes') or 0)
        if sess.blocks:
            blocks = [b for g in sess.blocks for b in g]
            self.pool_free(list(reversed(blocks)))
            n += len(blocks)
            sess.blocks = None
        for ck in (sess.ckpts or ()):
            if not ck.get('skey'):
                bl = list((ck.get('blocks') or {}).values())
                if bl:
                    self.pool_free(bl)
                    n += len(bl)
            ck['blocks'] = {}
        self._forget_session(sess)
        for key in {c.get('skey') for c in (sess.ckpts or ()) if c.get('skey')}:
            sh = self.shared.get(key)
            if sh is not None and sh['refs'] <= 0 and sh.get('owner') is None and (sh.get('blocks') or sh.get('host')):
                for b in (sh.get('blocks') or {}).values():
                    self.pool_free([b])
                    n += 1
                for slot in (sh.get('host') or {}).values():
                    self.arena.free(slot)
                    hb += 1
                    hbytes += int(slot.get('bytes') or 0)
                sh['blocks'], sh['host'] = {}, None
        self.c['host_evict'] += 1
        _log('C3 淘汰 sid=%s（%s）：释放 %d 块、主机 %d 字节（%.2f GiB；显存 %d 块 + 主机 %d 块）；主机 %s' % (
            sess.sid, reason, n + hb, hbytes, hbytes / GIB, n, hb, self.arena.stats()))
        return n

    def _drop_lru(self, reason):
        if not self.sessions:
            return 0
        cand = [s for s in self.sessions.values() if s.pins == 0 and s.state == 'PARKED']
        if not cand:
            return 0
        cand.sort(key=lambda s: (s.last_used, s.sid))
        return self._drop_session(cand[0], reason)

    def _evict_host(self, need=0, pin_only=False, fit=None):
        """主机预算不够：按跨层 LRU 淘汰停车会话（R12 §8.1：不管在哪一层，最久没用的先走；
        并列时 uses 少的先、bytes 大的先），仍不够再腾无人引用的共享锚点。返回释放字节数。
        pin_only=True（R13 P1b）：只看 pinned 段可用量（预写回只走 pinned；pageable 的 room
        不能当成已释放，否则这里会以为够而不淘汰，_prewrite 的循环就只能空转/拒绝）。
        fit（R14 rt5b/rt6b）：给了回调时，只要 fit() 为真就停（平板能装下整段），用于
        `need` 已经满足但平板仍放不下的碎片化场景。"""
        room = self.arena.pin_room if pin_only else self.arena.room
        free = room()
        if self.multi and (_R15R8.get('plan') or {}).get('seg32k'):
            self._c3acct('evict')                          # 淘汰前对账（窗 7 c3acct）

        def host_bytes(s):
            n = 0
            for slots in (s.host_kv or {}).values():
                n += sum(int(x.get('bytes') or 0) for x in slots)
            for c in (s.ckpts or ()):
                for slot in (c.get('host') or {}).values():
                    n += int(slot.get('bytes') or 0)
            return n

        # 只淘汰真正占着主机槽的会话：零字节的（如共享锚点已转移）淘汰了也不腾预算，
        # c3s2 冒烟里就是这样把 sid=4/5 白淘汰掉、真正该淘汰的会话没动（预算仍不够）。
        cand = [s for s in self.sessions.values()
                if s.state == 'PARKED' and s.pins == 0 and host_bytes(s) > 0 and not s.disk_w
                and (not s.vram or (s.host_ready and not getattr(s, 'pre', False)))]

        # 层级不参与排序（设计稿 §6.2 的"pageable 先淘汰"作废）：pinned 层的老会话照样先走。
        cand.sort(key=lambda s: (s.last_used, s.uses, -s.bytes))
        if self.disk_on:                                   # 会话 7：已有预写副本的先走（释放不用写盘，命中可 ≤1 s 读回）
            cand.sort(key=lambda s: 0 if getattr(s, 'disk_copy', None) is not None else 1)
        freed = 0
        if EVICT_IDLE_FIRST:
            # R14 P0-2：先丢无主锚点（不影响任何可命中的会话），再动停车会话——避免轮转顺序把
            # "下一段要访问的会话"当 LRU 牺牲（multi_3211 的 5 次 FAIL 就是这样来的）。
            freed += self._evict_idle_shared(need, room, free)[1]
        while cand and free + freed < need:
            if fit is not None and fit():
                break
            s = cand.pop(0)
            if self.disk_on and getattr(s, 'disk_copy', None) is not None and self._disk_demote(s):
                freed = room() - free
                continue
            # P2：主机层淘汰先写 NVMe（后台线程）；写的时候会话仍在主机、仍可命中。
            # 写盘要等完成才释放主机槽，所以这里排一个就停：调用方（预写回/读回）会 flush 后再看 room。
            # 会话 7：刚写盘失败过（盘满/IO 错）的会话短时间内不再重试写盘，直接丢（之后冷算），
            # 否则腾位循环会对同一会话反复同步写（盘满时实测 60 多次）。
            if self.disk_on and time.time() - getattr(s, 'disk_fail_t', 0.0) < DISK_FAIL_BACKOFF_S:
                self.c['disk_fail_drop'] += 1
                _log('C3 NVMe 跳过写盘 sid=%s（%.0f s 内写失败过）→ 直接丢弃（累计 %d 次）' % (
                    s.sid, time.time() - s.disk_fail_t, self.c['disk_fail_drop']))
                self._drop_session(s, 'host evict (disk fail)')
                freed = room() - free
                continue
            _now = time.time()
            if self.disk_on and _recent_on() and _calls_n(s, _now) < DISK_RECENT_N:
                self.c['disk_stale_drop'] += 1
                _log('C3 NVMe 不写盘 sid=%s 字节=%d（%.0f s 内被调用 %d 次 < %d，没有盘副本；最近一次 %.0f s 前）'
                     '→ 直接丢弃（累计 %d 次）' % (
                         s.sid, host_bytes(s), DISK_RECENT_S, _calls_n(s, _now), DISK_RECENT_N,
                         _now - getattr(s, 't_call', _now), self.c['disk_stale_drop']))
                self._drop_session(s, 'host evict (idle)')
                freed = room() - free
                continue
            if self.disk_on and not DISK_SYNC_W:
                self.c['disk_nosync_drop'] += 1
                _log('C3 NVMe 不写盘 sid=%s 字节=%d（淘汰时还没有盘副本；不当场同步写，免得读写同时抢盘）→ 直接丢弃'
                     '（累计 %d 次）' % (s.sid, host_bytes(s), self.c['disk_nosync_drop']))
                self._drop_session(s, 'host evict (no mirror)')
                freed = room() - free
                continue
            if self.disk_on and self._disk_enqueue(s):
                self.c['disk_sync_w'] += 1
                _log('C3 NVMe 同步写（影响命中）sid=%s 字节=%d（淘汰时没有盘副本，调用方要等它写完；累计 %d 次）' % (
                    s.sid, host_bytes(s), self.c['disk_sync_w']))
                break
            self._drop_session(s, 'host evict')
            freed = room() - free
        if not EVICT_IDLE_FIRST:
            freed += self._evict_idle_shared(need, room, free + freed)[1]
        self.arena.c['evict'] += 1
        return freed

    # ---------------------------------------------------------------- R12 §12：请求结束即预写回
    def _slab_sizes(self, ops):
        """预写回各次 slab_take 的（4096 对齐）字节列表。搬运层有 host_sizes 就用它（逐张量），
        没有（_NoXfer/自测假 xfer）就退化成每个 op 的整组字节。"""
        fn = getattr(self.xfer, 'host_sizes', None)
        if callable(fn):
            try:
                out = fn(ops)
                if out:
                    return [int(x) for x in out]
            except Exception:                                      # noqa: BLE001
                pass
        out = []
        for g, b in ops:
            n = int(self.xfer.bytes_of(g, b))
            out.append((n + 4095) & ~4095)
        return out

    def _slab_fit(self, sizes):
        return self.arena.slab is None or self.arena.slab_sizes_fit(sizes)

    def _evict_for_slab(self, sizes, sess=None):
        """R14 rt6c：平板满 → 先按跨层 LRU 淘汰主机层（含 NVMe 落盘路径），直到整段放得下。
        need = 当前 pin 余量 + 实际缺口（sum(sizes) − 平板空闲；碎片化时至少 1 字节），
        不再用"总上限+1"把无主锚点一次清光。
        返回 (ok, 淘汰的会话/锚点数)。不动正在预写回的会话（_evict_host 的候选条件已排除）。

        R15 任务 Q：**淘汰顺序与逻辑不改**（保持会话与锚点混合 LRU，W-b 实测通过的行为）；
        只在淘汰前后取快照，平板满时追加一行 `VSTRA C3EVICT` 记录（只记录、不判）。"""
        a = self.arena
        if a.slab is None:
            return True, 0
        _acct_on = bool(self.multi and (_R15R8.get('plan') or {}).get('seg32k'))
        if _acct_on:
            self._c3acct('slabfull')                       # 平板满：淘汰前对账（窗 7 c3acct）

        def _fit():
            if a.pool_bytes:                               # 池里的复用缓冲也占平板字节，先丢掉（可安全重切）
                a.pool_trim(a.pool_bytes)
            return a.slab_sizes_fit(sizes)

        def _need():
            gap = max(1, sum(int(x) for x in sizes) - a.slab_free_bytes())
            return int(a.pin_room()) + gap

        if _fit():
            if _acct_on:                                   # 平板满事件也记一行（本次没丢东西）
                self._c3evict_line(self._c3host_snap(), sess)
            return True, 0
        _snap0 = self._c3host_snap() if _acct_on else None
        n0 = len(self.sessions)
        r0 = self.c.get('shared_reclaim', 0)
        for _ in range(64):
            # 实际缺口：够淘汰 n 个会话就停（fit 回调再兜住碎片化/整段边界）。
            self._evict_host(need=_need(), pin_only=True, fit=_fit)
            if _fit():
                break
            if self.disk_pending:                          # rt6：淘汰先写 NVMe，等写完再腾槽
                # 会话 7：只剩预写在途（候选都被它占着）→ 等预写完成，下一轮直接降级释放（不再写）
                self._disk_flush_locked(pre=self._disk_only_pre())
                continue
            break
        n_ev = max(0, n0 - len(self.sessions)) + max(0, self.c.get('shared_reclaim', 0) - r0)
        self.c['slab_evict'] = self.c.get('slab_evict', 0) + n_ev
        ok = _fit()
        if _acct_on:
            self._c3evict_line(_snap0, sess)               # 只记录：first/锚点/会话各丢多少
        if n_ev:
            _log('C3 平板满：淘汰 %d 个会话/锚点后%s（%s需要=%.2f GiB 平板空闲=%.2f GiB；主机 %s）' % (
                n_ev, '放得下' if ok else '仍放不下', ('sid=%s ' % sess.sid) if sess is not None else '',
                sum(sizes) / GIB, a.slab_free_bytes() / GIB, a.stats()))
        return ok, n_ev

    def _need_blocks(self, ntok):
        """一个 ntok token 的新请求至少要用多少块（与 pool_get 的 `free >= want + 1` 口径一致）。"""
        tot = 0
        for kind, bs in self.kinds:
            need = (-(-ntok // bs) if kind == 'attn' else 1)
            tot += need + 1
        return tot

    def _offload_ops(self, sess):
        """会话下放/预写回要搬的 (gid, block) 顺序：KV → 私有检查点 state → 本会话拥有的共享锚点 state。
        顺序必须与 _reap_host 里回填 host_kv / ck['host'] / sh['host'] 的顺序一致。"""
        ops = []
        if sess.blocks:
            for g, (kind, _bs) in enumerate(self.kinds):
                if kind == 'attn':
                    ops += [(g, b) for b in sess.blocks[g]]
        for ck in (sess.ckpts or ()):
            if ck.get('skey') or not ck.get('blocks') or self._ck_host_full(ck):
                continue                                   # 继承来的主机检查点/已有完整副本：不再搬
            for g in self.mamba_gids:
                b = (ck.get('blocks') or {}).get(g)
                if b is not None:
                    ops.append((g, b))
        sh_ops = []
        for sh in self.shared.values():
            if sh.get('owner') != sess.sid or sh.get('host') or not sh.get('blocks'):
                continue
            for g in self.mamba_gids:
                b = sh['blocks'].get(g)
                if b is not None:
                    ops.append((g, b))
                    sh_ops.append((g, b))
        return ops, sh_ops

    def _prewrite(self, sess):
        """会话停车：立刻在副流上异步 D2H（KV + 检查点 + 共享锚点），**显存块保留**。
        预算不够先跨层 LRU 淘汰；仍不够就不预写回（host_refuse 口径，冷算兜底）。"""
        if sess.state != 'PARKED' or not sess.vram or sess.pre or sess.host_ready:
            return False
        if self.r15['frozen']:                                      # R15 守护 G1③：主机层停收
            self.c['pre_refuse'] += 1
            return False
        if getattr(self.arena, 'r15_defer', False) and self.arena.slab is None:
            # 平板迟分配还没挂上：主机热层额度是 0，停车只能冷算兜底（不在计划外分配 pinned）。
            self.c['pre_refuse'] += 1
            return False
        ops, sh_ops = self._offload_ops(sess)
        if not ops:
            sess.host_ready = True                          # 没东西可拷（0 块）→ 主机副本视为已完成
            sess.t_host = time.time()
            return True
        need = sum(self.xfer.bytes_of(g, b) for g, b in ops)
        # C3SEG 取数：本次 ops 的分类（attn KV 页 / state 页；含本会话拥有的共享锚点 state）
        sess.seg_kv = sum(1 for g, _b in ops if self.kinds[g][0] == 'attn')
        sess.seg_state = len(ops) - sess.seg_kv
        # R13 P1b：PF_WAIT=1 时预写回只走 pinned 段（页锁定池可复用；pageable 的 0.55 GiB 首写
        # 要 ~1 s 且 copy 是同步的，不能放在请求结束路径上）。预算不够仍按跨层 LRU 淘汰。
        pin_only = PF_WAIT and self.arena.cap('pinned') > 0

        def _room():
            return self.arena.pin_room() if pin_only else self.arena.room()

        # R14 rt5b/rt6b：平板生效时先把平板腾到装得下整段（预算 room 可能够、但平板碎片化/满）。
        # 失败（单个会话就超过平板）→ 放弃这次预写回；绝不落到平板外 pinned 分配。
        if SLAB_KEEP_IN_SLAB and self.arena.slab is not None:
            _sizes = self._slab_sizes(ops)
            if not self.arena.slab_sizes_fit(_sizes):
                _ok, _nev = self._evict_for_slab(_sizes, sess)
                if not _ok:
                    self.c['slab_full'] = self.c.get('slab_full', 0) + 1
                    self.c['pre_refuse'] += 1
                    _log('C3 平板满：淘汰 %d 个仍放不下（sid=%s 需要 %.2f GiB > 平板可用 %.2f GiB）'
                         '→ 放弃预写回（冷算兜底；不在平板外分配 pinned）' % (
                             _nev, sess.sid, sum(_sizes) / GIB, self.arena.slab_free_bytes() / GIB))
                    return False

        # P2：主机满 → 按跨层 LRU 先写 NVMe（后台）；写盘完成才释放主机槽，这里等它（不挡解码步之外的请求）。
        for _ in range(16):
            if _room() >= need:
                break
            self._evict_host(need, pin_only=pin_only)
            if _room() >= need:
                break
            if self.disk_pending:
                t0 = time.perf_counter()
                self._disk_flush_locked()
                _log('C3 NVMe 等写回 等待=%.1fms（sid=%s 预写回要主机槽；%s）' % (
                    (time.perf_counter() - t0) * 1000.0, sess.sid, self.arena.stats()))
                continue
            break
        if _room() < need:
            self.c['pre_refuse'] += 1
            _log('C3 预写回 sid=%s 放弃（%d 块 %.2f GiB）：主机预算不够 → 不预写回（需要时冷算兜底；主机 %s）' % (
                sess.sid, len(ops), need / GIB, self.arena.stats()))
            return False
        t0 = time.perf_counter()
        sess.seg_bytes = need
        sess.pin0 = int(self.arena.t['pinned']['owned'])     # pinned_delta 只记录，不参与判定
        try:
            h = self.xfer.offload(ops, self.arena, 'prewrite sid=%s' % sess.sid, pin_only=pin_only)
            if TIMING:
                shb = sum(self.xfer.bytes_of(g, b) for g, b in sh_ops) if sh_ops else 0
                self._tim_add(sess.rid, 'an', t0, len(ops), need, len(sh_ops), shb)
        except SlabFull as e:                               # rt5b/rt6b：预检后被抢/单块放不下
            self.c['pre_refuse'] += 1
            _log('C3 平板满：拷贝中单块放不下（%s）→ 放弃预写回 sid=%s（%d 块 %.2f GiB；'
                 '不在平板外分配 pinned，冷算兜底）' % (
                     e, sess.sid, len(ops), need / GIB))
            return False
        except MemoryError as e:                            # 逐块分配时预算被抢：按预算拒绝处理
            self.c['pre_refuse'] += 1
            _log('C3 预写回 sid=%s 放弃（%d 块 %.2f GiB）：拷贝中预算不足（%s）→ 不预写回' % (
                sess.sid, len(ops), need / GIB, e))
            return False
        except Exception as e:                                          # noqa: BLE001
            _log('!!! C3 预写回失败（sid=%s，%.2f GiB）：%r' % (sess.sid, need / GIB, e))
            h = None
        if h is None:
            self.c['pre_refuse'] += 1
            _log('C3 预写回未开始 sid=%s（%d 块）：不预写回（冷算兜底）' % (sess.sid, len(ops)))
            return False
        sess.pre = True
        sess.pre_ev = h
        sess.pre_t0 = t0
        sess.bytes = need
        self.host_pending.append({'h': h, 'kind': 'pre', 'sess': sess})
        self.c['host_offload'] += 1
        self.c['pre_start'] += 1
        _log('C3 预写回 sid=%s 开始（%d 块 %.2f GiB；主机 %s）' % (
            sess.sid, len(ops), need / GIB, self.arena.stats()))
        return True

    def _await_pre(self, sess):
        """命中会话前：预写回若在途，先等它读完（新请求要改写同一批显存块）。返回等待毫秒。"""
        if sess is None or not getattr(sess, 'pre', False):
            return 0.0
        t0 = time.perf_counter()
        self.xfer.sync(sess.pre_ev)
        self._reap_host()
        ms = (time.perf_counter() - t0) * 1000.0
        self.c['hit_wait'] += 1
        self.c['hit_wait_ms'] += ms
        _log('C3 命中等待预写回 sid=%s 剩余=%.1fms（host_ready=%s）' % (sess.sid, ms, sess.host_ready))
        return ms

    def _pre_inflight(self):
        """在途预写回（pre=True 且完成事件还没完成）。R13 §2：prefill 步前要同步等它们。"""
        out = []
        for e in self.host_pending:
            if e.get('kind') != 'pre':
                continue
            s, h = e.get('sess'), e.get('h')
            if s is None or not getattr(s, 'pre', False):
                continue
            if self.xfer.done(h):                              # 已完成、只是还没 reap：不算在途
                continue
            out.append(s)
        return out

    def pf_wait_worker(self, so):
        """R13 P1b：本步（**worker 侧、模型前向与任何专家 H2D 之前**）有 prefill 行且在途预写回时，
        同步等这些 D2H 完成。检测只看 SchedulerOutput（num_computed_tokens 是本步开始前的值）。

        为什么放在 worker 而不是 Scheduler.schedule：生产调度器是 AsyncScheduler（vLLM 0.29），
        schedule 路径以后可能被覆盖；worker 的 execute_model 是所有 TP1 前向/H2D 的必经点，
        同步点离"专家 H2D"最近，语义最硬。PF_WAIT=0 / 非 MULTI / 无在途 → 不做任何同步。
        """
        if not PF_WAIT or not self.multi:
            return 0.0
        nst = getattr(so, 'num_scheduled_tokens', None) or {}
        if not nst:
            return 0.0
        # R13 P1c：纯解码步（没有新请求、每行只调度 1 个 token）零开销返回——不碰 host_pending、
        # 不查事件/不遍历 cached reqs。c3p1w3 实测钩子主机时间 X 107.3 µs/步 对 Z 78.0 µs/步
        # （+29 µs，约 40 ms 解码步的 0.07%），这里再把解码步的残余判断也省掉。
        if not (getattr(so, 'scheduled_new_reqs', None) or ()) and all(int(v) == 1 for v in nst.values()):
            return 0.0
        for nr in (getattr(so, 'scheduled_new_reqs', None) or ()):   # 登记 prompt 长度（分块 prefill 用）
            rid = getattr(nr, 'req_id', None)
            p = getattr(nr, 'prompt_token_ids', None) or ()
            if rid is not None and p:
                self.pf_plen[rid] = len(p)
        if not self.host_pending or not step_has_prefill_out(so, self.pf_plen):
            return 0.0
        pend = self._pre_inflight()
        if not pend:
            return 0.0
        t0 = time.perf_counter()
        for s in pend:
            self.xfer.sync(s.pre_ev)
        self._reap_host()                                      # 完成后登记 host_kv / ck['host'] / sh['host']
        ms = (time.perf_counter() - t0) * 1000.0
        self.c['pf_wait'] += 1
        self.c['pf_wait_ms'] += ms
        _log('C3 prefill 前等预写回 n=%d 等待=%.1fms（本步有 prefill；sid=%s；主机 %s）' % (
            len(pend), ms, ','.join(str(s.sid) for s in pend), self.arena.stats()))
        return ms

    def _release_vram(self, sess, why=''):
        """需要显存时释放预写回会话的显存块：副本已完成 → 直接还（零拷贝）；还在途 → 等事件完成。
        返回释放的 VRAM 块数（含检查点/共享锚点的设备块）。"""
        if (sess is None or not sess.vram or sess.state != 'PARKED'
                or not (sess.host_ready or getattr(sess, 'pre', False))):
            return 0
        wait = 0.0
        if getattr(sess, 'pre', False):
            t0 = time.perf_counter()
            self.xfer.sync(sess.pre_ev)
            self._reap_host()
            wait = (time.perf_counter() - t0) * 1000.0
            if not sess.host_ready:
                _log('!!! C3 释放显存 sid=%s：预写回完成后主机副本仍不完整 → 不还块' % sess.sid)
                return 0
            self.c['rel_wait'] += 1
            self.c['rel_wait_ms'] += wait
        else:
            self.c['rel_ready'] += 1
        freed = []
        if sess.blocks:
            freed += [b for g in sess.blocks for b in g]
            sess.blocks = None
        for ck in (sess.ckpts or ()):
            if ck.get('skey') or not ck.get('host'):
                continue
            freed += list((ck.get('blocks') or {}).values())
            ck['blocks'] = {}
        for sh in self.shared.values():
            if sh.get('owner') == sess.sid and sh.get('host') and sh.get('blocks'):
                freed += list(sh['blocks'].values())
                sh['blocks'] = {}
        if freed:
            self.pool_free(list(reversed(freed)))
        sess.vram = False
        sess.state = 'PARKED'
        self.c['rel_vram'] += 1
        _log('C3 释放显存 sid=%s 副本=%s 等待=%.1fms（%d 块；%s；主机 %s）' % (
            sess.sid, '等待' if wait > 0 else '已完成', wait, len(freed),
            why or '-', self.arena.stats()))
        return len(freed)

    def _release_for_need(self, need=0):
        """显存不够：按 LRU 释放预写回会话的显存（先挑副本已完成的，避免等待）。返回释放块数。"""
        cand = [s for s in self.sessions.values()
                if s.vram and s.state == 'PARKED' and s.pins == 0
                and (s.host_ready or getattr(s, 'pre', False))]
        cand.sort(key=lambda s: (0 if s.host_ready else 1, s.last_used, s.sid))
        freed = 0
        for s in cand:
            if need and self.pool_free_count() >= need:
                break
            freed += self._release_vram(s, '需要显存')
        return freed

    def _balance_vram(self):
        """最多 MULTI_VRAM 个会话留在 VRAM。R12 §12：预写回让显存块先留着；只有主机副本已经完成的
        老会话才当场还块（零拷贝、便宜）。副本在途的继续留在显存，等真正需要显存时再释放/等待。"""
        vs = [s for s in self.sessions.values() if s.vram and s.state == 'PARKED' and s.pins == 0]
        vs.sort(key=lambda s: (s.last_used, s.sid))
        excess = len(vs) - MULTI_VRAM
        for s in vs[:max(0, excess)]:
            if s.host_ready and not s.pre:
                self._release_vram(s, '名额平衡')

    def _reap_host(self):
        """非阻塞检查搬运事件：完成才释放 VRAM 块 / 会话作废 / 主机槽转为 OWNED。"""
        keep = []
        for e in self.host_pending:
            h = e.get('h')
            if h is not None and not self.xfer.done(h):
                keep.append(e)
                continue
            sess = e.get('sess')
            if e.get('dead'):
                if e['kind'] in ('off', 'pre'):
                    for item in (h.get('items') or ()):
                        self.arena.free(item[1])
                    if sess is not None and sess.blocks:
                        self.pool_free(list(reversed([b for g in sess.blocks for b in g])))
                        sess.blocks = None
                    if sess is not None:
                        for ck in (sess.ckpts or ()):
                            if not ck.get('skey'):
                                bl = list((ck.get('blocks') or {}).values())
                                if bl:
                                    self.pool_free(bl)
                                ck['blocks'] = {}
                        sess.state = 'EVICTED'
                    for sh in self.shared.values():
                        bl = sh.pop('_dead_blocks', None)
                        if bl:
                            self.pool_free(list(bl.values()))
                else:
                    if e.get('consume') and sess is not None:
                        self._forget_session(sess, consumed=True)
                    up = e.get('unpin')
                    if up is not None and up.pins > 0:
                        up.pins -= 1
                sk = e.get('shared')
                if sk:
                    sh = self.shared.get(sk)
                    if sh is not None:
                        sh['refs'] = max(0, sh['refs'] - 1)
                continue
            if e['kind'] == 'pre':
                # R12 §12：预写回完成。只把主机槽转成 OWNED、登记 host_kv / ck['host'] / sh['host']，
                # **不动显存块**（会话仍 PARKED、仍在 VRAM、仍可被命中）。释放显存是 _release_vram 的事。
                items = h.get('items') or ()
                self.c['host_verify_bad'] = self.c.get('host_verify_bad', 0) + self.xfer.verify_off(h)
                pos = 0
                if sess.blocks:
                    sess.host_kv = {g: [] for g, (kind, _) in enumerate(self.kinds) if kind == 'attn'}
                    for g, (kind, bs) in enumerate(self.kinds):
                        if kind != 'attn':
                            continue
                        for _i in range(len(sess.blocks[g])):
                            sess.host_kv[g].append(items[pos][1])
                            pos += 1
                for ck in (sess.ckpts or ()):
                    if ck.get('skey') or not ck.get('blocks') or self._ck_host_full(ck):
                        continue                           # 与 _offload_ops 同口径：不进 ops 的检查点不回填
                    ck['host'] = {}
                    for g in self.mamba_gids:
                        ck['host'][g] = items[pos][1]
                        pos += 1
                for sh in self.shared.values():
                    if sh.get('owner') == sess.sid and sh.get('blocks') and not sh.get('host'):
                        sh['host'] = {}
                        for g in self.mamba_gids:
                            if pos < len(items):
                                sh['host'][g] = items[pos][1]
                                pos += 1
                for item in items:
                    self.arena.own(item[1])
                sess.pre = False
                sess.host_ready = True                     # 主机副本完成事件：pre_ev 保留作记录，host_ready=True
                sess.t_host = time.time()
                self.c['pre_done'] += 1
                copy_ms, gbs = 0.0, 0.0
                ev0 = h.get('ev0')
                if ev0 is not None and h.get('ev') is not None:
                    try:
                        copy_ms = float(ev0.elapsed_time(h['ev']))
                        if copy_ms > 0:
                            gbs = ((sess.bytes or 0) / 1e9) / (copy_ms / 1000.0)
                    except Exception:                              # noqa: BLE001
                        copy_ms, gbs = 0.0, 0.0
                h['copy_ms'] = copy_ms
                _log('C3 预写回 sid=%s 完成 耗时=%.1fms 拷贝=%.1fms 有效=%.1fGB/s（%d 块 %.2f GiB；显存保留；主机 %s）' % (
                    sess.sid, (time.perf_counter() - sess.pre_t0) * 1000.0, copy_ms, gbs, len(items),
                    (sess.bytes or 0) / GIB, self.arena.stats()))
                if (_R15R8.get('plan') or {}).get('seg32k'):
                    _log(self._c3seg_line(sess, len(items)))
                continue
            if e['kind'] == 'off':
                items = h.get('items') or ()
                # 校验放在还池之前：块一旦还池就可能被别的请求改写，比对就成了"必定不一致"的假警报
                self.c['host_verify_bad'] = self.c.get('host_verify_bad', 0) + self.xfer.verify_off(h)
                pos = 0
                freed = []
                if sess.blocks:
                    sess.host_kv = {g: [] for g, (kind, _) in enumerate(self.kinds) if kind == 'attn'}
                    for g, (kind, bs) in enumerate(self.kinds):
                        if kind != 'attn':
                            continue
                        for _i in range(len(sess.blocks[g])):
                            sess.host_kv[g].append(items[pos][1])
                            pos += 1
                for ck in (sess.ckpts or ()):
                    if ck.get('skey') or not ck.get('blocks') or self._ck_host_full(ck):
                        continue                           # 与 _offload_ops 同口径
                    ck['host'] = {}
                    for g in self.mamba_gids:
                        ck['host'][g] = items[pos][1]
                        pos += 1
                    freed += list((ck.get('blocks') or {}).values())
                    ck['blocks'] = {}
                for sh in self.shared.values():
                    if sh.get('owner') == sess.sid and sh.get('blocks') and not sh.get('host'):
                        sh['host'] = {}
                        for g in self.mamba_gids:
                            if pos < len(items):
                                sh['host'][g] = items[pos][1]
                                pos += 1
                        freed += list(sh['blocks'].values())
                        sh['blocks'] = {}
                if sess.blocks:
                    freed += [b for g in sess.blocks for b in g]
                    sess.blocks = None
                if freed:
                    self.pool_free(list(reversed(freed)))
                sess.vram = False
                sess.state = 'PARKED'
                for item in items:
                    self.arena.own(item[1])
                _log('C3 offload 完成 sid=%s → PARKED（%s）' % (sess.sid, self.arena.stats()))
            else:
                if e.get('consume') and sess is not None:
                    self._forget_session(sess, consumed=True)
                up = e.get('unpin')
                if up is not None and up.pins > 0:
                    up.pins -= 1
                sk = e.get('shared')
                if sk:
                    sh = self.shared.get(sk)
                    if sh is not None:
                        sh['refs'] = max(0, sh['refs'] - 1)
                self.c['host_restore'] += 1
                _log('C3 restore 完成 rid=%s sid=%s（%s）' % (
                    getattr(sess, 'rid', None), getattr(sess, 'sid', None), self.arena.stats()))
        self.host_pending = keep

    def match(self, prompt, p, msig=()):
        """返回 (情形, n)。候选：A = 活状态（结束时没有在途步）；S = 快照（情形 A 的异步版）；B = 检查点。取最大的 n。
        条件：新提示词以 tokens[:n] 开头且长于 n（至少重算 1 个）。R14 起检查点只需 c >= K（状态覆盖 [0,K)，
        token K 不在缓存里）；RESEND_KEEP=0 时单检查点仍按旧的 c >= K+1。快照另有保守保护（R11 B2）：
        P 必须 <= 停车 token 数 - SNAP_MIN_RECOMP，默认排除 P == 停车 token 数那一格。"""
        c = common_prefix(prompt, p.tokens)
        L, T = len(prompt), len(p.tokens)
        best = (None, 0)
        # 0.8.7 A：每个候选位置（A 的 n_end、快照 P、检查点 K）都要过 mm_check（K 前图相同、不在图内部）；
        # 纯文本新请求 + 纯文本停车：psig/msig 都是 ()，不做任何额外判断。
        psig = getattr(p, 'mmsig', ())
        mmon = bool(msig or psig)

        def _mm_ok(K):
            why = mm_check(msig, psig, K)
            if why is not None:
                self._mm_inc('mm_rej_span' if why == 'span' else 'mm_rej_sess')
            return why is None
        if p.case_a and c >= T and L > p.n_end and p.n_end >= 1 and (not mmon or _mm_ok(p.n_end)):
            best = ('A', p.n_end)
        for slot, P in enumerate(self.snap_points(p)):
            if P is None or P < 1 or P > T or L <= P or c < min(P + 1, T):
                continue
            if SNAP_MIN_RECOMP and P > T - SNAP_MIN_RECOMP:           # R11 B2：P == 停车 token 数（或更靠后）不用，至少重算 1 个
                self.c['snap_tail_skip'] += 1
                if self.c['snap_tail_skip'] <= 5 or self.c['snap_tail_skip'] % 100 == 0:
                    _log('快照保守跳过 req=%s slot %d P=%d 停车 token %d（至少重算 %d 个；PAITON_FN_R8_SNAP_MIN_RECOMP=%d）' % (
                        p.rid, slot, P, T, SNAP_MIN_RECOMP, SNAP_MIN_RECOMP))
                continue
            if P > best[1] and (not mmon or _mm_ok(P)):
                best = ('S%d' % slot, P)
        ck_all = p.ckpts or ([{'name': 'auto', 'K': p.K}] if (p.ckpt and p.K) else [])
        # C1：多检查点时按卡片用 K <= 公共前缀（检查点在 prefill 块尾拍，KV/状态只覆盖 [0,K)，不含 K 的前看）；
        # 默认单检查点保持旧的 K+1（保守，行为不变）。
        # R14：RESEND_KEEP=1 时单检查点也用 need=0（与 C1 多检查点一致）。安全检查点覆盖 [0,K)，
        # 新提示词只要公共前缀 >= K 就能从 K 续算；token K 本身不在缓存里，旧 K+1 是多余的保守，
        # 会让"原样重发时恰好 c==K"（以及保留检查点的边界）不命中。=0 回到 59a3104 的 need=1。
        need = 0 if (RESEND_KEEP or len(ck_all) > 1) else 1
        for ck in ck_all:
            K = ck.get('K') or 0
            if K and c >= K + need and L > K and K > best[1] and (not mmon or _mm_ok(K)):
                best = ('B', K)
        return best

    def snap_points(self, p):
        """两格快照各自的 P（第一次用时从设备读一次；没写过的格 = None）。"""
        if p.snap is None:
            return []
        if p.snapP is None:
            try:
                vals = _snap_read(p.snap.get('nc'))
            except Exception as e:                                       # noqa: BLE001
                _log('!!! 快照 P 读不出（%r）→ 不用快照' % (e,))
                vals = None
            p.snapP = [(int(vals[i]) if (vals is not None and p.snap['seq'][i] is not None) else None)
                       for i in range(SNAP_SLOTS)]
            if vals is not None and len(vals) >= SNAP_SLOTS + 6 and p.snap.get('cond'):
                _log('条件快照计数 req=%s：拍 %d 次（草稿含停止 token %d、上一步末 token 是停止 token %d），锁存 %d，格 P %s，停车 token %d' % (
                    p.rid, vals[SNAP_SLOTS + 2], vals[SNAP_SLOTS + 3], vals[SNAP_SLOTS + 4], vals[SNAP_SLOTS + 5],
                    vals[:SNAP_SLOTS], len(p.tokens)))
        return p.snapP

    def _handover(self, p, case, n, new_rid):
        """把停车的块转交给新请求（所有权转移，不增引用）。B：注意力组只留覆盖 n 个 token 的块，多余的还池；
        mamba 组整套保留，并登记"第一步前把检查点拷进来"。C1：按 n 选中的检查点作为 restore 源；其余检查点的块
        也先 hold 一步再还池（拷贝已排进流之后）。"""
        if len(p.blocks) != len(self.kinds):
            return None, 'groups %d != %d' % (len(p.blocks), len(self.kinds))
        out, extra = [], []
        for g, (kind, bs) in enumerate(self.kinds):
            bl = list(p.blocks[g])
            if kind == 'attn':
                need = -(-n // bs)
                if len(bl) < need:
                    return None, 'group %d attn bs=%d has %d blocks < need %d (n=%d case %s)' % (g, bs, len(bl), need, n, case)
                if case != 'A':
                    extra += bl[need:]
                    bl = bl[:need]
            else:
                if not bl:
                    return None, 'group %d state has no block' % g
            out.append(bl)
        if case == 'B' or case[0] == 'S':
            if case == 'B':
                ck = next((c for c in (p.ckpts or ()) if c.get('K') == n), None)
                if ck is None:
                    return None, 'B ckpt K=%d missing (have %s)' % (n, [c.get('K') for c in (p.ckpts or ())])
                src = ck.get('blocks') or {}
            else:
                src = p.snap['blocks'][int(case[1:])]
            if not src or set(src) != set(self.mamba_gids):
                return None, '%s groups %s != state groups %s' % (case, sorted(src or ()), self.mamba_gids)
            # 源块（检查点 / 快照）要等 worker 真正把拷贝排进流以后才能还池（请求这一步可能分配失败、晚几步才上）
            self._detach_keep(p, n, new_rid)                    # R14：续算用的检查点不释放、不重拍
            hold = ([b for c in (p.ckpts or ()) for b in (c.get('blocks') or {}).values()]
                    + snap_blocks(p.snap))
            self.restore[new_rid] = ([(g, _bid(src[g]), _bid(out[g][0])) for g in self.mamba_gids], hold)
            self.c['restore'] += 1
        else:
            self.deferred += park_ckpt_blocks(p) + snap_blocks(p.snap)
        if extra:
            self.pool_free(list(reversed(extra)))
        self.park = None
        return out, None

    def _maybe_plan(self, rid, prompt, req_flags, start):
        """长提示词 → 申请最多 CKPTS 组检查点块，在各自 K 处拍。默认 CKPTS=1 = 现有单检查点行为。
        预算不够时从最低优先级（grid/uturn）开始降级，至少保留 auto。"""
        if req_flags.get('park') == 0 or len(prompt) < MIN_TOKENS or rid in self.plans:
            return
        ck = req_flags.get('ckpt')                                   # 测试开关 r8_ckpt：0 = end，1 = turn（缺省 = CKPT_MODE）
        mode = ('turn' if ck == 1 else 'end' if ck == 0 else 'auto' if ck == 2 else CKPT_MODE)
        ckn = req_flags.get('ckpts')                                 # C1：请求级覆盖 r8_ckpts（1/3），缺省 = CKPTS
        if ck in (0, 1):
            n = 1
        else:
            n = int(ckn) if ckn is not None else CKPTS
            n = max(1, min(n, 8))
        dropped = []
        msig = req_flags.get('mmsig') or ()                          # 0.8.7 A：图片签名（纯文本 ()）
        pos = ckpt_positions(prompt, mode=mode, n=n, start=start, dropped=dropped,
                             shared=(SHARED_SLOTS if self.multi else 0),
                             msg=(1 if (BOUNDARY and self.multi) else 0),
                             msg_keys=(set(self.shared) if (BOUNDARY and self.multi) else None),
                             mmsig=msig)
        if msig:
            # 0.8.7 A 第 3 条：不在图片占位区间内部切刀/拍检查点——这样的检查点永远不会被用（匹配时按跨图边界拒绝），
            # 而且多切一刀会让识图插件处理"半张图"的 prefill 块。丢掉后不补别的位置（宁可少命中）。
            bad = [(nm, K) for nm, K in pos if mm_inside(msig, K)]
            if bad:
                pos = [(nm, K) for nm, K in pos if not mm_inside(msig, K)]
                self.c['mm_plan_drop'] = self.c.get('mm_plan_drop', 0) + len(bad)
                _log('VSTRA R8 mmsig plan-drop req=%s K=%s（落在图片占位区间内部，不切刀不拍；累计 %d）' % (
                    rid, bad, self.c['mm_plan_drop']))
        if self.multi and len(pos) > 6:                              # 设计稿：每请求最多 6 个
            pos = pos[:6]
        if dropped:
            self.c['ckpt_drop'] += len(dropped)
            _log('ckpt 免切过滤 req=%s 丢弃 %s（自然步 %d，末尾 %d 行）' % (
                rid, [(a, b, why) for a, b, why in dropped], NAT_MAX, CKPT_TAIL))
        if not pos:
            return
        if any(not pl['dead'] for pl in self.plans.values()):
            return
        k = len(self.mamba_gids)
        if not k:
            return
        blocks, take = None, 0
        for t in range(len(pos), 0, -1):
            blocks = self.pool_get(t * k)
            if blocks:
                take = t
                break
        if not blocks:
            self.c['plan_nofree'] += 1
            return
        if take < len(pos):
            self.c['ckpt_drop'] += len(pos) - take
            _log('ckpt budget req=%s 位置 %s → 只留前 %d 个' % (rid, [(a, b) for a, b in pos], take))
        ckpts = []
        for i, (name, K) in enumerate(pos[:take]):
            c = {'name': name, 'K': K,
                 'dst': dict(zip(self.mamba_gids, blocks[i * k:(i + 1) * k])), 'captured': False}
            # C3 首轮开销：共享锚点的索引哈希只在这里算一次（pos 已经过 _ckpt_free = 免切位置），
            # 结束登记时直接用，不再按每个检查点重复哈希。
            if self.multi and (name.startswith('shared@') or name.startswith('msg@')):
                c['skey'] = prefix_key(prompt, K, mm=msig)          # 0.8.7 A：键含 K 前图签名（带 offset）
            ckpts.append(c)
        self.plans[rid] = {'ckpts': ckpts, 'K': ckpts[0]['K'], 'captured': False,
                           'src': None, 'dead': False, 'snap': None}
        sn = req_flags.get('snap')
        # R11 第 6 轮：SNAP=0 是硬开关（生产/窗口/冒烟配置）。请求级 r8_snap=1 也不能把它打开——
        # r8_s1.py 的 _do_shape_ckpt 给 T1 传了 r8_snap=1，旧写法会在 SNAP=0 下照样分配/拍快照。
        if SNAP and not self.multi and (sn is None or sn in (1, 2)) and self.mamba_gids:
            sb = self.pool_get(SNAP_SLOTS * len(self.mamba_gids))
            if sb:
                kk = len(self.mamba_gids)
                self.plans[rid]['snap'] = {'blocks': [dict(zip(self.mamba_gids, sb[i * kk:(i + 1) * kk])) for i in range(SNAP_SLOTS)],
                                           'nc': None, 'seq': [None] * SNAP_SLOTS, 'n': 0,
                                           'cond': (SNAP_COND if sn is None else sn == 2), 'stop': tuple(req_flags.get('stop') or ()),
                                           'p0': len(prompt)}
            else:
                self.c['snap_nofree'] = self.c.get('snap_nofree', 0) + 1
        self.c['plan'] += 1
        _log('plan req=%s Ks=%s prompt=%d (checkpoint blocks %s; snapshot %s)' % (
            rid, [(c['name'], c['K']) for c in ckpts], len(prompt),
            [_bid(b) for c in ckpts for b in c['dst'].values()],
            [_bid(b) for b in snap_blocks(self.plans[rid]['snap'])] or 'off'))

    def split_at(self, rid, num_computed, num_new, forced=None, prompt_len=None, step=None):
        """调度器切块：块结尾不能跨过 K（或测试开关 r8_split_at）；按层分段末段保护；续算小段分步。返回新的 num_new。"""
        num_new = self._split_k(rid, num_computed, num_new, forced)
        st = RESUME_STEP if step is None else step
        # 续算请求；或冷算对照（r8_split_at=n）切点之后的部分 —— 两边用同样的分步，逐位/噪声比较才公平
        if (st and (rid in self.installed or (forced and num_computed >= forced)) and prompt_len is not None
                and 0 < prompt_len - num_computed <= RESUME_CAP):
            num_new = min(num_new, st)
        if LM_ON and LM_TAIL_GUARD and num_computed % LM_ROWS == 0 and num_new > LM_ROWS:
            r = num_new % LM_ROWS
            if 1 <= r <= DECODE_MAX_M:
                self.c['lm_guard'] = self.c.get('lm_guard', 0) + 1
                if self.c['lm_guard'] <= 5 or self.c['lm_guard'] % 100 == 0:
                    _log('lm-tail guard req=%s ctx0=%d rows %d -> %d（末段 %d 行不进按层分段）' % (
                        rid, num_computed, num_new, num_new - r, r))
                num_new -= r
        # R12 §12：预写回的完成事件在 step_begin 里非阻塞收尾（不动显存）。
        # 原 §11 的 split_at prefill 跟踪随推迟队列一起删除；切块结果不变。
        return num_new

    def _split_k(self, rid, num_computed, num_new, forced=None):
        Ks = []
        pl = self.plans.get(rid)
        if pl is not None and not pl['dead']:
            Ks += [c['K'] for c in pl['ckpts'] if not c['captured']]
        if forced:
            Ks.append(forced)
        for K in sorted(Ks):
            if num_computed < K < num_computed + num_new:
                return K - num_computed
        return num_new

    # ---------------------------------------------------------------- worker 侧（同进程）
    def worker_new_req(self, rid, block_ids_by_group):
        with self.lock:
            pl = self.plans.get(rid)
            if pl is not None and pl['src'] is None:
                try:
                    pl['src'] = {g: _bid(block_ids_by_group[g][0]) for g in self.mamba_gids}
                except (IndexError, TypeError):
                    pl['dead'] = True
            ent = self.restore.pop(rid, None)
            if ent is None:
                return None
            ops, blocks = ent[0], ent[1]
            h = ent[2] if len(ent) > 2 else None
            if h is not None:                                 # C3：主机→VRAM 的拷贝排进 copy_stream，这里只在计算流上等 event
                try:
                    self.xfer.wait(h)
                    self.c['xfer_wait'] = self.c.get('xfer_wait', 0) + 1
                except Exception as e:                                  # noqa: BLE001
                    _log('!!! C3 restore wait 失败（rid=%s）：%r → 冷算' % (rid, e))
                    self.c['restore_fail'] += 1
                    return None
            self.deferred += blocks                       # 下一步开头还池：拷贝已在本步排进流
            return ops

    def worker_snapshot(self, rid):
        """本步开头要拍的快照：返回 (ops, slot, snap) 或 None。只在检查点已拍（prompt 主体已算）之后。"""
        with self.lock:
            pl = self.plans.get(rid)
            if pl is None or pl['dead'] or not pl['ckpts'] or not all(c['captured'] for c in pl['ckpts']) \
                    or pl['src'] is None or not pl.get('snap'):
                return None
            sn = pl['snap']
            slot = sn['n'] % SNAP_SLOTS
            sn['n'] += 1
            sn['seq'][slot] = sn['n']
            return [(g, pl['src'][g], _bid(sn['blocks'][slot][g])) for g in self.mamba_gids], slot, sn

    def worker_chunk_done(self, rid, end):
        """返回要拍的 [(gid, src_bid, dst_bid)] 或 None。C1：命中任一未拍检查点的 K；一步只命中一个（切块保证）。"""
        with self.lock:
            pl = self.plans.get(rid)
            if pl is None or pl['dead'] or pl['src'] is None:
                return None
            for c in pl['ckpts']:
                if not c['captured'] and end == c['K']:
                    c['captured'] = True
                    pl['captured'] = all(x['captured'] for x in pl['ckpts'])
                    self.c['captured'] += 1
                    return [(g, pl['src'][g], _bid(c['dst'][g])) for g in self.mamba_gids]
            return None

    # ---------------------------------------------------------------- 结束
    def on_finish(self, rid, status_name, prompt, output, num_computed, num_placeholders, num_preemptions,
                  pop_blocks, req_flags):
        """pop_blocks() -> 每组的块列表（调用即从管理器里摘下，调用方不再释放）。返回 True = 已停车（块已被接管）。"""
        self.pf_plen.pop(rid, None)                        # R13 P1b：请求结束，分块 prefill 的 prompt 长度不再需要
        if self.multi:
            return self._finish_multi(rid, status_name, prompt, output, num_computed, num_placeholders,
                                      num_preemptions, pop_blocks, req_flags)
        with self.lock:
            self.installed.pop(rid, None)
            ent = self.restore.pop(rid, None)
            if ent is not None:                            # 续算请求还没上就结束了（中止）：检查点块直接还池
                self.pool_free(ent[1])
            pl = self.plans.pop(rid, None)
            kept = self.inherit.pop(rid, [])                # R14：命中时保留下来的旧检查点
            hist = self.call_hist.pop(rid, None)             # §77：命中会话的调用记录（含本请求）
            msig = self._finish_mmsig(rid, req_flags)        # 0.8.7 A：本会话的图片签名（纯文本 ()）
            why = None
            if status_name not in FINISH_OK:
                why = 'status %s' % status_name
            elif num_preemptions:
                why = 'preempted %d' % num_preemptions
            elif req_flags.get('park') == 0:
                why = 'r8_park=0'
            elif msig is None:
                why = 'mmsig 入场/结束不一致'
                self._mm_inc('mm_sig_mismatch')
                _log('!!! VSTRA R8 mmsig 入场/结束签名不一致 req=%s → 不停车（累计 %d）' % (
                    rid, self.c['mm_sig_mismatch']))
            elif len(prompt) < MIN_TOKENS:
                why = None if pl is None else 'short'
            tokens = None
            case_a = (CASE_A and num_placeholders == 0 and num_computed == len(prompt) + len(output) - 1
                      and req_flags.get('force_b') != 1)
            ckpts = [] if pl is None or pl['dead'] else pl['ckpts']
            captured = [c for c in ckpts if c['captured']]
            ckpt = bool(captured or kept)
            if req_flags.get('force_b') == 1 and pl is not None and pl.get('snap'):
                self.pool_free(snap_blocks(pl['snap']))         # 测试开关 r8_force_b：只留检查点
                pl['snap'] = None
            if why is None and len(prompt) >= MIN_TOKENS and (case_a or ckpt):
                tokens = list(prompt) + list(output)            # 只有真要停车才复制提示词（16K/32K）
                blocks = pop_blocks()
                if len(blocks) != len(self.kinds):
                    self.pool_free(list(reversed([b for g in blocks for b in g])))
                    if pl is not None:
                        self._free_plan(pl)
                    self._free_kept(kept)
                    self.c['park_refused'] += 1
                    _log('!!! park refused req=%s: %d groups' % (rid, len(blocks)))
                    return True
                if self.park is not None:
                    self.drop('replaced')
                snap = pl.get('snap') if pl is not None and not pl['dead'] else None
                if snap is not None and not any(x is not None for x in snap['seq']):
                    self.pool_free(snap_blocks(snap))          # 一次都没拍（结束在 prefill 步）
                    snap = None
                for c in ckpts:
                    if not c['captured']:
                        self.pool_free(list(c['dst'].values()))   # 检查点没拍成：块直接还
                        c['dst'] = {}
                park_ckpts = [{'name': c['name'], 'K': c['K'], 'blocks': c['dst']} for c in captured] + kept
                self.park = Park(rid, tokens, len(prompt), num_computed, case_a,
                                 (captured or kept)[0]['K'], ckpt, blocks,
                                 (captured or kept)[0].get('blocks') or (captured or kept)[0].get('dst') or {},
                                 snap, ckpts=park_ckpts)
                self.park.mmsig = msig
                if pl is not None:
                    pl['snap'] = None
                self.c['park'] += 1
                if msig:
                    self._mm_inc('mm_park')
                _log('park req=%s tokens=%d P=%d n_end=%d caseA=%s Ks=%s keep=%s snaps=%s (placeholders %d)%s' % (
                    rid, len(tokens), len(prompt), num_computed, case_a,
                    [(c['name'], c['K']) for c in park_ckpts] or None,
                    [c['K'] for c in kept] or None,
                    snap['n'] if snap else 0, num_placeholders, self._mm_txt(msig, 0)))
                return True
            if pl is not None:
                self._free_plan(pl)
            if kept:
                self._free_kept(kept)
            if why or len(prompt) >= MIN_TOKENS:
                self.c['park_refused'] += 1
                _log('no park req=%s (%s)' % (rid, why or 'no usable state: caseA %s ckpt %s' % (case_a, ckpt)))
            return False

    def _finish_multi(self, rid, status_name, prompt, output, num_computed, num_placeholders, num_preemptions,
                      pop_blocks, req_flags):
        """C3 停车：检查点停车（情形 A / 快照一律不用），会话进多会话表；停车即异步预写回主机（R12 §12，
        显存块保留，命中用显存那份，需要显存时再释放）。"""
        with self.lock:
            self.tick += 1
            self.installed.pop(rid, None)
            ent = self.restore.pop(rid, None)
            if ent is not None:                            # 续算请求还没上就结束了（中止）
                self.pool_free(ent[1])
                # 主机拷贝的句柄由 _copy_in 已经登记在 host_pending（含 consume / unpin），这里不重复登记
            pl = self.plans.pop(rid, None)
            kept = self.inherit.pop(rid, [])                # R14：命中时保留下来的旧检查点
            hist = self.call_hist.pop(rid, None)             # §77：命中会话的调用记录（含本请求）
            msig = self._finish_mmsig(rid, req_flags)        # 0.8.7 A：本会话的图片签名（纯文本 ()）
            why = None
            if status_name not in FINISH_OK:
                why = 'status %s' % status_name
            elif num_preemptions:
                why = 'preempted %d' % num_preemptions
            elif req_flags.get('park') == 0:
                why = 'r8_park=0'
            elif msig is None:
                why = 'mmsig 入场/结束不一致'
                self._mm_inc('mm_sig_mismatch')
                _log('!!! VSTRA R8 mmsig 入场/结束签名不一致 req=%s → 不停车（累计 %d）' % (
                    rid, self.c['mm_sig_mismatch']))
            elif len(prompt) < MIN_TOKENS:
                why = None if pl is None else 'short'
            tokens = None
            ckpts = [] if pl is None or pl['dead'] else pl['ckpts']
            captured = [c for c in ckpts if c['captured']]
            if why is None and len(prompt) >= MIN_TOKENS and (captured or kept):
                tokens = list(prompt) + list(output)        # 只有真要停车才复制提示词（16K/32K）
                blocks = pop_blocks()
                if len(blocks) != len(self.kinds):
                    self.pool_free(list(reversed([b for g in blocks for b in g])))
                    if pl is not None:
                        self._free_plan(pl)
                    self._free_kept(kept)
                    self.c['park_refused'] += 1
                    _log('!!! park refused req=%s: %d groups' % (rid, len(blocks)))
                    self._tim_print(rid)
                    return True
                for c in ckpts:
                    if not c['captured']:
                        self.pool_free(list(c['dst'].values()))
                        c['dst'] = {}
                if pl is not None and pl.get('snap'):      # MULTI=1 强制关快照；这里只是兜底
                    self.pool_free(snap_blocks(pl['snap']))
                    pl['snap'] = None
                park_ckpts = ([{'name': c['name'], 'K': c['K'], 'blocks': c['dst'], 'captured': True}
                               for c in captured] + kept)
                # R14 B2-W4：GEOBACK=1 时与新拍检查点合并后按几何阶梯裁剪（GEOBACK=0 原样返回）。
                park_ckpts = self._ladder_merge(rid, park_ckpts)
                kept = [c for c in park_ckpts if c.get('keep')]
                inh_bytes = sum(int(slot.get('bytes') or 0) for c in kept
                                for slot in (c.get('host') or {}).values())
                sess = Park(rid, tokens, len(prompt), num_computed, False,
                            park_ckpts[0]['K'], True, blocks,
                            park_ckpts[0].get('blocks') or park_ckpts[0].get('dst') or {},
                            None, ckpts=park_ckpts)
                sess.mmsig = msig                             # 0.8.7 A：先于 _register_shared（锚点键/签名要用）
                self.sid += 1
                sess.sid = self.sid
                sess.state = 'PARKED'
                sess.vram = True
                sess.seg_inh = int(inh_bytes)                 # 继承检查点的主机槽（C3SEG occ 的一部分）
                sess.last_used = self.tick
                sess.t_call = time.time()
                sess.t_calls = _calls_add(hist, rid, sess.t_call)
                self.sessions[sess.sid] = sess
                self._register_shared(sess)
                self.c['park'] += 1
                if msig:
                    self._mm_inc('mm_park')
                _log('park req=%s tokens=%d P=%d 多会话 sid=%d Ks=%s keep=%s 共享锚点 %s%s' % (
                    rid, len(tokens), len(prompt), sess.sid, [(c['name'], c['K']) for c in park_ckpts],
                    [c['K'] for c in kept] or None,
                    [k[:8] for k in (c.get('skey') for c in park_ckpts) if k] or None, self._mm_txt(msig, 0)))
                self._prewrite(sess)                       # R12 §12：请求结束立刻异步 D2H（显存保留）
                if inh_bytes:                              # 继承来的主机槽不计入本次 D2H 的 sess.bytes
                    sess.bytes = (sess.bytes or 0) + inh_bytes
                self._balance_vram()
                self._tim_print(rid)
                return True
            if pl is not None:
                self._free_plan(pl)
            if kept:
                self._free_kept(kept)
            if why or len(prompt) >= MIN_TOKENS:
                self.c['park_refused'] += 1
                _log('no park req=%s (%s)' % (rid, why or 'no usable ckpt'))
            self._tim_print(rid)
            return False

    def _free_plan(self, pl):
        pl['dead'] = True
        for c in pl.get('ckpts', ()):
            if c.get('dst'):
                self.pool_free(list(c['dst'].values()))
                c['dst'] = {}
        if pl.get('snap'):
            self.pool_free(snap_blocks(pl['snap']))
            pl['snap'] = None

    # ---------------------------------------------------------------- 释放
    def drop(self, reason):
        with self.lock:
            if self.multi:
                return self._drop_lru(reason)
            p, self.park = self.park, None
            if p is None:
                return 0
            blocks = [b for g in p.blocks for b in g]
            self.pool_free(list(reversed(blocks)))
            ckb = park_ckpt_blocks(p)
            if ckb:
                self.pool_free(ckb)
            if p.snap:
                self.pool_free(snap_blocks(p.snap))
            self.c['drop'] += 1
            _log('drop park req=%s (%s): %d blocks back' % (p.rid, reason, len(blocks)))
            return len(blocks)

    def reclaim(self, reason, park_only=False):
        """分配失败时调用：停车 + 尚未拍到的检查点计划全部让位。返回还回去的块数。
        R8 阶段 1（r8w1 needle100K 的教训：新的 100K 请求分配失败 → 连它自己的检查点计划也被让掉，下一轮只能冷算）：
        park_only=True 只放停车（第一步），仍不够才放计划（第二步，由调用方再调一次）。
        C3 MULTI=1：先放 VRAM 里的停车会话，再放主机驻留的（按 LRU）。"""
        with self.lock:
            if self.multi:
                n = 0
                # R12 §12：先释放预写回会话的显存（副本已完成直接还、在途等剩余；无拷贝），
                # 比整段淘汰更划算；只有还不够才走下面的淘汰。
                n += self._release_for_need(0)
                if RECLAIM_IDLE:
                    # R14 P0-1：200K 活锁的根因是 8 个无主共享锚点（owner 已消失、refs=0）占着
                    # ~15 个块，reclaim 以前从不碰 self.shared。这里先回收无主锚点与孤儿 keep，
                    # 不丢任何可命中的前缀；park_only 时够用就返回，连会话都不淘汰。
                    n += self._evict_idle_shared()[0]
                    n += self._reclaim_orphan_keep()
                ledger_logged = False
                if ANCHOR_LOG and self.shared and not self.sessions and not any(
                        not pl.get('dead') for pl in self.plans.values()):
                    tot = sum(len(sh.get('blocks') or {}) for sh in self.shared.values())
                    _log('C3 分配失败无可放会话，只剩共享锚点 %d 个占 %d 块：%s' % (
                        len(self.shared), tot, self._shared_ledger()))
                    ledger_logged = True
                if park_only and n:
                    self.c['evict'] += 1
                    return n
                vs = sorted([s for s in self.sessions.values() if s.vram and s.state == 'PARKED'],
                            key=lambda s: -s.sid)
                for s in vs:
                    n += self._drop_session(s, reason)
                    if park_only and n:
                        break
                if not (park_only and n):
                    hs = sorted([s for s in self.sessions.values()
                                 if not s.vram and s.state == 'PARKED' and s.pins == 0],
                                key=lambda s: (s.last_used, s.sid))
                    for s in hs[:4]:
                        n += self._drop_session(s, reason)
                        if park_only and n:
                            break
                for rid, pl in self.plans.items():
                    dst = sum(len(c.get('dst') or ()) for c in pl.get('ckpts', ()))
                    if not pl['dead'] and (dst or pl.get('snap')):
                        n += dst + len(snap_blocks(pl.get('snap')))
                        self._free_plan(pl)
                        _log('drop plan req=%s (%s)' % (rid, reason))
                if ANCHOR_LOG and not ledger_logged and self.shared and not self.sessions and not any(
                        not pl.get('dead') for pl in self.plans.values()):
                    tot = sum(len(sh.get('blocks') or {}) for sh in self.shared.values())
                    _log('C3 分配失败无可放会话，只剩共享锚点 %d 个占 %d 块：%s' % (
                        len(self.shared), tot, self._shared_ledger()))
                if n:
                    self.c['evict'] += 1
                return n
            n = self.drop(reason)
            if park_only:
                if n:
                    self.c['evict'] += 1
                return n
            for rid, pl in self.plans.items():
                dst = sum(len(c.get('dst') or ()) for c in pl.get('ckpts', ()))
                if not pl['dead'] and (dst or pl.get('snap')):
                    n += dst + len(snap_blocks(pl.get('snap')))
                    self._free_plan(pl)
                    _log('drop plan req=%s (%s)' % (rid, reason))
            if n:
                self.c['evict'] += 1
            return n

    # ---------------------------------------------------------------- R15 守护回调（只置标志）
    def _r15_cb_freeze(self, _lv):
        if self.r15['frozen']:
            return None
        self.r15['frozen'] = True
        return 'host 停收新预写回'

    def _r15_cb_unfreeze(self, _lv):
        """守护回到 G0 时调用（r15f1 发现：冻结后永不解除）。已关闭（off：c3geom 不一致 / G3）的不解冻。"""
        if not self.r15['frozen'] or self.r15['off']:
            return None
        self.r15['frozen'] = False
        return 'host 恢复收新预写回'

    def _r15_cb_shrink(self, _lv):
        a = self.arena
        if a is None or a.slab is None or self.r15['off']:
            return None
        blk = getattr(a, 'slab_blk', 0) or (512 << 20)
        live = a.slab_n - self.r15['pend']
        if live - blk < R15_SLAB_MIN:
            return None
        self.r15['pend'] += blk
        self.r15['shrunk'] = self.r15.get('shrunk', 0) + blk           # G-fix：压力消失后可补回
        return '%.2f→%.2f GiB（待 step_begin 执行）' % (live / GIB, (live - blk) / GIB)

    def _r15_cb_regrow(self, _lv):
        """G-fix：守护压力消失后恢复 C3（G2 收缩 / G3 关闭之后）。只发起后台补回；挂上在 step_begin 里做。

        本来就是满的 / c3geom 不一致等原因关的（不是守护关的）→ 不恢复。"""
        if self.r15.get('regrow') == 'wait':
            return None
        a = self.arena
        if a is None or not self.r15.get('late_done') or self.r15.get('closed_hard'):
            return None
        if self.r15['pend']:
            return None                                   # 收缩还没执行完
        vb = _R15R8.get('vb')
        if vb is None or not hasattr(vb, 'slab_regrow'):
            return None
        live = a.slab_n if a.slab is not None else 0
        if not self.r15['off'] and self.r15.get('shrunk', 0) <= 0:
            return None                                   # 没被守护收缩/关闭过
        msg = vb.slab_regrow()
        if not msg:
            return None
        self.r15['regrow'] = 'wait'
        return 'host 恢复发起（在用 %.2f GiB；%s）' % (live / GIB, msg)

    def _r15_regrow_tick(self):
        """step_begin（持锁）：后台补回完成 → 挂上 / 延长平板视图，解除 off。失败 → 保持现状并打日志。"""
        st = _R15R8['vb'].slab_regrow_state()
        if st.get('state') == 'running':
            return
        self.r15['regrow'] = None
        if st.get('state') != 'done':
            _log('VSTRA R8 C3 恢复：未补回（%s）→ 保持现状（%s）' % (
                st.get('why') or st.get('state'), '主机层关' if self.r15['off'] else
                '平板 %.2f GiB' % ((self.arena.slab_n if self.arena.slab is not None else 0) / GIB)))
            return
        a = self.arena
        tot = int(st.get('bytes') or 0)
        if a.slab is None:
            got = a._r15_attach(tot)
            if not got:
                _log('!!! VSTRA R8 C3 恢复：挂上失败 → 主机层保持关')
                return
            a.r15_defer = False
        else:
            import ctypes
            import torch
            blocks = _R15R8['vb'].arena().slab_live()
            base = blocks[0].ptr
            if base != a.slab.data_ptr() or sum(b.nbytes for b in blocks) != tot:
                _log('!!! VSTRA R8 C3 恢复：平板块与在用视图不连续 → 保持 %.2f GiB' % (a.slab_n / GIB))
                return

            def _unreg(p):
                lib = _HREG.get('lib')
                fn = getattr(lib, 'hipHostUnregister', None) or getattr(lib, 'cudaHostUnregister', None)
                if fn is not None:
                    fn(ctypes.c_void_p(int(p)))
            for b in blocks:
                if not b.registered and not b.register(lambda p, n: _host_register(p, n)[0], _unreg):
                    _log('!!! VSTRA R8 C3 恢复：新块注册失败（%s）→ 保持 %.2f GiB' % (_HREG.get('label'), a.slab_n / GIB))
                    return
            a.slab = torch.frombuffer((ctypes.c_uint8 * tot).from_address(base), dtype=torch.uint8)
            a.slab_n = tot
            a.t['pinned']['cap'] = tot
            if a.slab_meta:
                a.slab_meta['cap'] = tot
                a.slab_meta['blocks'] = len(blocks)
        was_off = self.r15['off']
        self.r15['off'] = False
        self.r15['shrunk'] = 0
        self.r15['late_off'] = False
        if was_off and self.r15.get('frozen_by_off'):
            self.r15['frozen'] = False
        self.r15['frozen_by_off'] = False
        if self.disk_dir and not self.disk_on:
            _log('VSTRA R8 C3 恢复：NVMe 层保持关（守护关闭时已关，需重建才重开）')
        _log('VSTRA R8 C3 恢复完成 平板 %.2f GiB（%s；可停车）' % (tot / GIB, '主机层重开' if was_off else '收缩后补回'))

    def _r15_cb_off(self, _lv):
        a = self.arena
        if a is None or a.slab is None or self.r15['off']:
            return None
        self.r15['frozen_by_off'] = not self.r15['frozen']
        self.r15['frozen'] = True
        self.r15['off'] = True
        self.r15['pend'] = a.slab_n
        return 'host off（%.2f GiB 待释放）' % (a.slab_n / GIB)

    def _r15_tail_owners(self, target):
        """平板 [target, slab_n) 里有缓冲的会话与锚点。"""
        a = self.arena
        hot = {p for p, (off, al) in a.slab_map.items() if off + al > target}
        if not hot:
            return [], []

        def _in(slot):
            b = (slot or {}).get('buf')
            if b is None:
                return False
            for t in (b if isinstance(b, (list, tuple)) else [b]):
                try:
                    if int(t.data_ptr()) in hot:
                        return True
                except Exception:                                   # noqa: BLE001
                    pass
            return False
        sess = []
        for s in list(self.sessions.values()):
            slots = [x for v in (s.host_kv or {}).values() for x in v]
            slots += [x for c in (s.ckpts or ()) for x in (c.get('host') or {}).values()]
            if any(_in(x) for x in slots):
                sess.append(s)
        anc = [k for k, sh in self.shared.items() if any(_in(x) for x in (sh.get('host') or {}).values())]
        for k in anc:
            own = self.shared[k].get('owner')
            if own in self.sessions and self.sessions[own] not in sess:
                sess.append(self.sessions[own])
        return sess, anc

    def _disk_wait_move(self, sess, timeout=30.0):
        """等一个已排队的写盘完成并移动会话到 NVMe；成功返回 True（主机槽已释放）。"""
        t0 = time.time()
        while time.time() - t0 < timeout:
            try:
                self._disk_reap()
            except Exception:                                  # noqa: BLE001
                pass
            if sess.disk is not None and not sess.host_ready:
                return True
            tok = sess.disk_w
            if tok is None:
                return sess.disk is not None
            if tok.get('done'):
                time.sleep(0.005)
                continue
            time.sleep(0.01)
        return sess.disk is not None

    def _r15_apply_shrink(self):
        """在 step_begin（持锁）里执行守护请求的收缩：淘汰尾部块上的会话/锚点 → 缩 slab_n → 释放块。"""
        a = self.arena
        blk = getattr(a, 'slab_blk', 0) or (512 << 20)
        target = max(0, a.slab_n - self.r15['pend'])
        target -= target % blk
        if a.pool_bytes:
            a.pool_trim(a.pool_bytes)
        sess, anc = self._r15_tail_owners(target)
        for s in sess:
            if s.state == 'PARKED' and s.pins == 0:
                # 设计 §4.3 最后一条：G2 收缩时块上的会话**先落 NVMe 再释放**。
                moved = False
                if self.disk_on and s.disk is None and s.disk_w is None:
                    try:
                        if self._disk_enqueue(s):
                            moved = self._disk_wait_move(s)
                    except Exception as e:                          # noqa: BLE001
                        _log('!!! C3 NVMe 守护收缩落盘异常 sid=%s %r' % (s.sid, e))
                if moved:
                    _log('C3 NVMe 守护收缩：sid=%s 先落盘（%d 字节）再释放平板' % (
                        s.sid, int((s.disk or {}).get('bytes') or 0)))
                elif s.host_ready:
                    self._drop_session(s, 'R15 守护收缩')
        if anc:
            self._evict_idle_shared(need=1 << 62)
        if any(off + al > target for off, al in a.slab_map.values()):
            return False                                            # 还有在用的缓冲：下一步再试
        a.slab_free = [(o, min(n, target - o)) for o, n in a.slab_free if o < target]
        a.slab_free = [(o, n) for o, n in a.slab_free if n > 0]
        a.slab_cur = min(a.slab_cur, target)
        freed_v = a.slab_n - target
        a.slab_n = target
        a.t['pinned']['cap'] = min(a.t['pinned']['cap'], target)
        got = _R15R8['vb'].arena().shrink_slab(freed_v, min_bytes=0)
        self.r15['pend'] = 0
        self.r15['done'] += 1
        if target == 0:
            a.slab = None
            self._disk_host_off('平板收缩到 0')
        _log('VSTRA R8 平板收缩 %.2f→%.2f GiB（淘汰会话 %d、锚点 %d；分配器释放 %.2f GiB）%s' % (
            (target + freed_v) / GIB, target / GIB, len(sess), len(anc), got / GIB,
            '；主机热层关' if target == 0 else ''))
        return True

    # ---------------------------------------------------------------- R15 c3geom / C3SEG / C3ACCT
    def _r15_close_host(self, why):
        """关 C3 主机层：停收、平板额度 0、NVMe 一起关（守护保留，与本文件"平板关"同路）。"""
        self.r15['closed_hard'] = True                    # G-fix：不是守护关的，守护恢复不碰
        self.r15['frozen'] = True
        self.r15['off'] = True
        self.r15['late_done'] = True
        self.r15['late_off'] = True
        if self.arena is not None:
            self.arena.r15_defer = True
            self.arena.t['pinned']['cap'] = 0
            if self.arena.slab is not None:
                self.r15['pend'] = self.arena.slab_n       # step_begin 收缩到 0
        self._disk_host_off(why)

    def _r15_c3geom_check(self):
        """起服务：从引擎 kv cache spec / xfer.bytes_of 读实际组几何，与计划 c3geom 逐字节比对。

        读不到 runner（worker 还没装好）→ 返回 False，下一次 step_begin 再试。
        没有计划或计划没有 c3geom（非 R15 / 旧计划）→ 不打、不影响原行为。
        """
        if self.r15.get('geom_done'):
            return True
        plan = _R15R8.get('plan') or {}
        pg = plan.get('c3geom') or {}
        if not pg or not self.multi:
            self.r15['geom_done'] = True
            return True
        runner = _RUN.get('self')
        if runner is None:
            return False
        kinds = list(self.kinds or ())
        attn = next((i for i, (k, _b) in enumerate(kinds) if k == 'attn'), None)
        state = next((i for i, (k, _b) in enumerate(kinds) if k == 'state'), None)
        # R15 窗 7 r15d1 修正（主脑 12-05）：各 state 组页字节**不相等**（r15d1 X:482 第一个组 41,591,808），
        # 只能比"各 state 组页字节之和"= 计划 state_page×state_groups（=125,048,000，一个检查点）。
        # vLLM 的 spec.page_size_bytes 是**单层**页（MambaSpec/AttentionSpec 源码，镜像内核过），bytes_of(组)
        # 是该组所有层张量之和 → 交叉核对改为"每组实搬 ≤ 组内层数 × spec 单层页"；读不到层数只记录不判。
        st_ids = [i for i, (k, _b) in enumerate(kinds) if k == 'state']
        spec_pg = {}
        spec_nl = {}
        spec_kv = spec_block = 0
        spec_bad = False
        try:
            cfg = getattr(runner, 'kv_cache_config', None)
            gs = list(getattr(cfg, 'kv_cache_groups', ()) or ())
            if len(gs) == len(kinds):
                for i in range(len(gs)):
                    sp = getattr(gs[i], 'kv_cache_spec', None)
                    spec_pg[i] = int(getattr(sp, 'page_size_bytes', 0) or 0)
                    spec_nl[i] = len(getattr(gs[i], 'layer_names', None) or ())
                if attn is not None:
                    spec_kv = spec_pg.get(attn, 0)
                    spec_block = int(getattr(getattr(gs[attn], 'kv_cache_spec', None), 'block_size', 0) or 0)
        except Exception:                                  # noqa: BLE001
            pass

        def _bof(gid):
            try:
                return int(self.xfer.bytes_of(gid, 0) or 0)
            except Exception:                              # noqa: BLE001
                return 0
        kv_page = _bof(attn) if attn is not None else 0
        st_pages = [_bof(g) for g in st_ids]
        spec_known = bool(spec_pg) and all(spec_nl.get(i) for i in range(len(kinds)))
        if spec_known:
            for g in range(len(kinds)):
                b = kv_page if g == attn else (st_pages[st_ids.index(g)] if g in st_ids else 0)
                if b and spec_pg.get(g) and b > spec_nl[g] * spec_pg[g]:
                    spec_bad = True
        block = int(kinds[attn][1] or 0) if attn is not None else 0
        block = block or spec_block
        if not (kv_page and block and st_pages and all(st_pages)):
            return False                               # 还读不到实际几何：下一次 step_begin 再试（不误关）
        st_sum = sum(st_pages)
        st_groups = len(st_ids)
        # R15 识图+C3（12-05 主脑）：计划器在识图开时给 c3geom.state_sum（环形组 29120 ≠ 不开时 26816），
        # 优先用它；旧计划没有该字段时退回 state_page × state_groups（逐位旧行为）。
        plan_sum = int(pg.get('state_sum') or 0) or (
            int(pg.get('state_page') or 0) * int(pg.get('state_groups') or 0))
        # spec 交叉核对只记录（spec_ok=1/0/-1），不进 match：单层页×层数与实搬的对应在真引擎上还没核过
        # （r15d1 第一个 state 组 41,591,808 不是 mamba 单层页的整数倍）；窗 8 拿真值后再定。
        match = (attn is not None and st_ids
                 and kv_page == int(pg.get('kv_page') or 0)
                 and block == int(pg.get('block') or 0)
                 and st_groups == int(pg.get('state_groups') or 0)
                 and st_sum == plan_sum)
        st_page = st_sum // max(1, st_groups)
        _log('VSTRA ITEM c3geom kv_page=%d state_page=%d block=%d groups=%d plan_kv_page=%d '
             'plan_state_page=%d plan_block=%d match=%d state_pages=%s state_sum=%d plan_state_sum=%d '
             'spec_pages=%s spec_layers=%s spec_ok=%d'
             % (kv_page, st_page, block, len(kinds), int(pg.get('kv_page') or 0),
                int(pg.get('state_page') or 0), int(pg.get('block') or 0), int(bool(match)),
                ','.join(str(b) for b in st_pages), st_sum, plan_sum,
                ','.join(str(spec_pg.get(i, 0)) for i in range(len(kinds))),
                ','.join(str(spec_nl.get(i, 0)) for i in range(len(kinds))),
                (0 if spec_bad else 1) if spec_known else -1))
        self.r15['geom_done'] = True
        if not match:
            _log('!!! VSTRA R8 c3geom 不一致（引擎 kv_page=%d block=%d groups=%d state_sum=%d；'
                 '计划 kv_page=%d block=%d state_groups=%d state_sum=%d；spec 交叉核对（只记录）：%s）'
                 '→ 关 C3 主机层（平板关；NVMe 一起关）'
                 % (kv_page, block, len(kinds), st_sum, int(pg.get('kv_page') or 0),
                    int(pg.get('block') or 0), int(pg.get('state_groups') or 0), plan_sum,
                    '否' if spec_bad else '是'))
            self._r15_close_host('c3geom 不一致')
        return True

    def _c3_plan_seg_ctx(self, ntok):
        """按计划 c3geom + ckpt_cap 现算一个 ntok 会话的单段字节（与规划器同公式）。"""
        p = _R15R8.get('plan') or {}
        cg = p.get('c3geom') or {}
        try:
            cap = int(p.get('ckpt_cap') or 0)
            blk = int(cg.get('block') or 0)
            kvp = int(cg.get('kv_page') or 0)
            groups = int(cg.get('state_groups') or 0)
            stp = int(cg.get('state_page') or 0)
        except (TypeError, ValueError):
            return 0
        if not (cap and blk and kvp and groups and stp):
            return 0
        return -(-int(ntok) // blk) * kvp + cap * groups * stp

    def _c3seg_line(self, sess, nblocks):
        """每会话预写回完成行（窗 7 的 c3segreal 取数；pinned_delta 只记录）。"""
        p = _R15R8.get('plan') or {}
        need = int(getattr(sess, 'seg_bytes', 0) or 0)
        inh = int(getattr(sess, 'seg_inh', 0) or 0)
        owned = int(self.arena.t['pinned']['owned']) if self.arena is not None else 0
        delta = owned - int(getattr(sess, 'pin0', owned) or 0)
        toks = len(getattr(sess, 'tokens', None) or ())
        # 本会话拥有的共享锚点主机字节单列：规划器 ckpt_cap 只管私有检查点，c3segreal 判 occ_private
        sid = getattr(sess, 'sid', None)
        anch = sum(self._pin_slot_bytes(sl) for sh in (self.shared or {}).values()
                   if sh.get('owner') == sid for sl in (sh.get('host') or {}).values())
        occ = need + inh
        return ('VSTRA C3SEG sid=%s tokens=%d kv_blocks=%d state_blocks=%d inh_bytes=%d occ_bytes=%d '
                'anchor_bytes=%d occ_private=%d pinned_delta=%d plan_seg=%d plan_seg_ctx=%d'
                % (sid if sid is not None else '?', toks, int(getattr(sess, 'seg_kv', 0) or 0),
                   int(getattr(sess, 'seg_state', 0) or 0), inh, occ, anch, occ - anch, delta,
                   int(p.get('seg32k') or 0), self._c3_plan_seg_ctx(toks)))

    @staticmethod
    def _pin_slot_bytes(slot):
        if slot is None or not slot.get('owned') or slot.get('tier') != 'pinned':
            return 0
        return int(slot.get('bytes') or 0)

    def _c3acct_cap(self):
        """主机层 S（字节）与来源：有计划 items.c3.bytes 就用计划值，否则用 arena 平板容量。"""
        p = _R15R8.get('plan') or {}
        c3 = ((p.get('items') or {}).get('c3') or {})
        try:
            cap = int(c3.get('bytes') or 0)
        except (TypeError, ValueError):
            cap = 0
        if cap > 0:
            return cap, 'plan'
        a = self.arena
        if a is not None and a.slab is not None:
            try:
                c = int(a.t['pinned']['cap'])
            except (KeyError, TypeError, ValueError):
                c = 0
            if c > 0:
                return c, 'arena'
            return int(a.slab_n), 'slab'
        return 0, 'none'

    def _c3acct_values(self):
        """平板账：会话私有实占 + 全部锚点（自有+无主+继承中转）对 pinned owned，逐字节。

        R15 任务 Q：新口径拆成 `sum_occ_private`（会话 occ 减其自有锚点）与 `anchors_all`
        （全部锚点主机字节：自有 + 无主 + 继承中转）。恒等式（c3anchor 用）：
            pinned_used = sum_occ_private + anchors_all + diff
        旧口径字段（sum_occ / anchors）保留：sum_occ = sum_occ_private + 自有锚点，
        anchors = 无主锚点 + 继承中转；两者之和与旧实现逐字节相同。"""
        anch_by_owner = {}
        anchors = 0
        nanchor = 0
        for sh in (self.shared or {}).values():
            hb = sum(self._pin_slot_bytes(s) for s in (sh.get('host') or {}).values())
            if hb:
                nanchor += 1
            own = sh.get('owner')
            if own in self.sessions:
                anch_by_owner[own] = anch_by_owner.get(own, 0) + hb
            else:
                anchors += hb
        sum_occ_private = 0
        for sid, s in self.sessions.items():
            b = sum(self._pin_slot_bytes(sl) for slots in (s.host_kv or {}).values() for sl in slots)
            for ck in (s.ckpts or ()):
                for sl in (ck.get('host') or {}).values():
                    b += self._pin_slot_bytes(sl)
            sum_occ_private += b                        # 会话私有实占（不含它拥有的共享锚点）
        for kept in (self.inherit or {}).values():      # 命中后未并入新会话的继承槽（非会话、非锚点）
            for ck in kept:
                for sl in (ck.get('host') or {}).values():
                    anchors += self._pin_slot_bytes(sl)
        anchors_own = sum(anch_by_owner.values())
        sum_occ = sum_occ_private + anchors_own        # 旧口径：自有锚点也算会话实占
        anchors_all = anchors + anchors_own
        pinned = int(self.arena.t['pinned']['owned']) if self.arena is not None else 0
        cap, cap_src = self._c3acct_cap()
        return {'sum_occ': sum_occ, 'anchors': anchors, 'pinned': pinned,
                'diff': pinned - sum_occ - anchors, 'nsess': len(self.sessions),
                'nanchor': nanchor, 'sum_occ_private': sum_occ_private,
                'anchors_all': anchors_all, 'anchors_own': anchors_own,
                'cap': cap, 'cap_src': cap_src}

    def _c3acct(self, why):
        v = self._c3acct_values()
        _log('VSTRA C3ACCT why=%s sum_occ=%d anchors=%d pinned_used=%d diff=%d nsess=%d nanchor=%d '
             'sum_occ_private=%d anchors_all=%d cap=%d cap_src=%s'
             % (why, v['sum_occ'], v['anchors'], v['pinned'], v['diff'], v['nsess'], v['nanchor'],
                v['sum_occ_private'], v['anchors_all'], v['cap'], v['cap_src']))
        return v

    def _c3host_snap(self):
        """主机层占用快照（只读，给 C3EVICT 计数）：各会话私有字节、锚点条目数/字节。"""
        sess = {}
        for sid, s in (self.sessions or {}).items():
            b = sum(self._pin_slot_bytes(sl) for slots in (s.host_kv or {}).values() for sl in slots)
            for ck in (s.ckpts or ()):
                for sl in (ck.get('host') or {}).values():
                    b += self._pin_slot_bytes(sl)
            sess[sid] = b
        n = nb = idle_n = idle_b = 0
        for sh in (self.shared or {}).values():
            hb = sum(self._pin_slot_bytes(x) for x in (sh.get('host') or {}).values())
            if not hb:
                continue
            n += 1
            nb += hb
            if sh.get('owner') not in self.sessions:      # 无主（可被 _evict_idle_shared 先回收）
                idle_n += 1
                idle_b += hb
        for kept in (self.inherit or {}).values():        # 继承中转槽也算锚点（anchors_all 同口径）
            hb = sum(self._pin_slot_bytes(x) for ck in kept for x in (ck.get('host') or {}).values())
            if hb:
                n += 1
                nb += hb
                idle_n += 1
                idle_b += hb
        return {'sess': sess, 'anch_n': n, 'anch_b': nb,
                'idle_n': idle_n, 'idle_b': idle_b}

    def _c3evict_line(self, snap0, sess=None):
        """平板满淘汰后记一行（只记录、不判）：本次丢了哪些锚点/会话、哪个先。"""
        snap1 = self._c3host_snap()
        sess_ev = sess_b = 0
        for sid, b in snap0['sess'].items():
            b1 = snap1['sess'].get(sid, 0)
            if b > b1:
                sess_b += b - b1
                if b1 == 0:
                    sess_ev += 1
        anch_d = max(0, snap0['anch_n'] - snap1['anch_n'])
        anch_b = max(0, snap0['anch_b'] - snap1['anch_b'])
        idle_d = max(0, snap0['idle_n'] - snap1['idle_n'])
        # EVICT_IDLE_FIRST=1 时无主锚点先于会话被回收；否则先会话、最后才轮到无主锚点。
        if EVICT_IDLE_FIRST and idle_d:
            first = 'anchor'
        elif sess_ev:
            first = 'session'
        elif anch_d:
            first = 'anchor'
        else:
            first = 'none'
        _log('VSTRA C3EVICT why=slabfull first=%s anchors_dropped=%d anchor_bytes=%d '
             'sess_evicted=%d sess_bytes=%d' % (first, anch_d, anch_b, sess_ev, sess_b))
        return {'first': first, 'anchors_dropped': anch_d, 'anchor_bytes': anch_b,
                'sess_evicted': sess_ev, 'sess_bytes': sess_b}

    def _r15_late_tick(self):
        """R15 平板迟分配：第一次 step_begin 通知服务健康；分配完的下一个 step_begin 注册并挂上。

        由 step_begin 在持 CORE.lock 时调用（注册/拼视图与守护收缩同一把锁）。"""
        vb = _R15R8.get('vb')
        if vb is None or not self.r15.get('late') or self.r15.get('late_done'):
            return
        if not self.r15.get('late_seen'):
            self.r15['late_seen'] = True
            try:
                vb.service_healthy()
            except Exception as e:                              # noqa: BLE001
                _log('!!! VSTRA R8 通知服务健康失败 %r' % (e,))
        try:
            st = vb.slab_late_state()
        except Exception:                                       # noqa: BLE001
            return
        state = st.get('state')
        if state not in ('done', 'off'):
            return
        self.r15['late_done'] = True
        if state == 'off' or int(st.get('bytes') or 0) <= 0:
            self.r15['late_off'] = True               # 保持 r15_defer=True：主机层关就一直关，防护不撤
            _log('C3 主机热层 迟分配：主机层关（S\'=0；不做计划外 pinned 分配）')
            self._disk_host_off('平板迟分配 off')
            return
        nb = int(st['bytes'])
        got = self.arena._r15_attach(nb)
        if not got:
            self.r15['late_off'] = True               # 保持 r15_defer=True：防护不撤
            _log('C3 主机热层 迟分配失败 → 主机层关（给=0）')
            self._disk_host_off('平板迟分配失败')
            return
        self.arena.r15_defer = False
        self.arena.t['pinned']['cap'] = got
        vb.register_guard('c3_freeze', self._r15_cb_freeze)
        vb.register_guard('c3_unfreeze', self._r15_cb_unfreeze)
        vb.register_guard('c3_shrink', self._r15_cb_shrink)
        vb.register_guard('c3_off', self._r15_cb_off)
        if hasattr(vb, 'slab_regrow'):
            vb.register_guard('c3_regrow', self._r15_cb_regrow)         # G-fix：压力消失后恢复
        segs, _txt, _bang = _r15_seg32_line(got / GIB, _R15R8['plan'])
        pg, ug = _r15_seg32(_R15R8['plan'])
        node = (self.arena.slab_meta or {}).get('node')
        _log('C3 主机热层 迟分配完成 给=%.2f 可停车段数=%d（每段 计划=%.2f GiB r8=%.2f GiB） 节点=%s 块数=%d'
             % (got / GIB, segs, pg, ug, ('node%d' % node) if node is not None else '不绑',
                int((self.arena.slab_meta or {}).get('blocks') or 0)))
        # buffered NVMe 的过路缓冲要等平板挂上才能从统一分配器切；放不下就关 NVMe 层。
        self._disk_alloc_transit()

    def step_begin(self):
        with self.lock:
            if self.multi and not self.r15.get('geom_done'):
                try:
                    self._r15_c3geom_check()
                except Exception as e:                          # noqa: BLE001
                    _log('!!! VSTRA R8 c3geom 核对异常 %r（按不一致处理）' % (e,))
                    self.r15['geom_done'] = True
                    self._r15_close_host('c3geom 核对异常')
            if self.r15.get('late') and not self.r15.get('late_done'):
                try:
                    self._r15_late_tick()
                except Exception as e:                              # noqa: BLE001
                    _log('!!! VSTRA R8 迟分配挂上异常 %r' % (e,))
                    self.r15['late_done'] = True        # 异常也保持 r15_defer=True（主机层关）
            if self.r15['pend'] and self.arena is not None and self.arena.slab is not None:
                try:
                    self._r15_apply_shrink()
                except Exception as e:                              # noqa: BLE001
                    _log('!!! VSTRA R8 平板收缩异常 %r' % (e,))
                    self.r15['pend'] = 0
            if self.r15.get('regrow') == 'wait' and not self.r15['pend']:
                try:
                    self._r15_regrow_tick()
                except Exception as e:                              # noqa: BLE001
                    _log('!!! VSTRA R8 C3 恢复异常 %r → 保持现状' % (e,))
                    self.r15['regrow'] = None
            if self.multi and self.host_pending:
                self._reap_host()
            if self.disk_on and self.disk_tokens:
                self._disk_reap()
            if self.disk_on:
                self._disk_prewrite_tick()
                self._disk_rate()
            if self.deferred:
                d, self.deferred = self.deferred, []
                self.pool_free(d)

    # ---------------------------------------------------------------- R13 §3（P2）：NVMe 层
    def enable_disk(self, path, cap_gb, plan=None):
        """打开 NVMe 层：建目录、清空本模块前缀的文件、初始化账本（起服务/自测都走这里）。

        R15 L：`plan` = 规划器读到的 items.nvme。mode/dir/disk/过路缓冲字节都以计划为准；
        实际 O_DIRECT 在这里再实测一次（计划探测可能过时），直读不可用且计划没给过路缓冲 → 关。
        """
        self.disk_dir = os.path.abspath(path or '')
        self.disk_cap = max(0, int(float(cap_gb) * GIB))
        self.disk_on = bool(self.disk_dir) and self.disk_cap > 0
        self.disk_used = 0
        self.disk_pending = 0
        self.disk_meta = {}
        self.disk_tokens = []
        self.disk_rd_busy = threading.Event()               # 会话 7：命中读盘期间置位 → 预写线程每片让路
        self.disk_ev_lock = threading.Lock()                # 12-07：淘汰写之间串行
        self.disk_evw_n = 0                                 # 在途淘汰写个数（预写见 > 0 就让路）
        self.disk_pre_fail = 0                              # 连续预写失败次数（≥3 关预写，退回只在内存）
        self.disk_pre_off = False
        self.disk_bytes_total = 0
        self.disk_rate_bytes = 0
        self.disk_rate_t = time.time()
        self.disk_t0 = self.disk_rate_t
        self.disk_rate_logged = False
        self.disk_mode = 'off'
        self.disk_transit = None
        self.disk_transit_bytes = int((plan or {}).get('bytes') or 0)
        n = 0
        if not self.disk_on:
            _log('VSTRA ITEM nvme mode=off transit=0（目录或空间不可用）')
            return
        try:
            os.makedirs(self.disk_dir, exist_ok=True)
            for ent in os.scandir(self.disk_dir):
                if ent.is_file() and ent.name.startswith(DISK_PREFIX):
                    try:
                        os.unlink(ent.path)
                        n += 1
                    except OSError:
                        pass
        except OSError as e:
            _log('!!! C3 NVMe 层：目录不可用（%s：%r）→ 关闭磁盘层' % (self.disk_dir, e))
            self.disk_on = False
            return
        ok, why = _disk_odirect_probe(self.disk_dir)
        self.disk_odirect_ok = ok
        pmode = (plan or {}).get('mode')
        if plan is not None:
            _log('VSTRA R8 nvme 读到计划 mode=%s transit=%s disk=%s dir=%s；实际 O_DIRECT=%s（%s）' % (
                pmode, _gib_fmt(self.disk_transit_bytes),
                _gib_fmt(int(plan.get('disk') or 0)), self.disk_dir, '可用' if ok else '不可用', why))
            mode = pmode or 'off'
            if mode == 'direct' and not ok:
                _log('!!! VSTRA R8 nvme 计划=direct 但实际 O_DIRECT 不可用（%s），计划没给过路缓冲 → 关 NVMe 层' % (why,))
                mode = 'off'
            elif mode == 'buffered' and self.disk_transit_bytes <= 0:
                _log('!!! VSTRA R8 nvme 计划=buffered 但 transit=0 → 关 NVMe 层')
                mode = 'off'
        else:
            mode = 'direct' if ok else 'buffered'
            self.disk_transit_bytes = 0 if ok else int(NVME_TRANSIT_BYTES)
        self.disk_mode = mode
        if mode == 'off':
            self.disk_on = False
            _log('VSTRA ITEM nvme mode=off transit=0')
            return
        if mode == 'direct':
            self.disk_transit_bytes = 0
            _log('C3 NVMe 层 清空 n=%d（目录 %s；只删本模块前缀 %s）' % (n, self.disk_dir, DISK_PREFIX))
            _log('C3 NVMe 层：上限 %.2f GiB；层级 显存→主机热层→NVMe→丢弃（跨层 LRU，整段会话）' % (
                self.disk_cap / GIB))
            _log('C3 NVMe 格式=c3nvme3 原始字节流（O_DIRECT 直读直写，不经页缓存；4 KiB 对齐）')
            _log('VSTRA ITEM nvme mode=直读 transit=0')
            if _recent_on():
                _log('C3 NVMe 预写：只写 %.0f s 内被调用 ≥%d 次的会话，答完静置 %.0f s 没被续写就写；不够次数的不预写'
                     '（PAITON_FN_R8_DISK_RECENT_S / _N / _SETTLE_S；次数或窗口设 0 = 关）' % (
                         DISK_RECENT_S, DISK_RECENT_N, DISK_SETTLE_S))
            else:
                _log('C3 NVMe 预写：不看调用次数（PAITON_FN_R8_DISK_RECENT_S=%g _N=%d）' % (DISK_RECENT_S, DISK_RECENT_N))
            _log('C3 NVMe 淘汰：还没有盘副本的会话%s（PAITON_FN_R8_DISK_SYNC_W=%d）' % (
                '当场同步写' if DISK_SYNC_W else '直接丢弃、不当场同步写', int(DISK_SYNC_W)))
        else:
            _log('C3 NVMe 层 清空 n=%d（目录 %s；只删本模块前缀 %s）' % (n, self.disk_dir, DISK_PREFIX))
            _log('C3 NVMe 层：上限 %.2f GiB；层级 显存→主机热层→NVMe→丢弃（跨层 LRU，整段会话）' % (
                self.disk_cap / GIB))
            _log('C3 NVMe 格式=c3nvme3 原始字节流（目录不支持 O_DIRECT → 记账过路缓冲 %s）' % (
                _gib_fmt(self.disk_transit_bytes)))
            _log('VSTRA ITEM nvme mode=buffered transit=%s' % _gib_fmt(self.disk_transit_bytes))

    def _disk_alloc_transit(self):
        """buffered 模式的记账过路缓冲：用统一分配器（平板）的块，绝不自己 torch pinned。

        平板挂上后调用；放不下 → 关 NVMe 层（设计 §4.3）。"""
        if not self.disk_on or self.disk_mode != 'buffered' or self.disk_transit is not None:
            return True
        n = int(self.disk_transit_bytes)
        buf = None
        if n > 0 and self.arena is not None and self.arena.slab is not None:
            import torch
            try:
                buf = self.arena.slab_take_meta(n, torch.uint8, (n,))
            except Exception:                                      # noqa: BLE001
                buf = None
        if buf is None:
            _log('!!! VSTRA R8 nvme 过路缓冲 %s 放不下（平板空闲 %s）→ 关 NVMe 层' % (
                _gib_fmt(n), _gib_fmt(self.arena.slab_free_bytes() if self.arena is not None else 0)))
            self.disable_disk()
            return False
        self.disk_transit_buf = buf
        self.disk_transit = memoryview(buf.numpy())
        _log('C3 NVMe 过路缓冲 已记账 %s（统一分配器平板块；不新分配 pinned）' % _gib_fmt(n))
        return True

    def _disk_host_off(self, why=''):
        """平板/主机热层关 → NVMe 层一起关（设计 §4.3）。"""
        if getattr(self, 'disk_on', False):
            _log('VSTRA ITEM nvme mode=off transit=0（主机热层关：%s）' % (why or '-'))
        self.disable_disk()

    def disable_disk(self):
        """关掉磁盘层（自测用）：不再写/读/删；已落盘的文件保持不动。"""
        self.disk_on = False
        self.disk_mode = 'off'

    def _disk_rate(self):
        now = time.time()
        dt = now - self.disk_rate_t
        if dt < 3600.0:
            return
        gb = (self.disk_bytes_total - self.disk_rate_bytes) / 1e9
        _log('C3 NVMe 写入量 GB/小时=%.3f（本小时 %.3f GB；累计 %.3f GB；写入 %d 次）' % (
            gb / (dt / 3600.0), gb, self.disk_bytes_total / 1e9, self.c.get('disk_write', 0)))
        self.disk_rate_t, self.disk_rate_bytes = now, self.disk_bytes_total

    def _disk_exit_log(self):
        try:
            dt = max(1e-9, time.time() - getattr(self, 'disk_t0', time.time()))
            _log('C3 NVMe 写入量 GB/小时=%.3f（退出；累计 %.3f GB；写入 %d 次；%.1f 分钟）' % (
                (self.disk_bytes_total / 1e9) / (dt / 3600.0), self.disk_bytes_total / 1e9,
                self.c.get('disk_write', 0), dt / 60.0))
        except Exception:                                          # noqa: BLE001
            pass

    def _disk_files(self):
        try:
            return sum(1 for ent in os.scandir(self.disk_dir)
                       if ent.is_file() and ent.name.startswith(DISK_PREFIX))
        except OSError:
            return 0

    def _disk_prewrite_tick(self):
        """会话 7：step_begin（持锁）里挑主机副本已完成、停车超过延迟的会话后台预写（同时在途 ≤ INFLIGHT）。
        只在直写模式做（buffered 要经页缓存，不做）；pinned 余量紧（< 上限×PRESS）时不等延迟。"""
        if (not DISK_PREWRITE or not self.disk_on or getattr(self, 'disk_mode', '') != 'direct'
                or getattr(self, 'disk_pre_off', False) or self.arena is None):
            return
        inflight = sum(1 for t in self.disk_tokens if t.get('pre') and not t.get('done'))
        if inflight >= DISK_PREWRITE_INFLIGHT:
            return
        now = time.time()
        # §80：按次数规则开启时，能进候选的会话都已在窗口内被调用 ≥N 次（对话在进行）→ 不再按主机层余量等延迟，
        # 只等"答完静置 DISK_SETTLE_S 秒"（默认 5 s）
        delay = DISK_SETTLE_S if _recent_on() else self._disk_prewrite_delay()
        cand = [x for x in self.sessions.values()
                if x.state == 'PARKED' and x.host_ready and not x.pre and x.pins == 0
                and x.disk is None and x.disk_w is None and getattr(x, 'disk_copy', None) is None
                and now - (getattr(x, 't_host', 0.0) or now) >= delay
                and (not _recent_on() or _calls_n(x, now) >= DISK_RECENT_N)]
        if not cand:
            return
        x = min(cand, key=lambda z: (z.last_used, z.sid))          # 最可能先被淘汰的先写
        self._disk_enqueue(x, pre=True)

    def _disk_prewrite_delay(self):
        """12-07：预写延迟按主机层（pinned）余量动态调整：余量 ≤ LO → 0（快满了，立刻写）；≥ HI → 满延迟；
        中间线性。旧开关 PREWRITE_PRESS（余量 < 上限×PRESS → 0）仍然生效。"""
        cap = max(1, int(self.arena.cap('pinned') or 0))
        frac = float(self.arena.pin_room()) / cap
        if DISK_PREWRITE_PRESS > 0 and frac < DISK_PREWRITE_PRESS:
            return 0.0
        lo, hi = DISK_PREWRITE_PRESS_LO, DISK_PREWRITE_PRESS_HI
        if frac <= lo:
            return 0.0
        if hi <= lo or frac >= hi:
            return DISK_PREWRITE_DELAY_S
        return DISK_PREWRITE_DELAY_S * (frac - lo) / (hi - lo)

    def _disk_only_pre(self):
        """在途写盘里是不是只剩预写（没有会释放主机槽的淘汰写）。"""
        return not any(not t.get('pre') for t in self.disk_tokens if not t.get('reaped'))

    def _disk_drop_copy(self, sess, reason=''):
        """删掉会话的预写副本（会话被命中消费 / 转交 / 淘汰 / 盘满让位）。"""
        meta = getattr(sess, 'disk_copy', None)
        if meta is None:
            return 0
        try:
            os.unlink(meta['file'])
        except OSError:
            pass
        sess.disk_copy = None
        self.disk_used = max(0, self.disk_used - int(meta.get('bytes') or 0))
        self.c['disk_copy_drop'] += 1
        if reason:
            _log('C3 NVMe 删预写副本 sid=%s 字节=%d（%s）盘占用=%.2fGiB' % (
                sess.sid, int(meta.get('bytes') or 0), reason, self.disk_used / GIB))
        return int(meta.get('bytes') or 0)

    def _disk_demote(self, sess):
        """会话 7：已有预写副本的会话被淘汰 → 直接释放主机槽/显存块，只留盘上（不再同步写）。"""
        meta = getattr(sess, 'disk_copy', None)
        if meta is None:
            return False
        sess.disk_copy = None
        tok = {'path': meta['file'], 'bytes': meta['bytes'], 'sha': meta['sha'], 'layout': meta['layout'],
               'sizes': meta['sizes'], 'ms': 0.0, 'lru': _disk_lru_index(self.sessions, sess.sid, skip_writing=True),
               '_demote': True, 'mmsig': tuple(meta.get('mmsig') or ())}
        self._disk_move(sess, tok)
        self.c['disk_demote'] += 1
        return True

    def _disk_unlink(self, sess, reason=''):
        """删掉一个会话的磁盘副本并更新占用；日志带 LRU 序号（淘汰必须是 0=最老）。"""
        meta = getattr(sess, 'disk', None)
        if meta is None:
            return 0
        sid = sess.sid
        lru = _disk_lru_index(self.sessions, sid, skip_writing=True)
        try:
            os.unlink(meta['file'])
        except OSError:
            pass
        self.disk_used = max(0, self.disk_used - int(meta.get('bytes') or 0))
        self.disk_meta.pop(sid, None)
        sess.disk = None
        self.c['disk_evict'] += 1
        _log('C3 NVMe 删 sid=%s 字节=%d 盘占用=%.2fGiB/上限%.2fGiB lru=%d（%s）' % (
            sid, int(meta.get('bytes') or 0), self.disk_used / GIB, self.disk_cap / GIB, lru, reason or '-'))
        return int(meta.get('bytes') or 0)

    def _disk_make_room(self, nbytes, keep_sid=None):
        """NVMe 满：按跨层 LRU 丢最老的停车会话（优先删盘上的；盘上没有可删的才丢主机的）。
        返回 True = 有空间了。"""
        if not self.disk_on or nbytes > self.disk_cap:
            return False
        tries = 0
        while self.disk_used + self.disk_pending + nbytes > self.disk_cap:
            tries += 1
            if tries > 512:
                return False
            # 会话 7：先删"主机也有"的预写副本（删了不丢数据），按 LRU
            copies = [s for s in self.sessions.values()
                      if getattr(s, 'disk_copy', None) is not None and s.sid != keep_sid]
            if copies:
                self._disk_drop_copy(min(copies, key=lambda s: (s.last_used, s.sid)), 'NVMe 满（让位）')
                continue
            # 跨层 LRU：在所有可淘汰的停车会话里挑最老的（不区分主机层/NVMe 层）。
            # 若最老者不在盘上（主机层），丢掉它同样符合"层级 显存→主机→NVMe→丢弃"。
            # R14 B2-W3：只挑 state=PARKED 的会话。PARKING/RESTORING 的会话虽然通常也被 pins 保护，
            # 但 consume 的 RESTORING 路径 pins=0（_copy_in consume=True），被这里挑中会在 H2D 读源槽
            # 的中途丢会话。主机淘汰 _evict_host 一直是 state=='PARKED' 口径，两处必须一致。
            cand = [s for s in self.sessions.values()
                    if s.state == 'PARKED' and s.sid != keep_sid
                    and s.pins == 0 and not s.disk_w]
            if not cand:
                return False
            victim = min(cand, key=lambda s: (s.last_used, s.sid))
            self._drop_session(victim, 'NVMe 满（LRU 最老）')
        return True

    def _disk_enqueue(self, sess, pre=False):
        """主机层要淘汰会话：把它的主机副本排进后台写盘队列（写的时候会话仍在主机、仍可命中）。
        pre=True（会话 7 预写）：写完只留盘副本（disk_copy），主机副本不动。
        返回 True = 已排队（调用方不要再丢）；False = 不能写（调用方按普通淘汰处理）。"""
        if not self.disk_on or sess.disk is not None or sess.disk_w is not None:
            return False
        if getattr(sess, 'disk_copy', None) is not None:
            return False
        if not sess.host_ready or sess.pre or sess.pins > 0:
            return False
        slots, layout = [], {'kv': {}, 'ck': [], 'sh': [], 'sizes': []}
        for g, lst in (sess.host_kv or {}).items():
            idx = []
            for slot in lst:
                idx.append(len(slots))
                slots.append(slot)
            layout['kv'][int(g)] = idx
        for ck in (sess.ckpts or ()):
            if ck.get('skey'):
                continue
            # R14：ck['keep'] 是命中后并回本会话的续算检查点，和普通私有检查点一样整段落盘；
            # _disk_read 按 (name, K) 还原后 keep 标志仍在，下一次原样重发仍可 _keep_pick。
            ent = {'name': ck.get('name'), 'K': ck.get('K'), 'slots': {}}
            for g, slot in (ck.get('host') or {}).items():
                ent['slots'][int(g)] = len(slots)
                slots.append(slot)
            layout['ck'].append(ent)
        for sh in self.shared.values():
            if sh.get('owner') != sess.sid or not sh.get('host'):
                continue
            ent = {'key': sh['key'], 'K': sh['K'], 'slots': {}}
            for g, slot in sh['host'].items():
                ent['slots'][int(g)] = len(slots)
                slots.append(slot)
            layout['sh'].append(ent)
        if not slots:
            return False
        bufs = [slot.get('buf') for slot in slots]
        if any(b is None for b in bufs):
            return False
        sizes = [sum(_disk_obj_nbytes(o) for o in b) for b in bufs]
        total = sum(sizes)
        if total <= 0:
            return False
        if not self._disk_make_room(total, keep_sid=sess.sid):
            return False
        self.disk_seq += 1
        path = os.path.join(self.disk_dir, '%ssid%d-%d.pt' % (DISK_PREFIX, sess.sid, self.disk_seq))
        for slot in slots:
            self.arena.retain(slot)                            # 写线程期间槽不许被释放
        tok = {'sess': sess, 'slots': slots, 'bufs': [list(b) for b in bufs], 'sizes': sizes, 'pre': bool(pre),
               'bytes': total, 'layout': layout, 'path': path, 'sid': sess.sid,
               't0': time.perf_counter(), 'done': False, 'ok': False, 'sha': None, 'ms': 0.0,
               'lru': _disk_lru_index(self.sessions, sess.sid, skip_writing=True),
               'mmsig': tuple(getattr(sess, 'mmsig', ()) or ())}      # 0.8.7 A：写进盘头、读回时校验
        sess.disk_w = tok
        self.disk_pending += total
        self.disk_tokens.append(tok)
        if not pre:
            self.disk_evw_n = getattr(self, 'disk_evw_n', 0) + 1      # 预写见到它就让路
        th = threading.Thread(target=self._disk_writer, args=(tok,),
                              name='c3-nvme-%s%d' % ('p' if pre else 'w', sess.sid), daemon=True)
        tok['th'] = th
        th.start()
        return True

    def _disk_pad_mv(self, buf):
        """平板块里的张量 → 4 KiB 补齐的 memoryview（长度 = round4k(真实字节)）。不在平板 → None。"""
        if self.arena is None or self.arena.slab is None or not _disk_is_tensor(buf):
            return None
        try:
            n = int(buf.numel()) * int(buf.element_size())
            off, al = self.arena.slab_map[int(buf.data_ptr())]
            need = _disk_round4k(n)
            if off % DISK_ALIGN or al < need:
                return None
            return memoryview(self.arena.slab.narrow(0, off, need).numpy())
        except Exception:                                          # noqa: BLE001
            return None

    def _disk_writer(self, tok):
        """后台线程：写 C3NVME3 原始字节流（O_DIRECT 直写）→ fsync → 原子改名。

        R15 L：从平板块的 4 KiB 对齐区域直接写（补齐字节也在板内），不经页缓存；
        平板外的缓冲（旧路径/自测）退回 buffered 写（align=0），写后 fadvise(DONTNEED)。
        不碰 CORE 状态，只写 tok。"""
        try:
            per_slot, items, views = _disk_prepare(tok['bufs'])
            total = sum(int(m.get('n') or 0) for m in items)
            spans = [(mv, len(mv)) for mv in views]
            # 逐个对象找平板补齐视图（views 与 tok['bufs'] 顺序一一对应）
            objs = [o for b in (tok.get('bufs') or ()) for o in b]
            allpad = len(objs) == len(items)
            for i, (o, mv) in enumerate(zip(objs, views)):
                pad = self._disk_pad_mv(o)
                if pad is None:
                    allpad = False
                else:
                    spans[i] = (pad, len(mv))
            direct = bool(getattr(self, 'disk_mode', '') == 'direct' and allpad)
            if getattr(self, 'disk_mode', '') == 'direct' and not allpad \
                    and not getattr(self, '_disk_nopad_warned', False):
                self._disk_nopad_warned = True
                _log('C3 NVMe 直写回退：有缓冲不在平板块（4 KiB 补齐不可用）→ 改用 buffered 写')
            hdr = {'magic': 'c3nvme3', 'sid': tok.get('sid'), 'bytes': total,
                   'sizes': [int(x) for x in (tok.get('sizes') or [])],
                   'layout': tok.get('layout') or {}, 'per_slot': per_slot,
                   'items': items}
            if tok.get('mmsig'):                                    # 0.8.7 A：只带图会话写（纯文本盘头与改前相同）
                hdr['mmsig'] = [[str(a), int(b), int(c)] for a, b, c in tok['mmsig']]
            tmp = tok['path'] + '.tmp'
            busy = getattr(self, 'disk_rd_busy', None)
            _wt = {}
            # 12-07：写盘排队、读优先。预写：读回中 / 有淘汰写在跑 → 片间让路；淘汰写：读回中 → 片间让路，
            # 淘汰写之间用锁串行（同一时刻盘上最多一路写）。
            if tok.get('pre'):
                pause = (lambda: (busy is not None and busy.is_set()) or getattr(self, 'disk_evw_n', 0) > 0)
                lk = None
            else:
                pause = (lambda: busy is not None and busy.is_set())
                lk = getattr(self, 'disk_ev_lock', None)
            if lk is not None:
                lk.acquire()
            try:
                sha = _disk_write_record(tmp, hdr, items, spans, direct, pause=pause, timing=_wt)
            finally:
                if lk is not None:
                    lk.release()
            tok['io_ms'] = _wt.get('io', 0.0) * 1000.0
            tok['fsync_ms'] = _wt.get('fsync_hdr', 0.0) * 1000.0
            tok['paused_ms'] = _wt.get('paused', 0.0) * 1000.0
            if not direct:
                try:
                    with open(tmp, 'rb') as f:
                        tok['fadv'] = _disk_fadvise_dontneed(f)
                except OSError:
                    tok['fadv'] = False
            os.replace(tmp, tok['path'])
            tok['sha'] = sha
            tok['bytes_w'] = total
            tok['direct'] = direct
            tok['ok'] = True
        except Exception as e:                                      # noqa: BLE001
            tok['err'] = repr(e)
        finally:
            if not tok.get('pre'):
                self.disk_evw_n = max(0, getattr(self, 'disk_evw_n', 1) - 1)
        tok['ms'] = (time.perf_counter() - tok['t0']) * 1000.0
        tok['done'] = True

    def _disk_release(self, tok):
        for slot in tok.get('slots') or ():
            self.arena.free(slot)

    def _disk_move(self, sess, tok):
        """写盘完成：释放该会话的主机槽与显存块（零拷贝，主机副本已在盘上），会话只留在 NVMe 层。"""
        for slots in (sess.host_kv or {}).values():
            for slot in slots:
                self.arena.free(slot)
        sess.host_kv = None
        for ck in (sess.ckpts or ()):
            for slot in (ck.get('host') or {}).values():
                self.arena.free(slot)
            ck['host'] = None
        for sh in self.shared.values():
            if sh.get('owner') == sess.sid and sh.get('host'):
                for slot in sh['host'].values():
                    self.arena.free(slot)
                sh['host'] = None
        if sess.blocks:
            blocks = [b for g in sess.blocks for b in g]
            self.pool_free(list(reversed(blocks)))
            sess.blocks = None
        for ck in (sess.ckpts or ()):                       # 私有检查点的设备块也还池（主机副本已在盘上）
            if ck.get('skey'):
                continue
            bl = list((ck.get('blocks') or {}).values())
            if bl:
                self.pool_free(bl)
            ck['blocks'] = {}
        for sh in self.shared.values():                     # 本会话拥有的共享锚点设备块
            if sh.get('owner') == sess.sid and sh.get('blocks'):
                self.pool_free(list(sh['blocks'].values()))
                sh['blocks'] = {}
        sess.vram = False
        sess.host_ready = False
        sess.disk = {'file': tok['path'], 'bytes': tok['bytes'], 'sha': tok['sha'],
                     'layout': tok['layout'], 'sizes': tok['sizes'], 'mmsig': tuple(tok.get('mmsig') or ())}
        self.disk_meta[sess.sid] = sess.disk
        if tok.get('_demote'):                              # 预写副本转正：盘占用已在预写完成时计过
            _log('C3 NVMe 淘汰直接释放 sid=%s 字节=%d（已有预写副本，不再写盘）盘占用=%.2fGiB lru=%d' % (
                sess.sid, tok['bytes'], self.disk_used / GIB, tok['lru']))
            return
        self.disk_used += tok['bytes']
        self.disk_bytes_total += tok['bytes']
        self.c['disk_write'] += 1
        self.c['disk_bytes_w'] += tok['bytes']
        self.c['disk_fadv'] += 1 if tok.get('fadv') else 0
        _log('C3 NVMe 写 sid=%s 字节=%d 耗时=%.1fms 盘占用=%.2fGiB/上限%.2fGiB lru=%d' % (
            sess.sid, tok['bytes'], tok['ms'], self.disk_used / GIB, self.disk_cap / GIB, tok['lru']))
        if not self.disk_rate_logged:
            now = time.time()
            dt = max(1e-9, now - self.disk_t0)
            _log('C3 NVMe 写入量 GB/小时=%.3f（首次写盘；累计 %.3f GB；写入 %d 次）' % (
                (self.disk_bytes_total / 1e9) / (dt / 3600.0), self.disk_bytes_total / 1e9,
                self.c['disk_write']))
            self.disk_rate_logged = True
            self.disk_rate_t, self.disk_rate_bytes = now, self.disk_bytes_total

    def _disk_reap(self):
        """收尾已完成的写盘（在 self.lock 下调用；写线程本身只写 tok，不拿锁）。"""
        if not self.disk_on:
            return
        for tok in list(self.disk_tokens):
            if not tok['done']:
                continue
            sess = tok.get('sess')
            # 会话被 pin（共享锚点在 H2D）时暂不收尾；主机副本已被消费/会话作废则直接删文件
            if (tok['ok'] and sess is not None and self.sessions.get(sess.sid) is sess
                    and (sess.pins > 0 or not sess.host_ready or sess.pre)):
                continue
            self.disk_tokens.remove(tok)
            self.disk_pending -= tok['bytes']
            if sess is not None and sess.disk_w is tok:
                sess.disk_w = None
            self._disk_release(tok)
            if not tok['ok']:
                _log('!!! C3 NVMe 写失败 sid=%s 字节=%s（%s）→ 保留主机副本' % (
                    tok.get('sid'), tok.get('bytes'), tok.get('err', '?')))
                try:
                    os.unlink(tok['path'] + '.tmp')
                except OSError:
                    pass
                if sess is not None:
                    sess.disk_fail_t = time.time()             # 退避：DISK_FAIL_BACKOFF_S 内淘汰它不再写盘
                if tok.get('pre'):
                    self.c['disk_pre_fail'] += 1
                    self.disk_pre_fail = getattr(self, 'disk_pre_fail', 0) + 1
                    if self.disk_pre_fail >= 3 and not getattr(self, 'disk_pre_off', False):
                        self.disk_pre_off = True
                        _log('!!! C3 NVMe 预写连续失败 %d 次 → 关预写（退回只在内存；淘汰时照旧按需落盘）' % self.disk_pre_fail)
                continue
            if tok.get('pre'):
                self.disk_pre_fail = 0
                alive = (sess is not None and self.sessions.get(sess.sid) is sess and sess.host_ready
                         and not sess.pre and sess.disk is None)
                if alive:
                    sess.disk_copy = {'file': tok['path'], 'bytes': tok['bytes'], 'sha': tok['sha'],
                                      'layout': tok['layout'], 'sizes': tok['sizes'],
                                      'mmsig': tuple(tok.get('mmsig') or ())}
                    self.disk_used += tok['bytes']
                    self.disk_bytes_total += tok['bytes']
                    self.c['disk_pre'] += 1
                    self.c['disk_pre_bytes'] += tok['bytes']
                    gbs = (tok['bytes'] / GIB) / max(1e-9, tok['ms'] / 1000.0)
                    _log('C3 NVMe 预写 sid=%s 字节=%d 耗时=%.1fms（写 %.1f 其中让路 %.1f + fsync/头 %.1f）GiB/s=%.2f 线程=%d '
                         '校验=%s 盘占用=%.2fGiB/上限%.2fGiB（主机副本保留）' % (
                             sess.sid, tok['bytes'], tok['ms'], tok.get('io_ms', 0.0), tok.get('paused_ms', 0.0),
                             tok.get('fsync_ms', 0.0), gbs, DISK_IO_N, _disk_cksum_name(),
                             self.disk_used / GIB, self.disk_cap / GIB))
                else:
                    try:
                        os.unlink(tok['path'])
                    except OSError:
                        pass
                    _log('C3 NVMe 预写作废 sid=%s（写完时会话已命中/转交/淘汰）' % tok.get('sid'))
                continue
            if sess is not None and self.sessions.get(sess.sid) is sess and sess.host_ready \
                    and not sess.pre and sess.pins == 0:
                self._disk_move(sess, tok)
            else:
                try:
                    os.unlink(tok['path'])
                except OSError:
                    pass
                _log('C3 NVMe 丢弃 sid=%s 字节=%s（写完时会话已结束/转交）' % (
                    tok.get('sid'), tok.get('bytes')))
        self._disk_rate()

    def _disk_flush_locked(self, pre=False):
        """等后台写盘完成并收尾。默认只等"淘汰写"（会释放主机槽的那种）；预写不释放主机空间，不必等。"""
        for tok in list(self.disk_tokens):
            if tok.get('pre') and not pre:
                continue
            th = tok.get('th')
            if th is not None and th.is_alive():
                th.join()
        self._disk_reap()

    def _disk_flush(self, pre=True):
        with self.lock:
            self._disk_flush_locked(pre=pre)

    @contextlib.contextmanager
    def _disk_unlocked(self, timing=None):
        """会话 7：命中读盘的 I/O 段临时整个放开 CORE.lock（RLock 的 _release_save / _acquire_restore，
        threading.Condition 同款）。前提由调用方保证：会话已 pin（不会被淘汰/转交）、落点视图已从平板切出
        （别人拿不走）。放锁期间 step_begin / 写盘收尾 / 守护回调可以照常进来。"""
        rs = getattr(self.lock, '_release_save', None)
        ar = getattr(self.lock, '_acquire_restore', None)
        owned = getattr(self.lock, '_is_owned', None)
        if not DISK_UNLOCK_READ or rs is None or ar is None or (owned is not None and not owned()):
            yield
            return
        st = rs()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            ar(st)
            if timing is not None:
                timing['unlocked'] = timing.get('unlocked', 0.0) + (time.perf_counter() - t0)

    def _disk_read(self, sess):
        """命中 NVMe 上的会话：把 C3NVME3 原始字节流**直接读进平板**（O_DIRECT），校验 sha256，重建主机层。

        校验不一致 = 未命中（冷算、计 disk_bad）。成功时删掉盘上文件（层移动），返回 True。
        全程不 unpickle 张量、不在请求路径新分配 pinned/pageable 大块（rt6d 根因修复）。"""
        import hashlib
        meta = getattr(sess, 'disk', None)
        if not self.disk_on or meta is None:
            return False
        t0 = time.perf_counter()
        hdr, err, items, per_slot, sizes = None, '', [], [], []
        try:
            try:
                hdr = _disk_read_header(meta['file'], self.disk_mode == 'direct')
            except Exception:                                  # noqa: BLE001
                hdr = _disk_read_header(meta['file'], False)
            items = hdr.get('items') or []
            per_slot = [int(x) for x in (hdr.get('per_slot') or [])]
            sizes = [int(x) for x in (hdr.get('sizes') or [])]
            if (not items or len(sizes) != len(per_slot)
                    or sum(per_slot) != len(items)):
                raise ValueError('header layout')
        except Exception as e:                                      # noqa: BLE001
            hdr, err = None, repr(e)

        if hdr is not None:
            # 0.8.7 A：盘头签名 / 内存 meta 签名 / 会话签名三者必须一致，否则当没有：删文件、丢会话、冷算。
            # 旧格式（没有 mmsig 字段）按 () 处理：盘目录在 enable_disk 起服务时清空，盘记录只可能由本进程
            # （即本版代码）写；而且 0.8.6 带图请求整体旁路、从不停车，旧记录只可能是纯文本 → () 是对的。
            hsig = _mm_json(hdr.get('mmsig'))
            ssig = tuple(getattr(sess, 'mmsig', ()) or ())
            msig_m = tuple(meta.get('mmsig') or ())
            if hsig != ssig or msig_m != ssig:
                ms = (time.perf_counter() - t0) * 1000.0
                self._mm_inc('mm_rej_disk')
                _log('VSTRA R8 mmsig disk-reject sid=%s 不符=%s 盘头=%s 张 meta=%d 张 会话=%d 张（累计 %d）→ 丢弃、冷算（读=%.1fms）' % (
                    sess.sid, '+'.join(x for x, bad in (('盘头', hsig != ssig), ('meta', msig_m != ssig)) if bad),
                    'None' if hsig is None else len(hsig), len(msig_m), len(ssig),
                    self.c['mm_rej_disk'], ms))
                self._last_disk_read = {'sid': sess.sid, 'ok': False}
                self._disk_unlink(sess, 'mmsig 不符→丢弃冷算')
                self._drop_session(sess, 'NVMe mmsig 不符')
                return False

        if hdr is None:
            ms = (time.perf_counter() - t0) * 1000.0
            self.c['disk_bad'] += 1
            _log('C3 NVMe 读回 sid=%s 字节=%d 读=%.1fms GiB/s=0.00 H2D=0.0ms 校验=bad 盘占用=%.2fGiB（%s）' % (
                sess.sid, int(meta.get('bytes') or 0), ms, self.disk_used / GIB, err or '校验和不一致'))
            self._last_disk_read = {'sid': sess.sid, 'ok': False}
            self._disk_unlink(sess, '校验不一致→丢弃冷算')
            self._drop_session(sess, 'NVMe 校验不一致')
            return False

        layout = hdr.get('layout') or {}
        item_n = [max(0, int(m.get('n') or 0)) for m in items]
        objsz = [((n + 4095) & ~4095) for n in item_n]
        need = sum(sizes)
        if need <= 0 or sum(item_n) <= 0:
            ms = (time.perf_counter() - t0) * 1000.0
            self.c['disk_bad'] += 1
            _log('C3 NVMe 读回 sid=%s 字节=%d 读=%.1fms GiB/s=0.00 H2D=0.0ms 校验=bad 盘占用=%.2fGiB（空文件）' % (
                sess.sid, int(meta.get('bytes') or 0), ms, self.disk_used / GIB))
            self._last_disk_read = {'sid': sess.sid, 'ok': False}
            self._disk_unlink(sess, '空文件→丢弃冷算')
            self._drop_session(sess, 'NVMe 空文件')
            return False

        sess.pins += 1                                   # 读回期间不许被写盘/淘汰挑走
        slots, views, bad = [], [], None
        _rd_t = {}
        _sw0 = self.c.get('disk_sync_w', 0)
        try:
            # rt5b/rt6b/rt6d：先按 (dtype,shape) 字节把平板腾到装得下整段，再分配；不越界。
            if SLAB_KEEP_IN_SLAB and self.arena.slab is not None:
                if not self.arena.slab_sizes_fit(objsz):
                    _te = time.perf_counter()
                    _ok, _nev = self._evict_for_slab(objsz, sess)
                    _rd_t['evict'] = time.perf_counter() - _te   # 含把占位会话写盘（只记录）
                    if not _ok:
                        ms = (time.perf_counter() - t0) * 1000.0
                        _log('C3 平板满：NVMe 读回淘汰 %d 个仍放不下（sid=%s 需要 %.2f GiB > 平板可用 %.2f GiB）'
                             '→ 保留文件、冷算（不在平板外分配 pinned；读=%.1fms 盘占用=%.2fGiB）' % (
                                 _nev, sess.sid, sum(objsz) / GIB, self.arena.slab_free_bytes() / GIB,
                                 ms, self.disk_used / GIB))
                        self._last_disk_read = {'sid': sess.sid, 'ok': False}
                        return False
            for _ in range(16):
                if self.arena.room() >= need:
                    break
                self._evict_host(need, pin_only=bool(SLAB_KEEP_IN_SLAB))
                if self.arena.room() >= need:
                    break
                if self.disk_pending:
                    self._disk_flush_locked(pre=self._disk_only_pre())
                else:
                    break
            if self.arena.room() < need:
                ms = (time.perf_counter() - t0) * 1000.0
                _log('C3 NVMe 读回 sid=%s 字节=%d 读=%.1fms GiB/s=0.00 H2D=0.0ms 校验=ok 盘占用=%.2fGiB（主机放不下→保留文件，冷算）' % (
                    sess.sid, int(meta.get('bytes') or 0), ms, self.disk_used / GIB))
                self._last_disk_read = {'sid': sess.sid, 'ok': False}
                return False
            for sz in sizes:
                slot = self.arena.alloc(sz, tag='nvme read sid=%s' % sess.sid)
                if slot is None:
                    raise MemoryError('主机槽不够（%d 字节）' % sz)
                slots.append(slot)

            align = int(hdr.get('align') or 0)
            direct_read = bool(self.disk_mode == 'direct' and align == DISK_ALIGN
                               and all(m.get('k') == 't' for m in items))
            refs = []

            def make_sink(m, n, al, _refs=refs):
                obj, mv, blob = _disk_read_view(m, self.arena)
                if mv is None:                          # strict：平板碎片化/被抢，单块切不出
                    raise _SlabFullRead(n)
                if _disk_is_tensor(obj):
                    views.append(obj)
                _refs.append((m, obj, blob, n))
                if direct_read:
                    pad = self._disk_pad_mv(obj)
                    if pad is None or len(pad) < al:
                        return None
                    return pad, len(_refs) - 1
                if len(mv) < n:
                    return None
                return memoryview(mv)[:n], len(_refs) - 1

            busy = getattr(self, 'disk_rd_busy', None)
            if busy is not None:
                busy.set()                                  # 预写线程每片之间让路（不和命中读抢盘）
            try:
                _hdr2, got, sha = _disk_read_record(
                    meta['file'], direct_read, make_sink,
                    transit=None if direct_read else getattr(self, 'disk_transit', None), timing=_rd_t,
                    hdr=hdr, io_ctx=lambda: self._disk_unlocked(_rd_t))
            finally:
                if busy is not None:
                    busy.clear()
            if sha != meta.get('sha'):
                bad = '校验和不一致'
            flat = []
            for idx in got:
                m, obj, blob, n = refs[idx]
                if m.get('k') == 'v':
                    cnt = n // 8
                    obj = _disk_make_buf(struct.unpack('<%dd' % cnt, bytes(blob)) if cnt else ())
                elif m.get('k') == 'p':
                    obj = pickle.loads(bytes(blob))
                flat.append(obj)
        except _SlabFullRead as e:
            for s in slots:
                self.arena.free(s)
            if views:
                self.arena.slab_give(views)
            ms = (time.perf_counter() - t0) * 1000.0
            _log('C3 NVMe 读回 sid=%s 字节=%d 读=%.1fms 校验=ok（平板满→保留文件，冷算；单块 %d 字节）' % (
                sess.sid, int(meta.get('bytes') or 0), ms, int(e.args[0] if e.args else 0)))
            self._last_disk_read = {'sid': sess.sid, 'ok': False}
            return False
        except Exception as e:                                      # noqa: BLE001
            for s in slots:
                self.arena.free(s)
            if views:
                self.arena.slab_give(views)
            ms = (time.perf_counter() - t0) * 1000.0
            _log('C3 NVMe 读回 sid=%s 字节=%d 读=%.1fms 校验=ok（读失败→保留文件，冷算：%r）' % (
                sess.sid, int(meta.get('bytes') or 0), ms, e))
            self._last_disk_read = {'sid': sess.sid, 'ok': False}
            return False
        finally:
            sess.pins = max(0, sess.pins - 1)

        if bad is not None:
            for s in slots:
                self.arena.free(s)
            if views:
                self.arena.slab_give(views)
            ms = (time.perf_counter() - t0) * 1000.0
            self.c['disk_bad'] += 1
            _log('C3 NVMe 读回 sid=%s 字节=%d 读=%.1fms GiB/s=0.00 H2D=0.0ms 校验=bad 盘占用=%.2fGiB（%s）' % (
                sess.sid, int(meta.get('bytes') or 0), ms, self.disk_used / GIB, bad))
            self._last_disk_read = {'sid': sess.sid, 'ok': False}
            self._disk_unlink(sess, '校验不一致→丢弃冷算')
            self._drop_session(sess, 'NVMe 校验不一致')
            return False

        # 按 per_slot 把展平的对象装回每个主机槽
        bufs, k = [], 0
        for c in per_slot:
            bufs.append(list(flat[k:k + c]))
            k += c
        for slot, b in zip(slots, bufs):
            slot['buf'] = b
            self.arena.own(slot)
        # 重建主机层结构（整段会话，共享锚点只存一份）
        sess.host_kv = {}
        for g, idxs in (layout.get('kv') or {}).items():
            sess.host_kv[int(g)] = [slots[i] for i in idxs]
        for ent in layout.get('ck') or ():
            for ck in (sess.ckpts or ()):
                if ck.get('name') == ent.get('name') and ck.get('K') == ent.get('K'):
                    ck['host'] = {int(g): slots[i] for g, i in (ent.get('slots') or {}).items()}
                    break
        keep = set()
        for idxs in (layout.get('kv') or {}).values():
            keep |= set(idxs)
        for ent in layout.get('ck') or ():
            keep |= set((ent.get('slots') or {}).values())
        for ent in layout.get('sh') or ():
            sh = self.shared.get(ent.get('key'))
            if sh is not None and sh.get('owner') == sess.sid:
                sh['host'] = {int(g): slots[i] for g, i in (ent.get('slots') or {}).items()}
                keep |= set((ent.get('slots') or {}).values())
        for i, slot in enumerate(slots):                            # 表里已没有的锚点槽直接还掉
            if i not in keep:
                self.arena.free(slot)
        sess.host_ready = True
        sess.t_host = time.time()
        sess.disk = None
        self.disk_meta.pop(sess.sid, None)
        if DISK_KEEP_AFTER_READ:
            # 12-07：盘文件留作副本（会话内容没变）。之后再淘汰直接释放、不用重写；会话被消费时 _forget_session 删它。
            sess.disk_copy = meta
        else:
            self.disk_used = max(0, self.disk_used - int(meta.get('bytes') or 0))
            try:
                os.unlink(meta['file'])
            except OSError:
                pass
        ms = (time.perf_counter() - t0) * 1000.0
        gbs = (need / GIB) / (ms / 1000.0) if ms > 0 else 0.0
        self.c['disk_read'] += 1
        self._last_disk_read = {'sid': sess.sid, 'bytes': need, 'ms': ms, 'gbs': gbs, 'ok': True,
                                'evict_ms': _rd_t.get('evict', 0.0) * 1000.0,
                                'pread_ms': _rd_t.get('pread', 0.0) * 1000.0,
                                'sha_ms': _rd_t.get('sha', 0.0) * 1000.0,
                                'unlocked_ms': _rd_t.get('unlocked', 0.0) * 1000.0,
                                'sync_w': self.c.get('disk_sync_w', 0) - _sw0}
        return True

    def counters(self):
        out = ' '.join('%s=%d' % kv for kv in self.c.items())
        if self.arena is not None:                       # R14 rt5：平板外分配累计字节（每次未命中都打一行）
            out += ' slab_miss=%d slab_miss_bytes=%d slab_take=%d slab_recycle=%d slab_full=%d slab_full_bytes=%d' % (
                self.arena.c.get('slab_miss', 0), self.arena.c.get('slab_miss_bytes', 0),
                self.arena.c.get('slab_take', 0), self.arena.c.get('slab_recycle', 0),
                self.arena.c.get('slab_full', 0), self.arena.c.get('slab_full_bytes', 0))
        return out


# ====================================================================== vLLM 适配
CORE = None
_PID = {'sched': None, 'worker': None}
_DEAD = {'why': None}
_RUN = {'self': None}          # C3：worker runner 引用（TP1 同进程；停车下放/回搬要用它的 KV 张量）


def _disable(why):
    if _DEAD['why'] is None:
        _DEAD['why'] = why
        _log('!!! 停用（%s）' % why)
        if CORE is not None:
            CORE.reclaim('disabled')


def _has_mm(req):
    """R15 识图与 C3 共存（主脑 12-05）：vLLM 0.29 Request.mm_features 非空 = 带图请求。"""
    try:
        return bool(getattr(req, 'mm_features', None))
    except Exception:                                                   # noqa: BLE001
        return False


# ---------------------------------------------------------------- R15 S：多请求步限行（方案 A）
# 12-05 r15d2 Xd：并发流式请求在跑时到达 32818 词元提示词 → 调度一步 16384 行、2 个请求 →
# 覆盖层 R6-2（fnx_experts.py `_why`：`num_reqs != 1` 直接返回 'num_reqs'）不分段 → GDN prefill
# `fused_post_conv_prep` OOM（剩 329 MiB）。生产 v2.3 的覆盖层 `_why` 逐字节相同，同隐患。
# 方案 A：本步除当前请求外还有别的请求时，把 prefill 块限到 `R4_LM_ROWS − 本步已排 token`，
# 保证多请求步总行数 ≤ 一个按层分段段长（LM_ROWS=4096，显存与单请求分段时一样）；单请求时
# 完全不限（照旧最多 16384 行 + 按层分段，不影响 fc32/pp16）。
# "本步已排 token"的取法：`_reserve_prefill_lookahead` 是调度器对**每个**被排请求都会调的
# 唯一公共钩子（vLLM scheduler `schedule()`：running 循环在分配 KV 之前调用，解码 1 行也经过；
# waiting 入场也调用），所以累加这个钩子**最终返回**的 num_new_tokens 就是本步已排 token。
# 请求之后被抢占 / allocate_slots 失败只会让我们多算（更保守），不会少算。
# 单请求复对齐：限行会把块尾切在 `LM_ROWS − used`（used≥1）→ 该请求的 ctx0 不再对齐 LM_ROWS，
# 覆盖层按层分段要求 `ctx0 % R == 0`；并发结束后若直接给它 16384 行就会走普通路径（新 OOM 面）。
# 所以只对"曾被限行切歪"的请求（_MIX_TAINT）在恢复单请求时把下一块切到下一个 LM_ROWS 边界
# （≤4095 行），边界到了就清标记；没被限行过的单请求路径一个字节都不动。
MIXCAP = ENV.get('PAITON_FN_R8_MIXCAP', '1') == '1'        # 0 = 逐位回到旧行为
_MIX = {'used': 0, 'reqs': 0}          # 本步已排 token / 已排请求数（schedule() 开头清零）
_MIX_TAINT = {}                        # rid -> 1：本请求的 ctx0 被限行切歪，恢复单请求时先复对齐
# 汇总口径（12-05 主脑）：max_rows = 自上次汇总以来**所有**多请求步（本步实际排了 ≥2 个请求）的
# 最大总行数，含没有被限行的步（直接取 SchedulerOutput.num_scheduled_tokens 之和）；
# capped/defer = 期间多请求步的限行/推迟次数（复对齐行的 reqs=1，不计入）。
# 探针请求（extra_args.r8_mixsum=1）在入场钩子里识别：先打汇总再清零；探针所在步不计入 max_rows，
# 探针自己的限行事件也不计入 capped/defer（请求本身照常调度）。
_MIXSUM = {'max_rows': 0, 'capped': 0, 'defer': 0, 'probes': set()}


def _mixcap_sched_counts(self):
    """本步可能被排的请求数（running + 还能入场的 waiting，上限 max_num_running_reqs）。

    只用于"是否多请求步"与给之后请求留 token 余量：
      · running 里的请求本步都会被尝试（钩子按 running 顺序调用，0 → continue）；
      · waiting 只有在 token 预算还有、且 running 没满时才会被尝试（scheduler 的 while 条件）。
    多算只会让块更短（安全）；少算才会破坏"多请求步总行数 ≤ LM_ROWS"。"""
    try:
        runn = len(self.running)
        wait = len(self.waiting) + len(getattr(self, 'skipped_waiting', ()) or ())
        cap = int(getattr(self, 'max_num_running_reqs', 8) or 8)
        budget = int(getattr(self, 'max_num_scheduled_tokens', 0) or 0)
        n = min(runn + wait, cap)
        if wait and (runn >= cap or (budget and budget - _MIX['used'] <= 0)):
            n = min(runn, cap)                # waiting 本步不会被尝试（预算用完 / running 已满）
        return max(1, n)
    except Exception:                                                   # noqa: BLE001
        return 1


def _mixcap_prompt_end(req):
    v = getattr(req, 'num_prompt_tokens', None)
    if v is None:
        try:
            v = len(getattr(req, 'prompt_token_ids', None) or ())
        except TypeError:
            v = 0
    try:
        return int(v or 0)
    except (TypeError, ValueError):
        return 0


def _mixcap_log(rid, reqs, used, tot, k0, k1):
    """限行日志（格式定死，判定器按它解析；前 20 次全打，之后每 100 次打一次）。

    tot = 本条生效后的本步累计行数（used + 限后块长）。之后请求还留了 `others*per` 的余量，
    所以本步最终总行数也不会超过 LM_ROWS。"""
    c = CORE.c
    c['mixcap'] = c.get('mixcap', 0) + 1
    n = c['mixcap']
    if rid not in _MIXSUM['probes'] and reqs > 1:             # 只统计多请求步（探针自己的不计）
        _MIXSUM['capped'] += 1
        if k1 == 0:
            _MIXSUM['defer'] += 1
    if n <= 20 or n % 100 == 0:
        _log('VSTRA R8 mixcap req=%s reqs=%d used=%d total=%d rows %d->%d%s'
             % (rid, reqs, used, tot, k0, k1, ' defer' if k1 == 0 else ''))


def _mixcap_summary(request):
    """探针请求（extra_args.r8_mixsum=1）：打汇总行并清零。请求本身照常处理。"""
    if not MIXCAP or not LM_ON:
        return
    try:
        if xarg(request, 'r8_mixsum') != 1:
            return
    except Exception:                                                   # noqa: BLE001
        return
    _log('VSTRA R8 MIXCAP 汇总 max_rows=%d capped=%d defer=%d'
         % (_MIXSUM['max_rows'], _MIXSUM['capped'], _MIXSUM['defer']))
    _MIXSUM['max_rows'] = 0
    _MIXSUM['capped'] = 0
    _MIXSUM['defer'] = 0
    rid = getattr(request, 'request_id', None)
    if rid is not None:
        _MIXSUM['probes'].add(rid)                             # 探针所在步/它自己的限行不计入统计


# 会话 7 B3（12-06）：C3 恢复 / 任何续算起点不在 LM_ROWS 边界上的单请求。
# 23:46 UTC OOM：r8 hit B 用消息末尾检查点 K=14367 续算，14367 % 4096 = 2079 → 覆盖层 R6-2
# `_why` 返回 'unaligned'，11184 行一次进 GDN（chunk_gated_delta_rule_fwd_h 申请 264 MiB 失败）。
# 修法同 mixcap 复对齐：本块 > LM_ROWS 行且 ctx0 不对齐时，先只排到下一个 LM_ROWS 边界
# （LM_ROWS − ctx0 % LM_ROWS 行，≤ LM_ROWS 行本来就不分段、显存与一段相同），之后的块对齐、照常按层分段。
# ctx0 已对齐 / 本块 ≤ LM_ROWS / ctx0 == 0 → 原样返回（单请求对齐路径逐字节不变）。REALIGN=0 → 逐位旧行为。
REALIGN = ENV.get('PAITON_FN_R8_REALIGN', '1') == '1'


def _realign_single(rid, num_computed, k):
    if not REALIGN or k <= LM_ROWS or num_computed <= 0:
        return k
    r = num_computed % LM_ROWS
    if r == 0:
        return k
    k1 = LM_ROWS - r
    c = CORE.c if CORE is not None else {}
    c['realign'] = c.get('realign', 0) + 1
    n = c['realign']
    if n <= 20 or n % 100 == 0:
        _log('VSTRA R8 realign req=%s ctx0=%d rows %d->%d（续算起点不对齐 %d，先补到 %d 边界；第 %d 次）'
             % (rid, num_computed, k, k1, r, LM_ROWS, n))
    return k1


def _mixcap_limit(self, request, num_computed, k):
    """多请求步限行。返回本步实际排入的块长（0 = 本步不排该请求，下一步再试）。

    · MIXCAP=0 / LM_ON=0 / LM_ROWS<=64 → 逐位旧行为（不计数、不限制）。
    · 本步只有这一个请求且没被限行切歪过 → `k` 原样返回（单请求路径不变）。
    · 多请求步：只限 prefill 块（> DECODE_MAX_M=64 行；≤64 行走覆盖层的解码路径）。
      room = LM_ROWS − 已排 − 之后还可能排入的请求数 × (1+spec)（每请求至少 1 行；
      保证总行数 ≤ LM_ROWS）；room < 65 → 0（本步不排，避免切出 <65 行的 prefill 块）；
      否则 min(k, room)。
    """
    if not MIXCAP or not LM_ON or not (LM_ROWS > DECODE_MAX_M) or k <= 0:
        return k
    rid = getattr(request, 'request_id', '?')
    nreqs = _mixcap_sched_counts(self)
    if nreqs <= 1:
        if rid not in _MIX_TAINT:                                   # 纯单请求：只在"续算起点不对齐"时复对齐
            return _realign_single(rid, num_computed, k)
        r = num_computed % LM_ROWS                                  # 限行后的复对齐（见上面的说明）
        if r == 0:
            _MIX_TAINT.pop(rid, None)
            return k
        if k <= DECODE_MAX_M:
            return k
        k1 = min(k, LM_ROWS - r)
        if k1 != k:
            _mixcap_log(rid, 1, _MIX['used'], _MIX['used'] + k1, k, k1)
        end = num_computed + k1
        pe = _mixcap_prompt_end(request)
        if k1 <= 0 or (pe and end >= pe) or end % LM_ROWS == 0:
            _MIX_TAINT.pop(rid, None)
        return max(k1, 0)
    if k <= DECODE_MAX_M:                                           # 解码行：计入本步占用，不限
        _MIX['used'] += k
        _MIX['reqs'] += 1
        return k
    others = max(0, nreqs - _MIX['reqs'] - 1)                       # 之后还可能排入的请求
    # 其它请求每个按 DECODE_MAX_M(64) 行预留：≤64 行的块（解码 1+spec，或新请求的短 prefill）都不限行，
    # 只按 1+spec 预留会被短 prefill 冲破（r15f1 b 场景：32K 限到 4092 + 新请求 8 行 = 4100）。
    per = max(1 + max(0, int(getattr(self, 'num_spec_tokens', 0) or 0)), 64)
    room = LM_ROWS - _MIX['used'] - others * per
    k1 = 0 if room < DECODE_MAX_M + 1 else min(k, room)
    if k1 != k:
        _mixcap_log(rid, nreqs, _MIX['used'], _MIX['used'] + k1, k, k1)
        end = num_computed + k1
        pe = _mixcap_prompt_end(request)
        if k1 > 0 and (not pe or end < pe) and end % LM_ROWS:
            _MIX_TAINT[rid] = 1
    if k1 > 0:
        _MIX['used'] += k1
        _MIX['reqs'] += 1
    return k1


def _mixcap_apply(self, request, num_computed, k):
    """异常兜底：限行逻辑出错时回到原块长（r8 其它钩子的惯例是 _disable，绝不带病限行）。"""
    try:
        return _mixcap_limit(self, request, num_computed, k)
    except Exception as e:                                              # noqa: BLE001
        _tb('mixcap')
        _disable('mixcap: %r' % (e,))
        return k


def _hookoff(req):
    """R10 测量开关 r8_hookoff；0.8.7 A：带图请求默认照常走 r8（按图片签名停车/命中）。
    PAITON_FN_R8_MM_BYPASS=1 → 回到 0.8.6：带图请求一律旁路（不停车/不命中/不切刀/不建检查点）。
    签名取不到（mm_features 缺 identifier/mm_position）的带图请求也旁路——绝不按"没有图"处理。"""
    if _has_mm(req) and (MM_BYPASS or _mmsig(req) is None):
        return 1
    return xarg(req, 'r8_hookoff')


def _flags(req):
    return {'plp': wants_prompt_logprobs(req), 'resume': xarg(req, 'r8_resume'), 'park': xarg(req, 'r8_park'),
            'split': xarg(req, 'r8_split_at'), 'force_b': xarg(req, 'r8_force_b'), 'ckpt': xarg(req, 'r8_ckpt'),
            'ckpts': xarg(req, 'r8_ckpts'),
            'pfdec': xarg(req, 'r8_pfdec'), 'rstat': xarg(req, 'r8_rstat'), 'snap': xarg(req, 'r8_snap'),
            'pfrt': xarg(req, 'r8_pfrt'), 'hookoff': _hookoff(req), 'fdec': xarg(req, 'r8_fdec'),
            'mmsig': _mmsig(req) or ()}                                 # 0.8.7 A：纯文本 ()（一次 getattr）


def _output_ids(req):
    o = getattr(req, 'output_token_ids', None)
    if o is None:
        o = getattr(req, '_output_token_ids', [])
    return list(o)


def on_scheduler_module(mod):
    S = mod.Scheduler
    if getattr(S, '_r8', False):
        return
    orig_init, orig_hit, orig_res = S.__init__, S._get_local_prefix_cache_hit, S._reserve_prefill_lookahead
    orig_free, orig_sched = S._free_request_blocks, S.schedule

    def __init__(self, *a, **kw):
        orig_init(self, *a, **kw)
        global CORE
        try:
            why = None
            cc = self.cache_config
            if getattr(cc, 'enable_prefix_caching', False):
                why = 'prefix caching is on (S needs --no-enable-prefix-caching)'
            elif self.vllm_config.parallel_config.tensor_parallel_size != 1:
                why = 'TP != 1'
            elif self.connector is not None:
                why = 'KV connector present'
            if why:
                _disable(why)
                return
            from vllm.v1.core import single_type_kv_cache_manager as STM
            kinds, names = [], []
            mgrs = self.kv_cache_manager.coordinator.single_type_managers
            for m in mgrs:
                tn = type(m).__name__
                names.append('%s/%s' % (tn, getattr(m, 'block_size', '?')))
                if isinstance(m, STM.MambaManager):
                    if getattr(m, 'mamba_cache_mode', 'none') != 'none':
                        _disable('mamba_cache_mode %s' % m.mamba_cache_mode)
                        return
                    kinds.append(('state', None))
                elif isinstance(m, STM.CircularBufferManager):      # QSA 环形缓冲：每请求 1 块，只代表最新位置
                    kinds.append(('state', None))
                elif type(m) is STM.FullAttentionManager:            # 只认精确类型；其他子类（滑窗、RSWA、sink…）一律拒绝
                    kinds.append(('attn', int(m.block_size)))
                else:
                    _disable('unsupported KV manager %s' % tn)
                    return
            bp = self.kv_cache_manager.block_pool

            def pool_get(n):
                return bp.get_new_blocks(n) if bp.get_num_free_blocks() >= n + 1 else None
            CORE = R8Core(kinds, pool_get, bp.free_blocks, bp.get_num_free_blocks,
                          multi=MULTI, xfer=(GpuXfer(lambda: _RUN.get('self')) if MULTI else None))
            _PID['sched'] = os.getpid()
            _log('调度器钩子已装（pid %d，%s，%d 组：%s %s；async_scheduling=%s；MIN_TOKENS=%d CKPT=%s CASE_A=%s C=%s）' % (
                os.getpid(), type(self).__name__, len(kinds), kinds, names,
                getattr(self.scheduler_config, 'async_scheduling', None), MIN_TOKENS, CKPT_MODE, CASE_A, C_POLICY))
            _log('VSTRA R8 mmsig mode=%s（PAITON_FN_R8_MM_BYPASS=%d：%s）' % (
                'bypass' if MM_BYPASS else 'sig', int(MM_BYPASS),
                '带图请求整体旁路 r8（0.8.6 行为）' if MM_BYPASS else
                '带图请求按图片签名停车/命中（K 前的图逐项相同才命中，不在图内部切刀/续算）'))
        except Exception as e:                                                  # noqa: BLE001
            _disable('scheduler init: %r' % (e,))

    def _get_local_prefix_cache_hit(self, request):
        r = orig_hit(self, request)
        if CORE is None or _DEAD['why']:
            return r
        _mixcap_summary(request)                                    # R15 S：r8_mixsum 探针（入场识别）
        try:
            blocks0, n0 = r[0], r[1]
            if n0:                                                   # 不应发生（非 PC 模式）；有了就不插手
                return r
            rid = request.request_id
            fl = _flags(request)
            if fl.get('hookoff') == 1:                              # R10：测量开关，本请求完全不经模块
                CORE.rflags[rid] = fl
                if _has_mm(request) and MM_BYPASS:                   # R15：带图请求旁路（窗 8 V.c3bypass 取数）
                    CORE.c['mm_bypass'] = CORE.c.get('mm_bypass', 0) + 1
                    _log('VSTRA R8 mmbypass req=%s n=%d（带图请求不停车/不命中，纯文本照常）'
                         % (rid, CORE.c['mm_bypass']))
                elif _has_mm(request) and _mmsig(request) is None:   # 0.8.7 A：签名取不到 → 本请求旁路
                    CORE.c['mm_bypass'] = CORE.c.get('mm_bypass', 0) + 1
                    CORE.c['mm_sig_err'] = CORE.c.get('mm_sig_err', 0) + 1
                    _log('VSTRA R8 mmbypass req=%s n=%d（图片签名取不到 → 本请求旁路，不停车/不命中；累计 %d）'
                         % (rid, CORE.c['mm_bypass'], CORE.c['mm_sig_err']))
                return r
            # C3 首轮开销（2026-12-02）：r8_park=0（不停车）且没显式要续算 → 完全不走停车/共享路径：
            # 不复制提示词（16K/32K 的 list 拷贝）、不扫会话/共享锚点、不建检查点计划、不做任何哈希。
            # 这种请求的首字时间只由引擎决定（窗口里 firstcost 就是这一类）。r8_resume=1 时仍然照常匹配。
            if fl.get('park') == 0 and fl.get('resume') != 1:
                CORE._tim_start(rid)                                # TIMING=1 时保留一行全 0 的 R8TIMING
                if any(fl.get(k) is not None for k in ('pfdec', 'rstat', 'pfrt', 'fdec')):
                    CORE.rflags[rid] = fl
                return r
            if any(fl.get(k) is not None for k in ('pfdec', 'rstat', 'pfrt', 'hookoff', 'fdec')):
                CORE.rflags[rid] = fl
            case, n, blocks = CORE.on_admit(rid, list(request.prompt_token_ids or ()), dict(_flags(request), stop=stop_ids(request)))
            if not case:
                return r
            if blocks is not None:
                mgrs = self.kv_cache_manager.coordinator.single_type_managers
                if any(len(m.req_to_blocks.get(rid, ())) for m in mgrs):
                    raise RuntimeError('request already owns blocks')
                for m, bl in zip(mgrs, blocks):
                    m.req_to_blocks[rid] = list(bl)
            return (r[0], n) + tuple(r[2:])
        except Exception as e:                                                  # noqa: BLE001
            _tb('admit')
            _disable('admit: %r' % (e,))
            return r

    def _reserve_prefill_lookahead(self, request, num_computed_tokens, num_new_tokens):
        k = orig_res(self, request, num_computed_tokens, num_new_tokens)
        if CORE is None or _DEAD['why'] or k <= 0:
            return k
        if _hookoff(request) == 1:                                  # R10 测量开关 / 带图旁路（MM_BYPASS=1 或签名取不到）
            # 旁路请求不走 r8（不切刀/不建计划），但它照样占本步 token，长 prefill 也必须限行。
            return _mixcap_apply(self, request, num_computed_tokens, k)
        try:
            k = CORE.split_at(request.request_id, num_computed_tokens, k, forced=xarg(request, 'r8_split_at'),
                              prompt_len=len(request.prompt_token_ids or ()), step=xarg(request, 'r8_resume_step'))
        except Exception as e:                                                  # noqa: BLE001
            _tb('split')
            _disable('split: %r' % (e,))
            return _mixcap_apply(self, request, num_computed_tokens, k)
        return _mixcap_apply(self, request, num_computed_tokens, k)

    def _free_request_blocks(self, request):
        _MIX_TAINT.pop(getattr(request, 'request_id', None), None)
        _MIXSUM['probes'].discard(getattr(request, 'request_id', None))
        if CORE is None or _DEAD['why']:
            return orig_free(self, request)
        if _hookoff(request) == 1:                                  # R10 测量开关 / 带图旁路（MM_BYPASS=1 或签名取不到）
            CORE.rflags.pop(request.request_id, None)
            return orig_free(self, request)
        try:
            mgrs = self.kv_cache_manager.coordinator.single_type_managers
            rid = request.request_id

            def pop_blocks():
                return [m.pop_blocks_for_free(rid) for m in mgrs]
            st = getattr(request.status, 'name', str(request.status))
            CORE.rflags.pop(rid, None)
            parked = CORE.on_finish(rid, st, request.prompt_token_ids or (), _output_ids(request),
                                    int(request.num_computed_tokens), int(getattr(request, 'num_output_placeholders', 0)),
                                    int(getattr(request, 'num_preemptions', 0)), pop_blocks, _flags(request))
            if parked:
                return None
        except Exception as e:                                                  # noqa: BLE001
            _tb('finish')
            _disable('finish: %r' % (e,))
        return orig_free(self, request)

    def schedule(self, *a, **kw):
        if CORE is not None and not _DEAD['why']:
            _MIX['used'] = 0                                        # R15 S：本步已排 token 计数清零
            _MIX['reqs'] = 0
            CORE.step_begin()
        out = orig_sched(self, *a, **kw)
        if CORE is not None and not _DEAD['why'] and MIXCAP and LM_ON:
            # R15 S 汇总：所有多请求步（本步实际排了 ≥2 个请求）的最大总行数；探针所在步不计。
            try:
                _nst = getattr(out, 'num_scheduled_tokens', None) or {}
                if len(_nst) >= 2 and not (_MIXSUM['probes'] & set(_nst)):
                    _t = int(sum(_nst.values()))
                    if _t > _MIXSUM['max_rows']:
                        _MIXSUM['max_rows'] = _t
            except Exception:                                                  # noqa: BLE001
                _tb('mixsum')
        # R13 P1b：prefill 前等预写回改在 worker 的 execute_model 开头（离专家 H2D 最近，见
        # R8Core.pf_wait_worker）；这里不再做任何同步，避免每步多一次事件查询/等待。
        if CORE is not None and not _DEAD['why'] and (CORE.force or CORE.plans):
            try:
                f = set()
                nst = getattr(out, 'num_scheduled_tokens', None) or {}
                reqs = getattr(self, 'requests', None) or {}
                for rid in nst:
                    pl = CORE.plans.get(rid)
                    sn = pl.get('snap') if pl is not None else None
                    if not sn or not sn.get('cond') or rid not in reqs:
                        continue
                    rq = reqs[rid]
                    n_out = len(getattr(rq, 'output_token_ids', None) or ()) + int(getattr(rq, 'num_output_placeholders', 0) or 0)
                    if force_window(n_out, getattr(getattr(rq, 'sampling_params', None), 'max_tokens', None),
                                    int(getattr(self, 'num_spec_tokens', 3) or 0)):
                        f.add(rid)
                CORE.force = f
            except Exception as e:                                              # noqa: BLE001
                _tb('schedule force')
                _disable('schedule force: %r' % (e,))
        return out

    S.__init__, S._get_local_prefix_cache_hit = __init__, _get_local_prefix_cache_hit
    S._reserve_prefill_lookahead, S._free_request_blocks, S.schedule = _reserve_prefill_lookahead, _free_request_blocks, schedule
    S._r8 = True
    _log('Scheduler 方法已替换')


def on_kv_manager_module(mod):
    M = mod.KVCacheManager
    if getattr(M, '_r8', False):
        return
    orig = M.allocate_slots

    def allocate_slots(self, request, *a, **kw):
        r = orig(self, request, *a, **kw)
        if r is None and CORE is not None and (CORE.park is not None or CORE.sessions):
            if CORE.reclaim('allocate_slots for %s' % request.request_id, park_only=True):
                r = orig(self, request, *a, **kw)
        if r is None and CORE is not None and CORE.plans:
            if CORE.reclaim('allocate_slots for %s (plans)' % request.request_id):
                r = orig(self, request, *a, **kw)
        return r
    M.allocate_slots = allocate_slots
    M._r8 = True
    _log('KVCacheManager.allocate_slots 已包（停车按需让位）')


DEBUG = ENV.get('PAITON_FN_R8_DEBUG', '0') == '1'


def _group_tensors(runner, gid):
    cfg = runner.kv_cache_config
    fc = runner.vllm_config.compilation_config.static_forward_context
    out = []
    for name in cfg.kv_cache_groups[gid].layer_names:
        kc = fc[name].kv_cache
        kc = kc if isinstance(kc, (list, tuple)) else [kc]
        for t in kc:
            if isinstance(t, (list, tuple)):              # 有的实现每个 virtual engine 一份
                t = t[0]
            out.append(t)
    return out


def _fp(runner, gid, bid):
    """调试：该组所有状态张量在块 bid 上的指纹（float64 求和 + 绝对值和）；会整卡同步，只在 DEBUG 下用。"""
    import torch
    torch.cuda.synchronize()
    a = b = 0.0
    for t in _group_tensors(runner, gid):
        x = t[bid].double()
        a += float(x.sum()); b += float(x.abs().sum())
    return '%.6e/%.6e' % (a, b)


def _snap_alloc():
    import torch
    t = torch.zeros((SNAP_SLOTS + 6,), dtype=torch.int32, device='cuda')   # R10：格 P（-1 = 没拍）+ 锁存 + flag + 4 个计数
    t[:SNAP_SLOTS] = -1
    return t


def _snap_nc_copy(runner, rid, dst, slot):
    """把 worker 侧 GPU 上这个请求的 num_computed_tokens（本步开头 = 已处理 token 数）拷进 dst[slot]（设备内，不同步）。"""
    rs = runner.req_states
    i = rs.req_id_to_index[rid]
    dst[slot:slot + 1].copy_(rs.num_computed_tokens.gpu[i:i + 1])


def _snap_read(nc):
    return None if nc is None else [int(x) for x in nc.cpu().tolist()]


_CK = {'k': None, 'G': 1024, 'CH': 4096, 'n': 0, 'nf': 0, 'dead': None,
       'vleft': int(ENV.get('PAITON_FN_R8_COND_VERIFY', '0') or 0)}


def cond_decide(last, drafts, recent_out, stops, force, latch):
    """条件快照判定的 Python 参照（与 _r8_cond_flag 逐条对应；自测用）。每步开头调用：
    last = 上一步最后一个采样 token（本步第一个输入）；drafts = 本步要验证的草稿；recent_out = 输出里最近 1+spec 个 token。
    拍 ⇔ 未锁存 且（last 是停止 token：停止 token 是上一步最后一个 → 本步开头 P = 停止 token 位置，可用
                  或 草稿里有停止 token：它可能在本步被接受、后面还会再接受 token → 必须在本步开头拍，下一步开头就晚了
                  或 force：max_tokens 临近）。
    锁存 ⇔ 输出里已经真的采到了停止 token（last 或 recent_out 含）→ 之后不再拍，保住那一格（异步下停止后还可能多跑 1–2 步）。"""
    st = set(stops)
    hit_last = last in st
    hit_dr = any(d in st for d in drafts)
    seen = hit_last or any(t in st for t in recent_out)
    do = (not latch) and (hit_last or hit_dr or bool(force))
    return do, (latch or seen)


assert SNAP_SLOTS == 2, '_r8_cond_flag 的 aux 布局按 2 格写死'


def _cond_kernel():
    """两个 kernel：判定（1 个 program，写 flag / nc / 锁存 / 计数）+ 拷贝（读 flag，grid-stride）。分两次发是为了让
    所有拷贝 program 看到同一个判定（单 kernel 里一个 program 改锁存、别的 program 再读会读到新值 → 拷一半）。"""
    if _CK['k'] is None:
        import triton
        import triton.language as tl

        @triton.jit
        def _r8_cond_flag(tok_ptr, dr_ptr, nspec, tlen_ptr, row_ptr, p0, stop_ptr, n_stop, force, nc_src, aux_ptr, slot,
                          NS: tl.constexpr, NW: tl.constexpr):
            # aux：[0..SLOTS) 各格的 P（nc），[SLOTS] 锁存，[SLOTS+1] flag，[SLOTS+2..] 计数（拍次数 / 草稿触发 / 末 token 触发 / 锁存次数）
            so = tl.arange(0, NS)
            st = tl.load(stop_ptr + so, mask=so < n_stop, other=-1)
            tok = tl.load(tok_ptr)
            hit_last = tl.max((st == tok).to(tl.int32), axis=0)
            wo = tl.arange(0, NW)
            dr = tl.load(dr_ptr + wo, mask=wo < nspec, other=-2)
            hit_dr = tl.max(tl.max((dr[:, None] == st[None, :]).to(tl.int32), axis=1), axis=0)
            tlen = tl.load(tlen_ptr)
            pos = tlen - 1 - wo
            m = (pos >= p0) & (wo < nspec + 1)
            rt = tl.load(row_ptr + pos, mask=m, other=-2).to(tl.int64)
            seen = tl.max(tl.max(((rt[:, None] == st[None, :]) & m[:, None]).to(tl.int32), axis=1), axis=0)
            L = tl.load(aux_ptr + 2)
            do = (L == 0) & ((hit_last + hit_dr + force) > 0)
            tl.store(aux_ptr + 3, do.to(tl.int32))
            v = tl.load(nc_src)
            tl.store(aux_ptr + slot, v, mask=do)
            nl = ((seen + hit_last) > 0) & (L == 0)
            tl.store(aux_ptr + 2, tl.where(nl, 1, L))
            tl.store(aux_ptr + 4, tl.load(aux_ptr + 4) + do.to(tl.int32))
            tl.store(aux_ptr + 5, tl.load(aux_ptr + 5) + (do & (hit_dr > 0)).to(tl.int32))
            tl.store(aux_ptr + 6, tl.load(aux_ptr + 6) + (do & (hit_last > 0)).to(tl.int32))
            tl.store(aux_ptr + 7, tl.load(aux_ptr + 7) + nl.to(tl.int32))

        @triton.jit
        def _r8_cond_copy(c_src, c_dst, c_n, n_chunks, flag_ptr, G: tl.constexpr, CH: tl.constexpr):
            pid = tl.program_id(0)
            do = tl.load(flag_ptr)
            end = tl.where(do > 0, n_chunks, 0)
            offs = tl.arange(0, CH)
            for c in range(pid, end, G):
                sp = tl.load(c_src + c).to(tl.pointer_type(tl.int32))
                dp = tl.load(c_dst + c).to(tl.pointer_type(tl.int32))
                n = tl.load(c_n + c)
                x = tl.load(sp + offs, mask=offs < n)
                tl.store(dp + offs, x, mask=offs < n)
        _CK['k'] = (_r8_cond_flag, _r8_cond_copy)
    return _CK['k']


def _cond_tables(runner, ops):
    """[(gid, src_bid, dst_bid)] → 按 CH 个 int32 切块的 (src 地址, dst 地址, 元素数) 三张设备表。"""
    import torch
    CH = _CK['CH']
    cs, cd, cn = [], [], []
    nbytes = 0
    for gid, s, d in ops:
        for t in _group_tensors(runner, gid):
            a, b = t[s], t[d]
            nb = a.numel() * a.element_size()
            if not (a.is_contiguous() and b.is_contiguous()) or nb % 4 or a.data_ptr() % 4 or b.data_ptr() % 4:
                raise RuntimeError('条件快照：组 %d 的状态张量不连续或未按 4 字节对齐（%s）' % (gid, tuple(a.shape)))
            ne = nb // 4
            for o in range(0, ne, CH):
                cs.append(a.data_ptr() + 4 * o)
                cd.append(b.data_ptr() + 4 * o)
                cn.append(min(CH, ne - o))
            nbytes += nb
    dev = 'cuda'
    return (torch.tensor(cs, dtype=torch.int64, device=dev), torch.tensor(cd, dtype=torch.int64, device=dev),
            torch.tensor(cn, dtype=torch.int32, device=dev), len(cs), nbytes)


def _cond_snap(runner, rid, ops, slot, snap, force):
    """R10 问题 2：条件快照（一次 kernel launch；设备上判断上一步采样 token 是不是停止 token；不同步）。"""
    import torch
    tabs = snap.setdefault('ctab', {})
    if slot not in tabs:
        tabs[slot] = _cond_tables(runner, ops)
        if 'stop_d' not in snap:
            st = list(snap.get('stop') or ())[:COND_NS]
            snap['stop_d'] = torch.tensor(st + [-1] * (COND_NS - len(st)), dtype=torch.int64, device='cuda')
            snap['n_stop'] = len(st)
            _log('条件快照：停止 token %s；每格 %d 块 %.1f MB' % (st, tabs[slot][3], tabs[slot][4] / 2 ** 20))
    c_src, c_dst, c_n, nch, _nb = tabs[slot]
    rs = runner.req_states
    i = rs.req_id_to_index[rid]
    G = _CK['G']
    kf, kc = _cond_kernel()
    aux = snap['nc']
    dr = rs.draft_tokens[i]
    nspec = int(dr.shape[0]) if dr.dim() == 1 else 0
    kf[(1,)](rs.last_sampled_tokens.view(-1)[i:i + 1], dr if nspec else snap['stop_d'], nspec, rs.total_len.gpu[i:i + 1],
             rs.all_token_ids.gpu[i], int(snap.get('p0') or 0), snap['stop_d'], snap['n_stop'], 1 if force else 0,
             rs.num_computed_tokens.gpu[i:i + 1], aux, slot, NS=COND_NS, NW=8)
    kc[(G,)](c_src, c_dst, c_n, nch, aux[SNAP_SLOTS + 1:SNAP_SLOTS + 2], G=G, CH=_CK['CH'])
    _CK['n'] += 1
    if force and _CK['vleft'] > 0:
        _CK['vleft'] -= 1                                    # PAITON_FN_R8_COND_VERIFY=N：前 N 次强制拍之后同步核对（调试，默认 0）
        torch.cuda.synchronize()
        bad = [(g, tuple(t.shape)) for g, s_, d_ in ops for t in _group_tensors(runner, g) if not torch.equal(t[s_], t[d_])]
        ncv = int(snap['nc'][slot].item()) if int(snap['nc'][SNAP_SLOTS + 1].item()) else -9
        ncs = int(rs.num_computed_tokens.gpu[i].item())
        _log('%s条件快照自检：req=%s slot %d 强制拍 → 状态逐位%s（%d 组）；nc 写入 %d / 源 %d' % (
            '!!! ' if (bad or ncv != ncs) else '', rid, slot, '相同' if not bad else '不同 %s' % bad[:3], len(ops), ncv, ncs))
    if force:
        _CK['nf'] += 1
        if _CK['nf'] <= 3 or _CK['nf'] % 100 == 0:
            _log('条件快照：max_tokens 临近 → 无条件拍（req=%s slot %d；累计 %d 次）' % (rid, slot, _CK['nf']))


def _copy_groups(runner, ops, tag=''):
    """ops: [(gid, src_bid, dst_bid)]；对该组每层的每个状态张量做 t[dst].copy_(t[src])（当前流，图外）。"""
    nbytes = 0
    dl, sl = [], []
    for gid, s, d in ops:
        if DEBUG:
            _log('dbg %s g%d src b%d %s | dst b%d before %s' % (tag, gid, s, _fp(runner, gid, s), d, _fp(runner, gid, d)))
        for t in _group_tensors(runner, gid):
            dl.append(t[_bid(d)])
            sl.append(t[_bid(s)])
            nbytes += t[_bid(d)].numel() * t[_bid(d)].element_size()
    if dl:
        import torch
        try:
            torch._foreach_copy_(dl, sl)
        except Exception:                                                       # noqa: BLE001
            for a, b in zip(dl, sl):
                a.copy_(b)
    return nbytes


_OV = {'mod': None, 'looked': 0}


def _overlay():
    """覆盖层模块（fnx_experts，经 --plugin-overlay 装进插件包；名字不固定 → 按属性找）。"""
    if _OV['mod'] is None and _OV['looked'] < 3:
        _OV['looked'] += 1
        for name, m in list(sys.modules.items()):
            if name.endswith('fnx_experts') and hasattr(m, '_cont_dec_ok') and isinstance(getattr(m, '_S', None), dict):
                _OV['mod'] = m
                _log('覆盖层 %s：续算步解码路径上限 R4_CONT_DEC_M=%s' % (name, m._cont_dec_m()))
                break
    return _OV['mod']


def _step_flags(nst):
    """本步只有一个请求、且它带了 r8_pfdec / r8_fdec / r8_rstat 时，把覆盖值交给覆盖层（_S['r8_step']）；步结束清掉。"""
    ov = _overlay() if (nst is None or CORE.rflags) else _OV['mod']
    if ov is None:
        return
    st = {}
    if nst and len(nst) == 1:
        fl = CORE.rflags.get(next(iter(nst)))
        if fl:
            if fl.get('pfdec') is not None:
                st['cont_dec'] = fl['pfdec']
            if fl.get('fdec') is not None:
                st['fresh_dec'] = fl['fdec']              # C2 第一步：首轮步解码路径
            if fl.get('rstat') is not None:
                st['rstat'] = fl['rstat']
            if fl.get('pfrt') is not None:
                st['cont_rt'] = fl['pfrt']
    ov._S['r8_step'] = st


from time import perf_counter as _pc  # noqa: E402
_HT = {'n': 0, 'hook': 0.0, 'step': 0.0, 'sn': 0, 'snhook': 0.0}


def _hook_time(hook_s, step_s, sn):
    """worker 钩子自己的主机时间（不含原 execute_model）；每 2000 步打一行：证明不拍快照时钩子开销可忽略。"""
    h = _HT
    h['n'] += 1
    h['step'] += step_s
    if sn:
        h['sn'] += 1
        h['snhook'] += hook_s
    else:
        h['hook'] += hook_s
    if h['n'] % 2000 == 0:
        k = h['n'] - h['sn']
        _log('钩子主机时间（近 2000 步）：普通步 %.1f µs/步（%d 步），拍快照的步 %.1f µs/步（%d 步）；原 execute_model 主机 %.2f ms/步' % (
            1e6 * h['hook'] / max(k, 1), k, 1e6 * h['snhook'] / max(h['sn'], 1), h['sn'], 1e3 * h['step'] / h['n']))
        h.update(n=0, hook=0.0, step=0.0, sn=0, snhook=0.0)


def on_runner_module(mod):
    R = mod.GPUModelRunner
    if getattr(R, '_r8', False):
        return
    orig = R.execute_model

    def execute_model(self, scheduler_output=None, *a, **kw):
        if CORE is None or _DEAD['why'] or scheduler_output is None:
            return orig(self, scheduler_output, *a, **kw)
        if _PID['worker'] is None:
            _PID['worker'] = os.getpid()
            if _PID['worker'] != _PID['sched']:
                _disable('worker pid %s != scheduler pid %s' % (_PID['worker'], _PID['sched']))
                return orig(self, scheduler_output, *a, **kw)
            _log('worker 钩子生效（pid %d，同进程）' % _PID['worker'])
        _RUN['self'] = self                                     # C3：调度器侧的停车下放/回搬要读 KV 张量
        # R13 P1b：本步有 prefill 且在途预写回 → 在任何 restore H2D / 模型前向 / 专家 H2D 之前同步等完。
        try:
            CORE.pf_wait_worker(scheduler_output)
        except Exception as e:                                          # noqa: BLE001
            _tb('prefill wait（worker）')
            _disable('prefill wait（worker）: %r' % (e,))
            return orig(self, scheduler_output, *a, **kw)
        nst0 = scheduler_output.num_scheduled_tokens or {}
        if len(nst0) == 1:
            fl0 = CORE.rflags.get(next(iter(nst0)))
            if fl0 is not None and fl0.get('hookoff') == 1:
                return orig(self, scheduler_output, *a, **kw)       # R10：本请求的步完全旁路模块（测量对照）
        ends = {}
        _t0 = _pc()
        _sn = False
        try:
            for nr in getattr(scheduler_output, 'scheduled_new_reqs', ()) or ():
                ops = CORE.worker_new_req(nr.req_id, nr.block_ids)
                if DEBUG and nr.req_id in CORE.installed:
                    for g in CORE.mamba_gids:
                        _log('dbg resume-entry req=%s case=%s g%d col0 b%d %s' % (
                            nr.req_id, CORE.installed[nr.req_id][0], g, nr.block_ids[g][0], _fp(self, g, nr.block_ids[g][0])))
                if ops:
                    b = _copy_groups(self, ops, 'restore %s' % nr.req_id)
                    _log('restore req=%s: %d groups, %.1f MB' % (nr.req_id, len(ops), b / 2 ** 20))
                ends[nr.req_id] = int(nr.num_computed_tokens)
            cr = getattr(scheduler_output, 'scheduled_cached_reqs', None)
            if cr is not None:
                for rid, nc in zip(cr.req_ids, cr.num_computed_tokens):
                    ends[rid] = int(nc)
            nst = scheduler_output.num_scheduled_tokens or {}
            ends = {rid: nc + int(nst.get(rid, 0)) for rid, nc in ends.items() if rid in CORE.plans}
            _step_flags(nst)
            if len(nst) == 1:
                rid0 = next(iter(nst))
                sn = CORE.worker_snapshot(rid0)
                if sn is not None:
                    _sn = True
                    ops, slot, snap = sn
                    if snap.get('nc') is None:
                        snap['nc'] = _snap_alloc()
                    if snap.get('cond'):
                        if _CK.get('dead') is None:
                            try:
                                _cond_snap(self, rid0, ops, slot, snap, rid0 in CORE.force)
                            except Exception as e:                              # noqa: BLE001
                                _CK['dead'] = repr(e)                           # 只停条件快照（格子 P 保持 -1 → 回退情形 B），模块其余照常
                                _log('!!! 条件快照失败（%r）→ 本进程不再拍条件快照' % (e,))
                    else:
                        _copy_groups(self, ops)
                        _snap_nc_copy(self, rid0, snap['nc'], slot)
                    if snap['n'] <= 2 or snap['n'] % 500 == 0:
                        _log('snapshot req=%s #%d -> slot %d' % (rid0, snap['n'], slot))
        except Exception as e:                                                  # noqa: BLE001
            _tb('worker pre')
            _disable('worker pre: %r' % (e,))
            return orig(self, scheduler_output, *a, **kw)
        _t1 = _pc()
        try:
            out = orig(self, scheduler_output, *a, **kw)
        finally:
            _step_flags(None)
        _t2 = _pc()
        try:
            for rid, end in ends.items():
                ops = CORE.worker_chunk_done(rid, end)
                if ops:
                    _tt = time.perf_counter() if TIMING else 0.0
                    b = _copy_groups(self, ops, 'capture %s@%d' % (rid, end))
                    if TIMING:
                        CORE._tim_add(rid, 'ck', _tt, len(ops))
                    _log('checkpoint req=%s at %d: %.1f MB' % (rid, end, b / 2 ** 20))
        except Exception as e:                                                  # noqa: BLE001
            _tb('worker post')
            _disable('worker post: %r' % (e,))
        _hook_time(_t1 - _t0 + _pc() - _t2, _t2 - _t1, _sn)
        return out
    R.execute_model = execute_model
    R._r8 = True
    _log('GPUModelRunner.execute_model 已包')


HOOKS = {
    'vllm.v1.core.sched.scheduler': on_scheduler_module,
    'vllm.v1.core.kv_cache_manager': on_kv_manager_module,
    'vllm.v1.worker.gpu.model_runner': on_runner_module,
}


class _PostImportFinder(importlib.abc.MetaPathFinder):
    _busy = threading.local()

    def find_spec(self, name, path=None, target=None):
        if name not in HOOKS:
            return None
        # 0.8.7：重入保护（去审查 abl_rt 也装了同写法的导入后查找器、同样挂 vllm.v1.worker.gpu.model_runner；
        # 两个查找器互相调用对方会无限递归 → W1 s8a ABLb RecursionError）。两边都加，各自的钩子都只装一次。
        busy = getattr(self._busy, 'names', None)
        if busy is None:
            busy = self._busy.names = set()
        if name in busy:
            return None
        busy.add(name)
        try:
            for f in sys.meta_path:
                if f is self or not hasattr(f, 'find_spec'):
                    continue
                spec = f.find_spec(name, path, target)
                if spec is not None and spec.loader is not None:
                    break
            else:
                return None
        finally:
            busy.discard(name)
        orig_exec = spec.loader.exec_module

        def exec_module(module):
            orig_exec(module)
            try:
                HOOKS[name](module)
            except Exception as e:                                              # noqa: BLE001
                _disable('hook %s: %r' % (name, e))
        spec.loader.exec_module = exec_module
        return spec


def bootstrap():
    if ENV.get('PAITON_FN_R8_PARK', '0') != '1':
        return
    if any(isinstance(f, _PostImportFinder) for f in sys.meta_path):
        return
    sys.meta_path.insert(0, _PostImportFinder())
    for name, fn in HOOKS.items():
        if name in sys.modules:
            fn(sys.modules[name])
    _log('bootstrap OK（pid %d）' % os.getpid())


# R15 S：多请求步限行启动行（判定器按它取开关与段长；格式定死）。
if MIXCAP and LM_ON and LM_ROWS > DECODE_MAX_M:
    _log('VSTRA R8 mixcap on cap=%d' % LM_ROWS)
    _log('VSTRA R8 realign %s（单请求续算起点不对齐时先补到 %d 边界）' % ('on' if REALIGN else 'off', LM_ROWS))
else:
    _log('VSTRA R8 mixcap off')

# R14 rt6c：模块由 .pth 在 Python 启动时导入 → 在这里读权重前预留并触碰平板（仅引擎进程）。
try:
    early_slab_reserve()
except Exception as _e:                                              # noqa: BLE001
    _log('!!! C3 平板早期预留异常：%r（R8Core 初始化时再试）' % (_e,))
