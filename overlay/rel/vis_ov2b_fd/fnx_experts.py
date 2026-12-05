"""R4-4a overlay：Paiton 热池 + Paiton prefill/解码内核 + A2 邮箱 CPU 冷专家（第一个可用服务）。

接缝与镜像的 `moe_native.NativeExperts` 完全相同（`moe.py` 不改）：
    load_fnq(t, local_ids, threads)      t = fnq 导出容器的六段 CPU 张量（含 exp2）
    partial(x, w, ids, loc_map, out)     m <= 64 走解码（A2 邮箱），m > 64 走 prefill（流式暂存）
    partial_sh(...)                      prefill + 共享专家融合（combine_sh）
    setup_router / setup_fused / update_expert_map / sh_ok / pf_down_fused_ok

数据面（R4-1..R4-3 已验证的组件，这里只做"装进服务"）：
  * 热专家：显存 Paiton 槽（fnq -> v4 -> R4-1 转码，与 Paiton 自己 repack 逐字节相同）。
  * 冷专家：主机 pinned v4 六段（segment-major，A2 的 `exec_set_layer` 按整块注册）。
  * prefill：本层 cold 全量 H2D（v4，分 4 块，块内 H2D 后立刻转码）→ 两层 Paiton 暂存槽（buf A/B）轮流用
    → 每层预建两张 ExpertSrc 表（buf0/buf1）→ `prefill_plan/gate_up/down`（行段 = 整步 8192）。
  * 预取：第 k 层调用一开始就把第 k+1 层的 cold 数据发到 copy 流上（H2D + 转码），因此它的 PCIe 时间
    与第 k 层的 Paiton 计算、第 k+1 层的 trunk 重叠 → 每层 ≈ max(copy, 计算+trunk) 而不是两者相加。
  * 解码：`gcpu_post` → Paiton 解码内核（热，loc_map 冷 = -1）→ `gcpu_wait_add`（R4-3 的 partial 路径），
    m > 24 时按 24 行一批切开（libgcpu 的 GCMAXT=24）。

本轮**不做**：FULL graph 捕获、自适应驻留（换入/换出）、跨层暂存压缩 —— 那是 R4-4b。

env（都带 PAITON_FN_ 前缀，launcher 的 --dev-env 只透传这个前缀）：
  PAITON_FN_FNX_HOT_GIB      热专家总预算（GiB，按 48 层均分）       [16]
  PAITON_FN_R4_HOT_LAYER     直接指定每层热专家数（覆盖上一项）      [按 GiB 算]
  PAITON_FN_R4_ROUTING_JSON  路由频率表                             [/models/ck/common/routing-counts.json]
  PAITON_FN_MOE_PREFILL_ROWS 行段（= 分块）                          [8192]
  PAITON_FN_R4_PREFETCH      1 = 跨层预取（默认开；0 退回串行，用于对照）
  PAITON_FN_R4_COLD_THREADS  A2 CPU 冷专家线程数                     [12]
  PAITON_FN_R4_GC_MAXT       A2 邮箱每批最大行数（= libgcpu 的 GCMAXT）[24]
  PAITON_FN_R4_TIMING        1 = 打印每层 prefill 时间分解            [1]
  PAITON_FN_R4_FLUSH_SYNC    1 = 表刷新前同步 1 次（默认；0 = 纯异步，见 R4-7 子项 3）[1]
  PAITON_FN_R4_FLUSH_MODE    sync = 每轮同步 1 次（默认）；defer = 不等流，表在后续步边界生效（R5-2）[sync]
  PAITON_FN_R4_ELASTIC      1 = 解码期借用空闲显存当额外热槽（prefill 前全部归还）        [0]
  PAITON_FN_R4_ELASTIC_GIB  额外热槽的显存预算（GiB；默认 = 暂存区一半）                [自动]
  PAITON_FN_R4_ELASTIC_AFTER 连续多少个纯解码步之后才借                              [40]
  PAITON_FN_R4_ROUTE_TRACE  1 = 录真实路由（每步每层 top-10 专家 + 权重）到 npz          [0]
  PAITON_FN_R4_ROUTE_CAP    环形缓冲步数                                              [4096]
  PAITON_FN_R4_ROUTE_DUMP_N 每多少步落一次盘                                          [200]
  PAITON_FN_R4_SEED          1 = 新请求按 prefill 路由播种热集（每请求重置）              [0]
  PAITON_FN_R4_SEED_SWAPS    播种期每步最多交换几次（PCIe 预算）                        [24]
  PAITON_FN_R4_DROP_COLD_N   解码时每 token 丢掉权重最小的 n 个冷分配（真的不进 CPU）      [0]
  PAITON_FN_R4_DROP_RENORM   丢掉之后按 token 重新归一权重                              [1]
  PAITON_FN_R4_DROP_FILE     运行期文件开关：文件里写整数即覆盖 DROP_COLD_N（R6-0 b）  [/cache/m1/r4_drop.on]
  PAITON_FN_R4_DROP_DYN      1 = 丢弃个数改成运行期设备值（R6-42）：本步有请求还在算 prompt → 0，纯解码步 → DROP_COLD_N；
                             CUDA graph 回放也生效（图里固化的是指针）。要 R4_FUSE_PRE=1 + libgcpu >= r621  [0]
  PAITON_FN_R4_DROP_DYN_LOG_N  R6-42 计数行的间隔（真实步数）                              [500]
  PAITON_FN_R4_LM_ALIGN      align 模式（前缀缓存）下按层分段：0 = 不分段，1 = 允许（实验）      [0]
  PAITON_FN_R4_LM_ROWS_ALT   按层分段的备用段长：已算行数不是 R4_LM_ROWS 的倍数、但是它的倍数时用它（0 = 关）[0]
  PAITON_FN_R4_MEMDUMP_FILE  出现这个文件就 dump 一次 cuda memory_snapshot（R6-0 d）  [/cache/m1/r4_memdump.on]
  PAITON_FN_R4_PF_TL         1 = 记录 prefill 逐层 hipEvent 时间线（R6-0 c）           [0]
  PAITON_FN_R4_TRACK_ABS     跟踪迟滞：候选分 - 牺牲者分 的绝对门限（EMA 计数单位） [3]
  PAITON_FN_R4_TRACK_EVERY   跟踪节奏：常规档的间隔（步）                [4]
  PAITON_FN_R4_TRACK_K       跟踪节奏：常规档每轮交换上限（对）          [24]
  PAITON_FN_R4_TRACK_HIT_HI  命中 >= 它 → 切"少换档"                   [0.94]
  PAITON_FN_R4_TRACK_EVERY_LO 少换档的间隔（步）                       [16]
  PAITON_FN_R4_TRACK_K_LO    少换档每轮交换上限（对）                   [4]
  PAITON_FN_R4_BSTEPS_MIN    冷启动最少爆发步数（之后才允许冻结）        [16]
  PAITON_FN_R4_STEP_LOG_EVERY  每步时间分解的打印间隔（步）              [100]
  PAITON_FN_R4_HIT_WIN       命中窗口长度（步）                        [100]
  PAITON_FN_R4_PF_UVA        1 = prefill 暂存用 UVA 直转（无 v4 缓冲；服务里会占 CU，别开）[0]
  PAITON_FN_R4_PF_EBATCH     prefill 暂存按专家分批的批数（1 = 整层）    [1]
  PAITON_FN_R4_C4_TRACK_EVERY 1 = 解码步(T<=24)且命中未到 HI 时每步做一次驻留修正（并发用）[0]
                             （也可以运行期开关：在 <cache>/m1 下建 r4_c4_every.on，不必重启/改脚本）
  PAITON_FN_R4_NCHUNK        仅 R4_PF_UVA=0 时：v4 分块数                    [8]
  PAITON_FN_R4_PF_STREAMS    1 = 转码放独立流（H2D 背靠背；但会更占 CU）      [0]
  PAITON_FN_R4_PF_CPU_FRAC   最冷的这个比例的冷专家 prefill 不搬、由 CPU 算    [0]
  PAITON_FN_R4_PF_CPU_MAXMS  CPU 分担每层的主机预算（超了自动退回全 GPU）      [6.0]
  PAITON_FN_R4_PF_SLOTS      分批时的暂存槽数（预取深度 = 槽数-1）            [3]
  PAITON_FN_R4_SKIP_COLD_FRAC 每层按 routing-counts 跳过最冷的这个比例（×512）个专家  [0]
                             （只跳"冷的"：热池里的专家照算；prefill 不搬、解码不进 CPU 冷路径）
  PAITON_FN_R4_SKIP_RENORM   1 = 跳过后把每 token 剩下的 top-k 权重重新归一         [1]
  PAITON_FN_R4_SKIP_COLD_W   解码时冷专家里路由权重 < W 的那次分配直接丢（动态版）   [0]
  PAITON_FN_R4_POOL_THP     1 = 冷专家主机池用 2 MB 大页（mmap+MADV_HUGEPAGE+hipHostRegister）[0]
  PAITON_FN_R4_COLD_PF      冷专家内核的预取模式：0=旧（2 行 @ 4 组）/1=整组/2=整组+尺度+换专家头部 [0]
  PAITON_FN_R4_COLD_PF_D    预取距离（组，1 组 = 384 B）                                  [4]
  PAITON_FN_FNX_COLD_CPUS   冷线程 + 调度线程绑核（"0-11" / "auto"）                     [空=不绑]
  PAITON_FN_R4_PF_PROF       1 = 给 prefill 步做逐算子计时（torch.profiler，写 <cache>/m1/r4_pf_ops_<m>.json）[0]
  PAITON_FN_R4_PF_PROF_N     计时几次 prefill 步                                    [1]
  PAITON_FN_R4_PF_PROF_AFTER 至少跑过这么多步之后才允许计时（避开 init/profile/捕获）     [300]
"""
import ctypes as C
import json
import os
import struct
import sys
import time

import numpy as np
import torch
from torch import nn

try:                                     # 服务里：本文件在 paiton_vllm_plugin.flashnext 包内
    from .moe_native import grouped
    from . import moe_native as MN
except ImportError:                      # 微基准：按文件路径单独载入
    from paiton_vllm_plugin.flashnext.moe_native import grouped
    from paiton_vllm_plugin.flashnext import moe_native as MN

sys.path.insert(0, os.environ.get('PAITON_FN_R4_DIR', '/r4'))
import pf                                # noqa: E402  v4 布局 / Pinned / Staging / SZ / LEVELS
import r4                                # noqa: E402  H2D / 转码
import dec                               # noqa: E402  libgcpu 绑定（exec_init/gcpu_post/gcpu_wait_add）

H, I, NE, TOPK = 2560, 640, 512, 10
DECODE_MAX_M = 64
V = C.c_void_p
_V4K = ('gw', 'gs', 'ge', 'dw', 'ds', 'de')


def _env(name, default):
    return os.environ.get('PAITON_FN_' + name, default)


def _flag(name):
    """运行期开关（文件存在 = 开），用于在同一 serve 里做 A/B，不必重启容器。"""
    return os.path.exists('/cache/m1/' + name)


def _log(*a):
    print('[r4ov]', *a, file=sys.stderr, flush=True)


def _iaddr(p):
    """pf.Pinned.ptr 是 Python int（c_void_p restype），dec.Pinned 退路是 c_void_p —— 两种都收。"""
    return p.value if isinstance(p, C.c_void_p) else int(p)


# ------------------------------------------------------------------ R13 P0：冷池绑 guest node0
# PAITON_FN_R4_POOL_NODE=0 时，每层冷专家主机池（hp_block）用 mmap + mbind(MPOL_BIND, node0) 分配，
# 不调 cold_set_numa、不改 row_node（冷内核线程分派保持原样）；空 = 完全原行为。
_R13POOL = {'try': 0, 'ok': 0, 'bytes': 0, 'done': False, 'shim': None, 'fail_logged': False}

# === R15_HELPERS_BEGIN ===
# R15（docs/R15-实施计划_20261204.md I2/I4）：计划文件 + 统一分配器。没有计划 → 下面的函数都返回 None，原路径。
_R15 = {'vb': None, 'tried': False, 'plan': None, 'reg': None, 'pool_ok': 0, 'pool_miss': 0, 'layers': set(),
        'xcode': None, 'loaded': False, 'must': None}


def _r15_plan_path():
    return os.environ.get('PAITON_FN_VSTRA_PLAN', '/dev/shm/vstra_plan.json')


def _r15_must():
    """引擎进程里计划文件存在且没启用 BUDGET_DISABLE → 冷池/转码必须来自统一分配器。
    取不到合格块就拒绝启动（不再退回原路径，避免冷池两份）。"""
    if _R15['must'] is None:
        _R15['must'] = (os.environ.get('PAITON_FN_BUDGET_DISABLE', '0') != '1'
                        and os.path.isfile(_r15_plan_path()))
    return _R15['must']


def _r15_refuse(why):
    _log('!!! VSTRA OV refuse %s' % why)
    raise RuntimeError('VSTRA OV refuse: %s' % why)


def _r15_vb():
    if not _R15['tried']:
        _R15['tried'] = True
        if _r15_must():
            try:
                import vstra_boot
                if vstra_boot.role() != 'engine':
                    _R15['must'] = False                 # 非引擎进程：不启用（原路径）
                else:
                    p = vstra_boot.plan_read('overlay', log=_log)
                    if not p or p.get('disabled'):
                        _R15['must'] = False
                    elif vstra_boot.arena() is None:
                        _r15_refuse('分配器没起来（arena 为 None）')
                    else:
                        _R15['vb'], _R15['plan'] = vstra_boot, p
            except RuntimeError:
                raise
            except Exception as e:                       # noqa: BLE001
                _r15_refuse('vstra_boot 不可用（%r）' % (e,))
    return _R15['vb']


def _r15_register():
    """返回 (reg(ptr,n)->bool, unreg(ptr))：优先 libr4 的 r4_pin_register，否则 hipHostRegister(Portable)。"""
    if _R15['reg'] is not None:
        return _R15['reg']
    L = r4.lib()
    hip = C.CDLL('libamdhip64.so', use_errno=True)
    hip.hipHostRegister.restype = C.c_int
    hip.hipHostRegister.argtypes = [C.c_void_p, C.c_size_t, C.c_uint]
    hip.hipHostUnregister.restype = C.c_int
    hip.hipHostUnregister.argtypes = [C.c_void_p]
    fn = getattr(L, 'r4_pin_register', None)
    if fn is not None:
        def reg(p, n):
            return bool(fn(C.c_void_p(int(p)), C.c_long(int(n))))
    else:
        def reg(p, n):
            return hip.hipHostRegister(C.c_void_p(int(p)), C.c_size_t(int(n)), 1) == 0
    _R15['reg'] = (reg, lambda p: hip.hipHostUnregister(C.c_void_p(int(p))))
    return _R15['reg']


class _R15Pinned(object):
    """统一分配器的块，接口同 pf.Pinned（n / ptr / np / t / thp / numa / thp_bytes）。"""

    def __init__(self, blk, n):
        self.blk = blk
        self.n = int(n)
        self.ptr = int(blk.ptr)
        self.t = None
        self.thp = False
        self.numa = (blk.node, blk.node, 0) if blk.node is not None else None
        self.np = np.frombuffer((C.c_uint8 * self.n).from_address(self.ptr), dtype=np.uint8)

    def thp_bytes(self):
        return 0


def _r15_pool_take(layer, nbytes, other_path):
    """冷池第 layer 层：取预分配块并注册。None = 没有计划（原来路径）；有计划但取不到 → 拒绝启动。"""
    if _r15_vb() is None:
        if _r15_must():
            _r15_refuse('冷池 layer %d：没有统一分配器（vb 为 None）' % int(layer))
        return None
    if other_path:
        _r15_refuse('冷池 layer %d：外部指定了原路径（R4_COLD_NUMA / R4_POOL_NODE）' % int(layer))
    a = _R15['vb'].arena()
    blk = a.take('pool', int(layer))
    why = None
    if blk is None:
        why = '冷池 pool[%d] 没有块' % layer
    elif blk.nbytes < int(nbytes):
        why = '冷池 pool[%d] 块 %d 字节 < 需要 %d（计划热专家数和本层不一致？）' % (layer, blk.nbytes, nbytes)
    else:
        try:
            reg, unreg = _r15_register()
            ok = blk.register(reg, unreg)
        except Exception as e:                           # noqa: BLE001
            ok = False
            _log('!!! VSTRA OV 冷池 pool[%d] 注册接口异常 %r' % (layer, e))
        if not ok:
            why = '冷池 pool[%d] 注册失败' % layer
    if why:
        _R15['pool_miss'] += 1
        _r15_refuse(why)
    _R15['pool_ok'] += 1
    return _R15Pinned(blk, nbytes)


def _r15_xcode_bufs(R, nb):
    """R6-41 转码缓冲：nb 个块 × 六段视图。没有计划 → None（原 torch pinned）；有计划取不到 → 拒绝启动。"""
    if _r15_vb() is None:
        if _r15_must():
            _r15_refuse('转码缓冲：没有统一分配器（vb 为 None）')
        return None
    a = _R15['vb'].arena()
    need = int(R) * int(sum(pf.SZ))
    out = []
    for i in range(int(nb)):
        blk = a.take('xcode', i)
        if blk is None:
            _r15_refuse('转码缓冲 %d：没有块（需要 %d 字节）' % (i, need))
        if blk.nbytes < need:
            _r15_refuse('转码缓冲 %d：块 %d < 需要 %d' % (i, blk.nbytes, need))
        try:
            reg, unreg = _r15_register()
            ok = blk.registered or blk.register(reg, unreg)
        except Exception as e:                           # noqa: BLE001
            ok = False
            _log('!!! VSTRA OV 转码缓冲 %d 注册接口异常 %r' % (i, e))
        if not ok:
            _r15_refuse('转码缓冲 %d：注册失败' % i)
        base = (C.c_uint8 * blk.nbytes).from_address(blk.ptr)
        flat = torch.frombuffer(base, dtype=torch.uint8)
        segs, off = [], 0
        for sz in pf.SZ:
            segs.append(flat[off:off + int(R) * sz])
            off += int(R) * sz
        out.append(segs)
    _R15['xcode'] = out
    _log('VSTRA OV 转码缓冲 %d × %.1f MiB 用统一分配器的块（node=%s）' % (
        nb, need / 2 ** 20, a.blocks['xcode'][0].node))
    return out


def _r15_mpol(mode, node=None):
    """本线程内存策略（0 default / 1 preferred / 4 local）。"""
    try:
        libc = C.CDLL(None, use_errno=True)
        if node is None:
            rc = libc.syscall(238, int(mode), None, C.c_ulong(0))
        else:
            mask = (C.c_ulong * 16)()
            mask[int(node) // 64] |= 1 << (int(node) % 64)
            rc = libc.syscall(238, int(mode), mask, C.c_ulong(16 * 64))
        return rc == 0
    except Exception:                                    # noqa: BLE001
        return False


def _r15_cold_threads_begin():
    if _r15_vb() is None or not (_R15['plan'] or {}).get('place'):
        return None
    ok = _r15_mpol(4)                                    # MPOL_LOCAL：冷线程继承
    _log('VSTRA OV 冷线程创建前 本线程策略 → MPOL_LOCAL %s' % ('OK' if ok else '!!! 失败'))
    return _R15['plan']['place']['service']


def _r15_cold_threads_end(svc):
    if svc is None:
        return
    ok = _r15_mpol(1, svc)
    _log('VSTRA OV 冷线程创建后 本线程策略 → MPOL_PREFERRED node%s %s' % (svc, 'OK' if ok else '!!! 失败'))


def _r15_layer_done(l):
    if _R15['vb'] is None:
        return
    _R15['layers'].add(int(l))
    if len(_R15['layers']) >= 48 and not _R15['loaded']:
        _R15['loaded'] = True
        _log('VSTRA OV 冷池 48 层：统一分配器 %d 层，原路径 %d 层' % (_R15['pool_ok'], _R15['pool_miss']))
        try:
            _R15['vb'].loaded()
        except Exception:                                # noqa: BLE001
            pass


# ---------------------------------------------------------------- R6-41 等待上限与诊断（R14 N4 A2）
# 默认 30 s = 原超时；PAITON_FN_R4_TC_WAIT_MAX 可配（窗口/候选生产 300）。
# 等待 > 5 s 起每 5 s 打一行（阶段由工作线程写：synchronize / r4_tc_cpu / H2D / idle）。
def _r15_cputc_wait_max():
    """R6-41 等待上限。默认 30 = 原超时；窗口 300（PAITON_FN_R4_TC_WAIT_MAX）。"""
    try:
        v = int(float(os.environ.get('PAITON_FN_R4_TC_WAIT_MAX', '30') or 30))
    except (TypeError, ValueError):
        v = 30
    return v if v > 0 else 30


def _r15_cputc_phase(st, name, b):
    """工作线程当前阶段（主线程诊断用）；三次赋值，不加锁。"""
    st['phase'] = name
    st['phase_b'] = int(b)
    st['phase_since'] = time.monotonic()


def _r15_cputc_psi_pswp():
    """(psi_full_avg10, pswpin, pswpout)；读不到写 NA / None。"""
    psi, pin, pout = 'NA', None, None
    try:
        with open('/proc/pressure/memory', 'r', errors='replace') as f:
            for ln in f:
                if ln.startswith('full '):
                    for kv in ln.split()[1:]:
                        if kv.startswith('avg10='):
                            psi = kv[6:]
    except OSError:
        pass
    try:
        with open('/proc/vmstat', 'r', errors='replace') as f:
            for ln in f:
                q = ln.split()
                if len(q) == 2 and q[0] == 'pswpin':
                    pin = int(q[1])
                elif len(q) == 2 and q[0] == 'pswpout':
                    pout = int(q[1])
    except (OSError, ValueError):
        pass
    return psi, pin, pout


def _r15_cputc_evicted_ms():
    """kfd 队列被停掉的累计毫秒（本进程）；读不到写 NA。"""
    try:
        base = '/sys/class/kfd/kfd/proc/%d' % os.getpid()
        tot = 0
        n = 0
        for nm in os.listdir(base):
            if not nm.startswith('stats_'):
                continue
            try:
                with open(os.path.join(base, nm, 'evicted_ms'), 'rb') as f:
                    tot += int((f.read() or b'0').strip() or 0)
                n += 1
            except (OSError, ValueError):
                continue
        return str(tot) if n else 'NA'
    except OSError:
        return 'NA'


def _r15_cputc_diag(st, b, waited, base):
    psi, pin, pout = _r15_cputc_psi_pswp()

    def _d(a, c):
        if a is None or c is None:
            return 'NA'
        return '%.1f' % ((c - a) * 4096.0 / 2 ** 20)

    _log('R6-41 等待告警 等待=%.0fs 阶段=%s pswpin增量=%sMiB pswpout增量=%sMiB'
         ' psi_full_avg10=%s evicted_ms=%s（块 %d）'
         % (waited, st.get('phase') or 'NA', _d(base[1], pin), _d(base[2], pout),
            psi, _r15_cputc_evicted_ms(), b))


def _r15_cputc_wait_ev(st, ev, b):
    """等 issued[b]：> 5 s 起每 5 s 打告警，到 WAIT_MAX 才返回 False（默认 30 = 原超时）。"""
    wmax = float(_r15_cputc_wait_max())
    first = 5.0 if wmax > 5.0 else wmax
    if ev.wait(timeout=first):
        return True
    if wmax <= 5.0:
        return False
    base = _r15_cputc_psi_pswp()
    t0 = time.monotonic()
    waited = first
    while waited < wmax:
        _r15_cputc_diag(st, b, waited, base)
        step = min(5.0, wmax - waited)
        if ev.wait(timeout=step):
            return True
        waited = time.monotonic() - t0 + first
    return ev.is_set()
# === R15_HELPERS_END ===


def _r13_pin_register_shim():
    """生产 libr4.so 没有 r4_pin_register（只有 libr4.so.r64 有），而 pf.Pinned._alloc_numa 要调它。
    这里给 r4.lib() 的对象补一个同语义函数（hipHostRegister Portable，见 work/r4/src/transcode.hip:210），
    再用 4 KiB 的 mmap+mbind(node0)+register 预检整条路；返回 True/False（结果只算一次）。"""
    if _R13POOL['shim'] is not None:
        return _R13POOL['shim']
    ok = False
    try:
        L = r4.lib()
        try:
            L.r4_pin_register                       # noqa: B018  dlsym 探测（生产库没有就补）
        except AttributeError:
            hip = C.CDLL('libamdhip64.so', use_errno=True)
            hip.hipHostRegister.restype = C.c_int
            hip.hipHostRegister.argtypes = [C.c_void_p, C.c_size_t, C.c_uint]
            hip.hipHostUnregister.restype = C.c_int
            hip.hipHostUnregister.argtypes = [C.c_void_p]

            def _reg(p, n):
                pv = p.value if isinstance(p, C.c_void_p) else int(p)
                nv = n.value if hasattr(n, 'value') else int(n)
                if not pv or nv <= 0:
                    return 0
                return 1 if hip.hipHostRegister(C.c_void_p(pv), C.c_size_t(nv), 1) == 0 else 0

            L.r4_pin_register = _reg
            L.r13_hip = hip
        # 预检：4 KiB mmap + mbind node0 + 触碰页 + hipHostRegister，然后撤销（不碰 48 层池）
        libc = C.CDLL('libc.so.6', use_errno=True)
        libnuma = C.CDLL('libnuma.so.1', use_errno=True)
        libnuma.numa_available.restype = C.c_int
        if libnuma.numa_available() < 0:
            raise RuntimeError('libnuma 不可用')
        libnuma.mbind.restype = C.c_int
        libnuma.mbind.argtypes = [C.c_void_p, C.c_ulong, C.c_int, C.POINTER(C.c_ulong),
                                  C.c_ulong, C.c_uint]
        libc.mmap.restype = C.c_void_p
        libc.mmap.argtypes = [C.c_void_p, C.c_size_t, C.c_int, C.c_int, C.c_int, C.c_long]
        libc.munmap.restype = C.c_int
        libc.munmap.argtypes = [C.c_void_p, C.c_size_t]
        p = libc.mmap(None, 4096, 0x3, 0x22, -1, 0)       # MAP_PRIVATE|MAP_ANONYMOUS
        if not p or p == C.c_void_p(-1).value:
            raise RuntimeError('mmap 失败')
        mask = C.c_ulong(1)                               # node0
        if libnuma.mbind(C.c_void_p(p), C.c_size_t(4096), 2, C.byref(mask),
                         C.c_ulong(64), C.c_uint(0)) != 0:
            libc.munmap(C.c_void_p(p), C.c_size_t(4096))
            raise RuntimeError('mbind node0 失败 errno=%d' % C.get_errno())
        np.frombuffer((C.c_uint8 * 4096).from_address(p), dtype=np.uint8)[::4096] = 1
        if not L.r4_pin_register(C.c_void_p(p), C.c_long(4096)):
            libc.munmap(C.c_void_p(p), C.c_size_t(4096))
            raise RuntimeError('hipHostRegister 失败')
        if getattr(L, 'r13_hip', None) is not None:
            L.r13_hip.hipHostUnregister(C.c_void_p(p))
        libc.munmap(C.c_void_p(p), C.c_size_t(4096))
        ok = True
    except Exception as e:                           # noqa: BLE001
        _log('!!! 冷池绑 node0 预检失败（%r）' % (e,))
    _R13POOL['shim'] = ok
    return ok


def _r13pool_note(ok, nbytes):
    """记一次冷池分配；48 层装完后打一行汇总（成功字节数 = GiB 分子）。"""
    d = _R13POOL
    d['try'] += 1
    if ok:
        d['ok'] += 1
        d['bytes'] += int(nbytes)
    if not d['done'] and d['try'] >= 48:
        d['done'] = True
        _log('R13 冷池绑 node0 ok=%d/%d GiB=%.1f'
             % (d['ok'], d['try'], d['bytes'] / 2 ** 30))


# ------------------------------------------------------------------ R4-11 子项 1：跳过太冷专家的权重掩码
def skip_weights(w, ids, skip_m=None, cold_m=None, wmin=0.0, renorm=True):
    """把"被跳过的专家"和"冷专家里权重 < wmin 的分配"的权重置 0（纯设备索引/逐元素，图内安全、不新增同步）。

    w / ids：[m, s]（s = top-k）；skip_m / cold_m：[512] bool（按全局专家 id 索引，装载期建好）。
    `wmin` 只在解码用（动态版），prefill 传 0。返回新张量，**不改调用者的 w**；
    两个开关都关时**原样返回同一个对象**，一个 kernel 也不多发（保证"关 = 逐位等于现状"）。
    重归一按 token 做：sum 为 0 的行（全丢）clamp 后仍是 0，不会出 NaN。
    """
    if skip_m is None and (cold_m is None or wmin <= 0):
        return w
    drop = None
    if skip_m is not None:
        drop = skip_m[ids]
    if wmin > 0 and cold_m is not None:
        d2 = (w < wmin) & cold_m[ids]
        drop = d2 if drop is None else (drop | d2)
    if drop is None:
        return w
    w = w.masked_fill(drop, 0.0)
    if renorm:
        den = w.sum(-1, keepdim=True, dtype=torch.float32).clamp_min(1e-12)
        w = (w.float() / den).to(w.dtype)
    return w


# ------------------------------------------------------------------ fnq -> v4（与 work/m1 / tg2 同值）
def _lay_from_t(t, n):
    return dict(
        gu=t['gu_codes'].view(torch.int32).reshape(n, 10, 128, 240).contiguous(),
        gs=t['gu_scales'].view(torch.uint8).reshape(n, 10, 128, 40).contiguous(),
        dn=t['dn_codes'].view(torch.int32).reshape(n, 5, 2560, 12).contiguous(),
        ds=t['dn_scales'].view(torch.uint8).reshape(n, 5, 2560, 2).contiguous(),
        ge=torch.pow(2.0, t['gu_exp2'].float().reshape(n)).contiguous(),
        de=torch.pow(2.0, t['dn_exp2'].float().reshape(n)).contiguous())


def _unpack3(words):
    w = words.to(torch.int64) & 0xFFFFFFFF
    w4 = torch.cat([w, torch.zeros_like(w[..., :1])], -1)
    outs = []
    for i in range(32):
        b = 3 * i
        wi, sh = b // 32, b % 32
        outs.append(((w4[..., wi] | (w4[..., wi + 1] << 32)) >> sh) & 7)
    return torch.stack(outs, -1).reshape(*words.shape[:-2], -1)


def _codes_gu(lay, e0, e1):
    w = lay['gu'][e0:e1]
    n = w.shape[0]
    c = _unpack3(w.reshape(n, 10, 128, 80, 3)).to(torch.uint8)
    return c.reshape(n, 5, 2, 128, 2560).permute(0, 2, 1, 3, 4).reshape(n, 1280, 2560)


def _codes_dn(lay, e0, e1):
    w = lay['dn'][e0:e1]
    n = w.shape[0]
    c = _unpack3(w.reshape(n, 5, 2560, 4, 3)).to(torch.uint8)
    return c.permute(0, 2, 1, 3).reshape(n, 2560, 640)


def _pack_codes(c):
    n, R, K = c.shape
    RB, G = R // 16, K // 64
    c = c.reshape(n, RB, 16, G, 4, 2, 2, 4).to(torch.int64)
    q = (torch.arange(4, device=c.device).view(4, 1) * 2 + torch.arange(2, device=c.device).view(1, 2))
    sh = q.view(1, 1, 1, 1, 4, 1, 2, 1) + 8 * torch.arange(4, device=c.device).view(1, 1, 1, 1, 1, 1, 1, 4)
    w = torch.stack([(((c >> p) & 1) << sh).sum(dim=(4, 6, 7)) for p in range(3)], -1)
    w = w.permute(0, 1, 3, 4, 2, 5).contiguous().reshape(n, RB, G, 32, 3)
    return torch.where(w >= 2 ** 31, w - 2 ** 32, w).to(torch.int32)


def _scales_gu(lay, e0, e1):
    s = lay['gs'][e0:e1]
    n = s.shape[0]
    s = s.reshape(n, 5, 2, 128, 40).permute(0, 2, 1, 3, 4).reshape(n, 1280, 40)
    return s.reshape(n, 80, 16, 40).permute(0, 1, 3, 2).contiguous()


def _scales_dn(lay, e0, e1):
    s = lay['ds'][e0:e1]
    n = s.shape[0]
    s = s.permute(0, 2, 1, 3).reshape(n, 2560, 10)
    return s.reshape(n, 160, 16, 10).permute(0, 1, 3, 2).contiguous()


def v4_from_fnq(t, n, chunk=8):
    """fnq 六段（CPU 张量）-> v4 六段（GPU，段内专家连续）。"""
    lay = _lay_from_t({k: v.cuda() for k, v in t.items()}, n)
    gw, gs, dw, ds = [], [], [], []
    for e0 in range(0, n, chunk):
        e1 = min(n, e0 + chunk)
        gw.append(_pack_codes(_codes_gu(lay, e0, e1)))
        gs.append(_scales_gu(lay, e0, e1))
        dw.append(_pack_codes(_codes_dn(lay, e0, e1)))
        ds.append(_scales_dn(lay, e0, e1))
    out = {'gw': torch.cat(gw).contiguous().view(torch.uint8).reshape(n, -1),
           'gs': torch.cat(gs).contiguous().view(torch.uint8).reshape(n, -1),
           'ge': lay['ge'].float().contiguous(),
           'dw': torch.cat(dw).contiguous().view(torch.uint8).reshape(n, -1),
           'ds': torch.cat(ds).contiguous().view(torch.uint8).reshape(n, -1),
           'de': lay['de'].float().contiguous()}
    del lay
    return out


# ------------------------------------------------------------------ 进程级共享状态
_S = {'lib': None, 'init': False, 'gcpu': False, 'layers': {}, 'order': [], 'pos': {},
      'stage': None, 'scratch': None, 'cs': None, 'timing': {}, 'cev': {}, 'flush': {},
      'pv4': None, 'hist': None, 'burst': None, 'saw_prefill': False, 'res_on': False,
      'outb': {}}


def _xfer_args():
    """r4_h2d/r4_d2h/r4_d2d 的 ctypes 原型（缺了就会把 64 位指针截成 32 位 → hipErrorInvalidValue，R4-5b W3 的坑）。"""
    if _S.get('xfer_ok'):
        return
    L = r4.lib()
    V = C.c_void_p
    for f in ('r4_h2d', 'r4_d2h', 'r4_d2d'):
        fn = getattr(L, f)
        fn.argtypes = [V, V, C.c_long, V]
        fn.restype = C.c_int
    _S['xfer_ok'] = True


def _lib_gcpu():
    if _S['lib'] is None:
        _S['lib'] = dec._lib_gcpu()
    return _S['lib']


def _ensure_exec(n_layers=64):
    """exec_init 一次（A2 的层槽/邮箱）；exec_gcpu(1) 在第一次计算调用时再开（那时所有层都注册完了）。"""
    if _S['init']:
        return
    _S['init'] = True
    lib = _lib_gcpu()
    maxt = int(_env('R4_GC_MAXT', '24'))
    thr = int(_env('R4_COLD_THREADS', '12'))
    r = lib.exec_init(int(n_layers), maxt, thr)
    if r:
        raise RuntimeError(f'exec_init: {r}')
    _S['gc_max'] = maxt
    _log(f'exec_init ok（层槽 {n_layers}，邮箱 maxT {maxt}，冷线程 {thr}）')


def _ensure_gcpu():
    if _S['gcpu']:
        return
    _S['gcpu'] = True
    lib = _lib_gcpu()
    V = C.c_void_p
    lib.exec_set_tables.argtypes = [C.c_int, C.POINTER(C.c_int), C.POINTER(C.c_int), V]
    lib.exec_gcpu_count.argtypes = [C.c_int]
    lib.exec_gcpu_cnt_d2h.argtypes = [V, V]
    lib.exec_gcpu_cnt_reset.argtypes = [V]
    for f in ('exec_gcpu_count', 'exec_gcpu_cnt_d2h', 'exec_gcpu_cnt_reset'):
        getattr(lib, f).restype = C.c_int
    # R4-6b（评审）：沿用旧架构 A4 的 CPU 侧调优——旧 overlay 有、R4 overlay 漏了。
    # 缺了它，调度线程在层间隙 > 100 µs 时睡下去（usleep 退避到 4 ms），TG 在 ~50 / ~98 两档之间跳。
    os.environ.setdefault('PAITON_FN_FNX_COLD_CPUS', _env('R4_COLD_CPUS', '0-11'))   # exec_gcpu 启动时读
    # R6-13（评审）：冷专家线程和调度线程绑在 R4_COLD_CPUS；进程里其余线程（主线程 220% 忙等、PLE、驱动线程…）
    # 默认亲和性是全部核，会落到冷专家的核上抢占（实测每步冷计算 12→19–23 ms）。R4_OTHER_CPUS 指定后，
    # 先把现有全部线程挪过去（之后新建的线程继承），再由 exec_gcpu 把冷线程钉回 R4_COLD_CPUS。
    _oc = _env('R4_OTHER_CPUS', '')
    if _oc:
        try:
            cpus = set()
            for part in _oc.split(','):
                a_, _, b_ = part.partition('-')
                cpus.update(range(int(a_), int(b_ or a_) + 1))
            n_ok = 0
            # 容器里的全部进程（API server 也在流式吐 token / 反分词，同样会落到冷专家的核上）
            for pid in [d for d in os.listdir('/proc') if d.isdigit()]:
                try:
                    tids = os.listdir('/proc/%s/task' % pid)
                except OSError:
                    continue
                for tid in tids:
                    try:
                        os.sched_setaffinity(int(tid), cpus)
                        n_ok += 1
                    except OSError:
                        pass
            _log('R6-13：%d 个线程挪到 CPU %s（冷专家线程随后钉回 %s）' % (n_ok, _oc, os.environ.get('PAITON_FN_FNX_COLD_CPUS')))
        except Exception as _e:                # noqa: BLE001
            _log('!!! R4_OTHER_CPUS 设置失败（%r）' % (_e,))
    _r15_svc = _r15_cold_threads_begin()
    r = lib.exec_gcpu(1)
    _r15_cold_threads_end(_r15_svc)
    if r:
        raise RuntimeError(f'exec_gcpu(1): {r}')
    dspin, spin = int(_env('R4_DSPIN', '4000')), int(_env('R4_COLD_SPIN', '3000'))
    lib.exec_gcpu_dspin.argtypes = [C.c_int]
    lib.exec_gcpu_dspin.restype = None
    lib.exec_gcpu_dspin(dspin)
    lib.cold_set_spin.argtypes = [C.c_int]
    lib.cold_set_spin.restype = None
    lib.cold_set_spin(spin)
    _log('A4 调优：调度线程 spin %d µs、冷线程 spin %d µs、CPU %s'
         % (dspin, spin, os.environ.get('PAITON_FN_FNX_COLD_CPUS')))
    lib.exec_gcpu_count(1)                 # 图内累计解码路由直方图（驻留决策用）
    if _ts_on():
        _ts_init()                         # R6-7：时间戳缓冲在捕获前分配
        _ts_patch_ops()
        _log('R6-7 graph 内时间戳已开（buf %d 条）' % _TS['cap'])
    for m in (1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64):
        _out_buf(m)                        # 图捕获前把输出缓冲备好（捕获里不新分配）
    _log('exec_gcpu(1) ok（A2 邮箱冷路径已开；路由直方图已开）')


def _rows():
    return max(DECODE_MAX_M + 1, int(_env('MOE_PREFILL_ROWS', '8192')))


def _scratch():
    """全进程共享一块 scratch（同一 stream 串行使用，与镜像 moe_native 的 scratch() 同义）。"""
    if _S['scratch'] is not None:
        return _S['scratch']
    g = grouped()[1]
    dev = torch.device('cuda')
    mx = _rows()
    maxt = int(_env('R4_GC_MAXT', '24'))
    y_dtype = torch.float32 if g.manifest.get('contract', '').endswith('-v1') else torch.bfloat16
    sc = {
        # 解码（m <= maxt）
        'a': torch.empty(maxt * H, dtype=torch.uint8, device=dev),
        'sa': torch.empty(maxt, dtype=torch.float32, device=dev),
        'plan_d': torch.zeros(max(int(g.plan_words(maxt, TOPK, NE)), 64), dtype=torch.int32, device=dev),
        'x2': torch.empty(maxt * TOPK * I, dtype=torch.uint8, device=dev),
        's2': torch.empty(maxt * TOPK * (I // 128), dtype=torch.float32, device=dev),
        'y': torch.empty(maxt * TOPK * H, dtype=y_dtype, device=dev),
        # prefill（行段 = mx）
        # R4-8a（评审）：激活量化按"整块"（= max-num-batched-tokens）分配，行段 mx 只管 x2/s2/y。
        # 这样分块 16K、行段 8K：每层冷专家只搬一次、内核分两段复用，暂存/工作区仍是 8K 的大小。
        'a_p': torch.empty(max(mx, int(_env('R4_PF_MAXM', str(mx)))) * H, dtype=torch.uint8, device=dev),
        'sa_p': torch.empty(max(mx, int(_env('R4_PF_MAXM', str(mx)))), dtype=torch.float32, device=dev),
        'plan_p': torch.zeros(max(int(g.plan_words(mx, TOPK, NE, prefill=True)), 64), dtype=torch.int32, device=dev),
        'x2_p': torch.empty(mx * TOPK * I, dtype=torch.uint8, device=dev),
        's2_p': torch.empty(mx * TOPK * (I // 128), dtype=torch.float32, device=dev),
        'y_p': torch.empty(mx * TOPK * H, dtype=y_dtype, device=dev),
        # 计数器（自复位，跨层共享）
        'cnt': torch.zeros(max(int(g.counter_bytes(max(mx, DECODE_MAX_M), H)), 4) // 4,
                           dtype=torch.int32, device=dev),
        'sync': torch.zeros(max(int(g.layer_sync_bytes(maxt, TOPK, NE)), 4) // 4, dtype=torch.int32, device=dev),
        # R6-8：原生路由（route_plan）用的设备缓冲（加载期分配，图内不再 torch.empty）
        'r_ids': torch.zeros(maxt * TOPK, dtype=torch.int32, device=dev),
        'r_w': torch.zeros(maxt * TOPK, dtype=torch.float32, device=dev),
        # 解码路由直方图（自己累加，不依赖 A2 内核里那份）：[64 层][512]，index_add_ 可进图
        'hist_dev': torch.zeros(64, NE, dtype=torch.float32, device=dev),
        'idx_l': torch.zeros(640, dtype=torch.long, device=dev),
        'ones': torch.ones(640, dtype=torch.float32, device=dev),
    }
    _S['scratch'] = sc
    _log('scratch 就绪：prefill 行段 %d（a %.0f MiB + x2 %.0f + y %.0f MiB）'
         % (mx, mx * H / 2 ** 20, mx * TOPK * I / 2 ** 20, mx * TOPK * H * 2 / 2 ** 20))
    return sc


def _out_buf(m):
    """out=None 时的复用输出缓冲（按 m 缓存）：图捕获里不新分配，重放按 m 命中同一个。"""
    b = _S['outb'].get(m)
    if b is None:
        b = torch.empty(m, H, dtype=torch.float32, device='cuda')
        _S['outb'][m] = b
    return b


def _hist_read(stream):
    """读一次解码路由直方图并清零（自己用 index_add_ 在设备上累加的那份）。返回 numpy [64][512]。"""
    sc = _scratch()
    h = _S.get('hist')
    if h is None:
        t = torch.zeros(64, NE, dtype=torch.float32, pin_memory=True)
        h = {'np': t.numpy(), 't': t}
        _S['hist'] = h
    h['t'].copy_(sc['hist_dev'])                        # D2H（pinned）
    sc['hist_dev'].zero_()
    torch.cuda.current_stream().synchronize()
    return h['np'].reshape(-1)


def _gc_stats():
    """A2 的计数快照（主机侧读，无 GPU 同步）。16 项：
    [0] calls(层调用) [1] CPU 冷 µs [2] 空 ticket [3] ack 超时 [4] wait 超时 [5..7] polls/spins/sleeps
    [8] 有用 ticket [9] 见到 ticket [10] 分配数 [11] 冷分配数 [12] swaps [13] 重试
    [14] GPU 自旋等 CPU 的累计周期（R4-7） [15] 标称 SM 时钟 kHz
    [16] hidx<0 的坏行次数（表不一致，应恒为 0） [17] 1 = A2 表按 ticket 代数已开（R4_FLUSH_SYNC=0）
    """
    lib = _lib_gcpu()
    try:
        if not hasattr(_gc_stats, 'ok'):
            lib.exec_gcpu_stats.argtypes = [C.POINTER(C.c_double)]
            lib.exec_gcpu_stats.restype = None
            _gc_stats.ok = True
        out = (C.c_double * 18)()
        lib.exec_gcpu_stats(out)
        return out
    except Exception:
        return None


def _spin_us(cyc, khz):
    """GPU 自旋周期 -> µs（用标称 SM 时钟换算；实际频率随功耗浮动，只作量级诊断）。"""
    if not khz or khz <= 0:
        return 0.0
    return float(cyc) / float(khz) * 1000.0


def track_sel_dev(ema, res, n_hot, K, margin, abs_min=0.0):
    """GPU 上算"每层最优一对 + 全局前 K"，结果打包成一个 [64,4] int32 设备张量（不 D2H、不 host 同步）。

    只返回 packed；packed[:, :3] = (layer, e_in, e_out)，packed[:, 3] = 收益*1000（用于日志，空位 -1）。
    R4-6 子项 1：这里原来最后一行 `int((g >= 0).sum())` 会把整步解码等完（每轮 1 次隐式同步）；
    收益/条数改为在**下一轮**从已经到位的 pinned 结果里数（`track_round` 的 (a) 段）。
    R4-7 子项 2（迟滞）：候选必须同时满足 候选分 >= margin x 牺牲者分 **且** 候选分 - 牺牲者分 >= abs_min
    （绝对差，EMA 计数单位）。只按比例判会让"两边都很小"的波动也被换掉——收敛后每轮还换满 24 对就是这么来的。
    """
    L, E = ema.shape
    top = torch.topk(ema, n_hot, dim=1).indices
    tgt = torch.zeros_like(res)
    tgt.scatter_(1, top, True)
    cand = tgt & (~res)
    vic = res & (~tgt)
    cs = torch.where(cand, ema, torch.full_like(ema, -1.0))
    vs = torch.where(vic, ema, torch.full_like(ema, float('inf')))
    cval, cidx = cs.max(dim=1)
    vval, vidx = vs.min(dim=1)
    gap = cval - vval
    gain = cval - margin * torch.clamp(vval, min=0.0)
    ok = (gain >= 0.0) & (gap >= abs_min) if abs_min > 0 else (gain >= 0.0)
    gain = torch.where(ok, gain, torch.full_like(gain, -1.0))
    k = min(int(K), L)
    g, lidx = torch.topk(gain, k)
    sel_c = cidx[lidx]
    sel_v = vidx[lidx]
    packed = torch.full((64, 4), -1, dtype=torch.int32, device=ema.device)   # 固定 64 行，便于拷进 pinned 缓冲
    packed[:k] = torch.stack([lidx.to(torch.int32), sel_c.to(torch.int32),
                              sel_v.to(torch.int32), (g * 1000).to(torch.int32)], dim=1)
    return packed


def track_select(ema, res, n_hot, K, margin, abs_min=0.0):
    """主机侧版本（离线单测用）：同样的算法，直接返回 [(layer, e_in, e_out), ...]。"""
    packed = track_sel_dev(ema, res, n_hot, K, margin, abs_min)
    p = packed.detach().cpu().numpy()
    out = []
    for row in p:
        if int(row[3]) < 0:
            break
        out.append((int(row[0]), int(row[1]), int(row[2])))
    return out


def _res_h():
    """[64,512] 驻留位图的**主机镜像**（pinned）：exchange 只改这里，flush 时整块一次异步 H2D。"""
    r = _S.get('res_h')
    if r is None:
        p = torch.zeros(64, NE, dtype=torch.bool, pin_memory=True)
        r = {'p': p, 'np': p.numpy()}
        _S['res_h'] = r
    return r


def _res_dev():
    """[64,512] 的驻留位图（设备）：从主机镜像建一次，之后由 flush_tables 的一次拷贝刷新。"""
    d = _S.get('res_dev')
    if d is None:
        d = torch.zeros(64, NE, dtype=torch.bool, device='cuda')
        d.copy_(_res_h()['p'])
        _S['res_dev'] = d
    return d


def _ema_dev():
    d = _S.get('ema')
    if d is None:
        d = torch.zeros(64, NE, dtype=torch.float32, device='cuda')
        _S['ema'] = d
    return d


def _loc_all():
    """[64,512] 的 loc_map：主机镜像是整块 pinned，设备是整块拷贝 —— flush 时一次 H2D 全部层生效。"""
    la = _S.get('loc')
    if la is None:
        p = torch.zeros(64, NE, dtype=torch.int32, pin_memory=True)
        la = {'p': p, 'np': p.numpy(), 'd': torch.zeros(64, NE, dtype=torch.int32, device='cuda')}
        _S['loc'] = la
    return la


# ---------------------------------------------------------------- 表的主机镜像 + pinned 暂存 + 一次异步拷贝
def _flush_sync():
    """1（默认）= 表刷新前同步 1 次服务流；0 = 纯异步（A2 表改按 ticket 代数，见 _gen_api/exec_set_tables_gen）。"""
    return _env('R4_FLUSH_SYNC', '1') == '1'


def _gen_api(lib):
    """R4-7 子项 3：A2 表"按 ticket 代数"的三个接口（ctypes 原型只声明一次）。"""
    if _S.get('gen_api_ok'):
        return lib
    lib.exec_gcpu_gen_init.argtypes = [C.c_int]
    lib.exec_gcpu_gen_init.restype = C.c_int
    lib.exec_set_tables_gen.argtypes = [C.c_int, C.c_int, C.POINTER(C.c_int), C.POINTER(C.c_int), V]
    lib.exec_set_tables_gen.restype = C.c_int
    lib.exec_gcpu_gen.argtypes = [C.c_int, V]
    lib.exec_gcpu_gen.restype = C.c_int
    _S['gen_api_ok'] = True
    return lib


def _sync_tab():
    """1 = 退回"每写一条表项就一次可分页 H2D（等整个流）"的同步版：只用于 R4-6 的对照与兜底。"""
    return _env('R4_SYNC_TABLES', '0') == '1'


def _tab_pool(nmax=None):
    """设备上把 64 层的三张表（dec / pre0 / pre1）合成**一块**：一轮脏条目只做 1 次 index_copy_。

    每层每张表的基址 = 池子里一段连续切片的 data_ptr（图捕获的就是这些地址，所以池子只在装载期分配）。
    """
    p = _S.get('tabpool')
    if p is None:
        n = int(nmax or NE)
        p = {'n': n, 't': torch.zeros(64 * 4 * n, 128, dtype=torch.uint8, device='cuda')}
        _S['tabpool'] = p
        _log('表池就绪：64 层 x 4 张 x %d 条 x 128 B = %.1f MiB（一轮 1 次 index_copy_）'
             % (n, p['t'].numel() / 2 ** 20))
    return p


def _tab_slice(p, l, k):
    n = p['n']
    o = (l * 4 + k) * n
    return p['t'][o:o + n]


def _ptr_offsets():
    """ExpertSrc 里四个指针（gu_codes / gu_scales / dn_codes / dn_scales）的字节偏移：用探针值反推，不硬编码。"""
    o = _S.get('poff')
    if o is not None:
        return o
    M, g = grouped()
    tab = (M.ExpertSrc * 1)()
    probes = (0xA1B1C1D1E1F10101, 0xA2B2C2D2E2F20202, 0xA3B3C3D3E3F30303, 0xA4B4C4D4E4F40404)
    tab[0].gate_up.codes = probes[0]
    tab[0].gate_up.scales = probes[1]
    tab[0].down.codes = probes[2]
    tab[0].down.scales = probes[3]
    raw = bytes(tab)
    if len(raw) != 128:
        raise RuntimeError('ExpertSrc 不是 128 字节（%d）' % len(raw))
    off = []
    for p in probes:
        b = p.to_bytes(8, 'little')
        i = raw.find(b)
        if i < 0 or raw.find(b, i + 1) >= 0:
            raise RuntimeError('ExpertSrc 指针偏移探测失败（probe=0x%x，前 64 字节 %r）' % (p, raw[:64]))
        off.append(i)
    if len(set(off)) != 4 or any(o % 8 for o in off):
        raise RuntimeError('ExpertSrc 指针偏移不符合预期：%r' % (off,))
    _S['poff'] = tuple(off)
    _log('ExpertSrc 指针偏移 = %r（128 B 条目）' % (_S['poff'],))
    return _S['poff']


def _tabstg():
    """脏表项的 pinned 暂存（双缓冲 + event）：一轮攒完后 1 次 H2D + 1 个 kernel 写进各层表。"""
    st = _S.get('tstg')
    if st is None:
        cap = 1024
        hp = torch.zeros(2 * cap, 128, dtype=torch.uint8, pin_memory=True)
        ip = torch.zeros(2 * cap, dtype=torch.int64, pin_memory=True)
        st = {'cap': cap, 'hp': hp, 'hpn': hp.numpy(), 'ip': ip, 'ipn': ip.numpy(),
              'hd': torch.zeros(2 * cap, 128, dtype=torch.uint8, device='cuda'),
              'id': torch.zeros(2 * cap, dtype=torch.int64, device='cuda'),
              'cs': torch.cuda.Stream(), 'ev': [torch.cuda.Event() for _ in range(2)],
              'cur': 0, 'used': [False, False], 'n': 0, 'layers': [], 'dseen': {}, 'row_of': {}}
        _S['tstg'] = st
    return st


def _stg_begin():
    """一轮开始：选当前缓冲（双缓冲），必要时**只等这一段 pinned 的上一次 H2D**，不等整个服务流。"""
    st = _tabstg()
    b, cap = st['cur'], st['cap']
    lo, hi = b * cap, (b + 1) * cap
    st['hpv'], st['ipv'] = st['hp'][lo:hi], st['ip'][lo:hi]
    st['hdv'], st['idv'] = st['hd'][lo:hi], st['id'][lo:hi]
    st['hpnv'], st['ipnv'] = st['hpn'][lo:hi], st['ipn'][lo:hi]
    if st['used'][b]:
        st['ev'][b].synchronize()
    st['n'] = 0
    st['layers'] = []
    st['dseen'] = {}
    st['row_of'] = {}
    return st


def _flush_mode():
    """R5-2：`defer` = 交换只发拷贝、记 event，**不等整条流**；表在后续步边界（E_k 完成且 A2 无在途票据）一次性生效。
    `sync` = R4-6c 的现状（每轮 current_stream().synchronize() 一次）。默认 sync，评审验证后再定。"""
    m = _env('R4_FLUSH_MODE', 'sync')
    return 'defer' if m == 'defer' else 'sync'


def _fpend():
    q = _S.get('fpend')
    if q is None:
        q = _S['fpend'] = []
    return q


def _gc_inflight():
    """A2 在途票据层数（0 = 没有票据在途；主机可见的 pinned 邮箱，不碰 GPU、不阻塞）。"""
    try:
        lib = _lib_gcpu()
        if not _S.get('inflight_ok'):
            lib.exec_gcpu_inflight.argtypes = [C.POINTER(C.c_int)]
            lib.exec_gcpu_inflight.restype = C.c_int
            _S['inflight_ok'] = True
        return int(lib.exec_gcpu_inflight(None))
    except Exception:                       # noqa: BLE001  旧库没有这个接口 -> 当作"不安全"，一直等
        return -1


def _flush_defer(stream):
    """R5-2 defer：只把本轮的条目快照进队列并记 event（拷贝已在服务流上排好，不额外同步）。

    真正写设备表 / loc / 驻留位图 / A2 主机表在 `_apply_pending()` 里，条件两个：
      (a) 本轮所有交换拷贝的那条流已经越过 event（`Event.query()`，不阻塞）；
      (b) A2 没有在途票据（否则 CPU 冷线程可能正用旧表算，设备表与 A2 主机表必须**同时**切换）。
    """
    t0 = time.perf_counter()
    st = _S.get('tstg')
    nrow = 0
    if st is not None and st['layers']:
        n, b = st['n'], st['cur']
        nrow = n
        item = {'n': n, 'layers': list(st['layers']),
                'rows': st['hpv'][:n].clone(), 'ids': st['ipv'][:n].clone(),
                'ev': torch.cuda.Event(), 'step': _S.get('calls', 0),
                'dev': torch.empty(n, 128, dtype=torch.uint8, device='cuda'),
                'ids_dev': torch.empty(n, dtype=torch.int64, device='cuda'),
                'done': False}
        item['ev'].record(torch.cuda.current_stream())
        _fpend().append(item)
        st['used'][b] = False                     # 快照已复制出来，这块 pinned 可以马上复用
        st['n'] = 0
        st['layers'] = []
        st['dseen'] = {}
        st['row_of'] = {}
        st['cur'] = 1 - b
    return (time.perf_counter() - t0) * 1e6, nrow


# ---------------------------------------------------------------- R5-6：A2 邮箱时间线（只测不改）
def _mb_trace_on():
    return _env('R4_MB_TRACE', '0') == '1'


def mb_trace_enable():
    """装载期调一次：打开设备侧开关（R4_MB_TRACE=1 时）。失败只打日志。"""
    if not _mb_trace_on():
        return False
    try:
        lib = _lib_gcpu()
        lib.exec_mb_trace.argtypes = [C.c_int]
        lib.exec_mb_trace.restype = C.c_int
        rc = lib.exec_mb_trace(1)
        _log('邮箱时间线：已打开（exec_mb_trace(1) = %d）' % rc)
        return rc == 0
    except Exception as e:                        # noqa: BLE001
        _log('!!! 邮箱时间线打不开（%r）' % (e,))
        return False


def mb_trace_tick():
    """步边界调：每 R4_MB_TRACE_N 步把 64 层的邮箱时间戳追加到 jsonl（不进图、不同步）。"""
    if not _mb_trace_on():
        return
    S = _S
    n = S.get('mbt', 0) + 1
    S['mbt'] = n
    every = max(1, int(_env('R4_MB_TRACE_N', '100')))
    if n % every:
        return
    try:
        lib = _lib_gcpu()
        lib.exec_mb_trace_row.argtypes = [C.c_int, C.c_longlong, C.c_char_p, C.c_int]
        lib.exec_mb_trace_row.restype = C.c_int
        path = _env('R4_MB_TRACE_PATH', '/cache/m1/mb_trace.jsonl')
        buf = C.create_string_buffer(512)
        rows = []
        for l in S['order']:
            if lib.exec_mb_trace_row(int(l), int(S.get('calls', 0)), buf, 512) == 0:
                rows.append(buf.value.decode())
        if rows:
            with open(path, 'a') as f:
                f.write('\n'.join(rows) + '\n')
    except Exception as e:                        # noqa: BLE001
        _log('!!! 邮箱时间线落盘失败（%r）→ 关闭' % (e,))
        os.environ['PAITON_FN_R4_MB_TRACE'] = '0'


# ---------------------------------------------------------------- R5-10：解码时丢掉"最冷的最小权重分配"
def drop_cold_lowest(iv, wv, slot_d, n, renorm=True):
    """对每个 token 的 top-k：**只在有冷分配时**丢掉其中权重最小的 n 个（冷 = slot_d[e] < 0）。

    纯张量运算、无同步、可进图。返回 (iv_mail, wv_new, dropped, n_dropped)：
      * iv_mail：给 A2 邮箱用的 ids（被丢的位置写 **-1**）—— `k_gc_count` 与 `gcpu_process` 都会跳过负数，
        所以这些分配**真的不进 CPU 冷路径**（ticket 里的 ncold 会下降）；
      * wv_new：被丢的权重置 0，可选按 token 重新归一；
      * dropped：bool [T,k]；n_dropped：本步一共丢了几个（int，设备张量）。
    `slot_d` 是 A2 的槽表（>=0 热，<0 冷）。
    """
    if int(_env('R4_DROP_MIN_RANK', '0') or 0) > 0:
        # R6-40：名次门槛只在融合内核（r4_pre_fuse）里实现；走到这条旧路径说明融合没生效，不能悄悄换规则
        raise RuntimeError('R4_DROP_MIN_RANK 已设置，但前段融合内核不可用（R4_FUSE_PRE=1 且 libgcpu >= r619 才行）')
    if n <= 0:
        return iv, wv, None, None
    cold = slot_d[iv] < 0                                   # [T,k]
    inf = torch.full_like(wv, float('inf'))
    wm = torch.where(cold, wv, inf)                          # 热分配不参与"最小"竞争
    idx = wm.topk(min(n, iv.shape[-1]), dim=-1, largest=False).indices   # 每个 token 的 n 个最小冷权重
    drop = torch.zeros_like(cold).scatter_(-1, idx, True) & cold
    iv_mail = iv.masked_fill(drop, -1)
    wv_new = wv.masked_fill(drop, 0.0)
    if renorm:
        wv_new = wv_new / wv_new.sum(-1, keepdim=True).clamp_min(1e-12)
    return iv_mail, wv_new, drop, drop.sum()


def _drop_n():
    try:
        return max(0, int(_env('R4_DROP_COLD_N', '0')))
    except ValueError:
        return 0


# ---------------------------------------------------------------- R5-8：真实路由录制（R4_ROUTE_TRACE=1）
def _route_trace_on():
    return _env('R4_ROUTE_TRACE', '0') == '1'


def _rt_buf():
    """设备上的环形缓冲：每层 CAP 步 × TMAX*10 个 (专家, 权重)。纯设备操作，图内安全。"""
    rt = _S.get('rt')
    if rt is None:
        cap = int(_env('R4_ROUTE_CAP', '4096'))
        tmax = int(_env('R4_ROUTE_TMAX', '24'))
        nL = 64
        dev = torch.device('cuda')
        rt = _S['rt'] = {
            'ids': torch.zeros(nL, cap, tmax * 10, dtype=torch.int16, device=dev),
            'w': torch.zeros(nL, cap, tmax * 10, dtype=torch.float16, device=dev),
            'rowi': torch.zeros(1, tmax * 10, dtype=torch.int16, device=dev),
            'roww': torch.zeros(1, tmax * 10, dtype=torch.float16, device=dev),
            'n': torch.zeros(nL, dtype=torch.long, device=dev),      # R5-8 修：**每层**一个计数器
            'cap': cap, 'tmax': tmax, 'dumped': 0}
        _log('路由录制：环形缓冲 %d 层 × %d 步 × %d 分配（%.0f MiB）'
             % (nL, cap, tmax * 10, 2 * nL * cap * tmax * 10 * 3 / 2 ** 20))
    return rt


def rt_record(l, iv, wv, T):
    """在解码步里记一层：专家 id 与权重（设备侧 index_copy_，无同步、可进图）。

    R5-8 修（r58a）：`index_copy_` 要求**源与目标的切片形状完全相同**。缓冲区一行是 `tmax*10` 宽，
    而这一步只有 `T*10` 个分配 —— 直接传 [1, T*10] 会在 PIECEWISE 捕获的第 1 个尺寸就抛
    "Source/destination tensor must have same slice shapes."。改成：先写进一条满宽的暂存行（其余清零），
    再整行 index_copy_。
    """
    rt = _rt_buf()
    idx = torch.remainder(rt['n'][l], rt['cap']).reshape(1)
    W = rt['tmax'] * 10
    m = min(T * 10, W)
    ri, rw = rt['rowi'], rt['roww']
    ri.zero_()
    rw.zero_()
    ri[0, :m].copy_(iv.reshape(-1)[:m].to(torch.int16))
    rw[0, :m].copy_(wv.reshape(-1)[:m].to(torch.float16))
    rt['ids'][l].index_copy_(0, idx, ri)
    rt['w'][l].index_copy_(0, idx, rw)
    rt['n'][l].add_(1)                                       # 只推进本层的计数器


def rt_dump():
    """步边界调用（每 R4_ROUTE_DUMP_N 步一次）：同步一次、落 npz。"""
    rt = _S.get('rt')
    if rt is None:
        return
    every = max(1, int(_env('R4_ROUTE_DUMP_N', '200')))
    n_now = int(rt['n'][:48].max().item())              # 只读一个标量（会等一次，边界上可接受）
    if n_now - rt['dumped'] < every:
        return
    torch.cuda.synchronize()
    n = int(rt['n'][:48].min().item())                  # 所有层都写过的步数（对齐）
    k = min(n, rt['cap'])
    ids = rt['ids'][:, :k].cpu().numpy()
    w = rt['w'][:, :k].cpu().numpy()
    path = _env('R4_ROUTE_PATH', '/cache/m1/route_trace_%d.npz' % n)
    try:
        np.savez_compressed(path, ids=ids, w=w,
                            meta=json.dumps({'steps': k, 'layers': int(ids.shape[0]),
                                             'orders': _S.get('order', []),
                                             'hot': [_S['layers'][l].n_hot for l in _S.get('order', [])
                                                     if l in _S['layers']],
                                             'time': time.strftime('%Y-%m-%dT%H:%M:%S')}))
        _log('路由录制：已落盘 %s（%d 步 × %d 层）' % (path, k, ids.shape[0]))
    except Exception as e:                              # noqa: BLE001
        _log('!!! 路由录制落盘失败（%r）' % (e,))
    rt['dumped'] = n


# ---------------------------------------------------------------- R5-8：prefill 播种 + 每请求重置 + 预算受限在线更新
def _seed_on():
    return _env('R4_SEED', '0') == '1'


def _seed_state():
    s = _S.get('seed')
    if s is None:
        s = _S['seed'] = {'pref': None, 'active': False, 'target': {}, 'steps': 0, 'swaps': 0}
    return s


def seed_prefill_acc(l, ids):
    """prefill 步：把该层这一步的 (token, expert) 记进 prefill 直方图（设备侧，图内安全）。"""
    if not _seed_on():
        return
    s = _seed_state()
    sc = _scratch()
    if s['pref'] is None:
        s['pref'] = torch.zeros(64, NE, dtype=torch.float32, device='cuda')
    n = ids.numel()
    if n > sc['idx_l'].numel():
        n = sc['idx_l'].numel()
    sc['idx_l'][:n].copy_(ids.reshape(-1)[:n])
    s['pref'][l].index_add_(0, sc['idx_l'][:n], sc['ones'][:n])


def seed_begin():
    """新请求开始（步边界）：按 prefill 直方图 + 静态频次，给每层算一个目标热集。"""
    if not _seed_on():
        return
    s = _seed_state()
    if s['pref'] is None or float(s['pref'].sum()) <= 0:
        return
    try:
        P = s['pref'].cpu().numpy()
    except Exception:                             # noqa: BLE001
        return
    s['pref'].zero_()
    tgt = {}
    for l in _S['order']:
        fx = _S['layers'][l]
        n = fx.n_hot
        sc = P[l] * 4.0                          # prefill 计数加权（静态频次作为底）
        for i in fx.hot_local:                   # 已在热池里的保持一点惯性
            sc[fx.local_ids[i]] += 0.5
        top = np.argsort(-sc)[:n]
        tgt[l] = set(int(e) for e in top)
    s['target'] = tgt
    s['active'] = True
    s['steps'] = 0
    s['swaps'] = 0
    _log('播种：新请求，%d 层已有目标热集（每层 %d 个）' % (len(tgt), _S['layers'][_S['order'][0]].n_hot))


def seed_tick(budget=None):
    """步边界：把各层热集往目标推进，每步最多 budget 次交换（默认 R4_SEED_SWAPS=24）。"""
    if not _seed_on():
        return 0
    s = _seed_state()
    if not s['active']:
        return 0
    b = int(_env('R4_SEED_SWAPS', '24')) if budget is None else int(budget)
    s['steps'] += 1
    stream = torch.cuda.current_stream().cuda_stream
    done = 0
    for l in list(s['target'].keys()):
        fx = _S['layers'][l]
        want = s['target'][l]
        have = set(int(e) for e in np.flatnonzero(fx.hot_mask))
        need = want - have
        spare = have - want
        if not need:
            s['target'].pop(l, None)
            continue
        for e_in, e_out in zip(sorted(need), sorted(spare)):
            if done >= b:
                break
            if e_in not in fx.cold_row_of or e_out not in fx.hot_slot:
                continue
            fx.exchange(e_in, fx.hot_slot[e_out], e_out, fx.cold_row_of[e_in], stream)
            done += 1
        if done >= b:
            break
    if done:
        flush_tables(stream)
        s['swaps'] += done
    if not s['target']:
        s['active'] = False
        _log('播种完成：共 %d 次交换、%d 步' % (s['swaps'], s['steps']))
    return done


# ---------------------------------------------------------------- R6-0：运行期文件开关（不重启服务切换）
def _file_int(path, lo=0, hi=10**9, default=None):
    """读一个只含整数的运行期开关文件；不存在/读失败返回 default。"""
    try:
        with open(path) as f:
            return max(lo, min(hi, int((f.read() or '').strip().split()[0])))
    except Exception:                                    # noqa: BLE001
        return default


def _drop_file_path():
    return _env('R4_DROP_FILE', '/cache/m1/r4_drop.on')


def drop_n_now():
    """R6-0 b：优先用运行期文件开关（R4_DROP_FILE 里的整数），否则用 env R4_DROP_COLD_N。"""
    if _env('R4_DROP_FILE_ON', '1') == '1':
        v = _file_int(_drop_file_path(), 0, 10, None)
        if v is not None:
            return v
    return _drop_n()


def _memdump_path():
    return _env('R4_MEMDUMP_FILE', '/cache/m1/r4_memdump.on')


def memdump_tick():
    """R6-0 d：文件开关触发一次 cuda memory_snapshot，按分配栈归并写表。"""
    path = _memdump_path()
    if not os.path.exists(path):
        return
    try:
        os.unlink(path)                                  # 先删，避免重复 dump
    except OSError:
        pass
    try:
        # R6-5 v2：优先用 _snapshot()（返回 {"segments": [...]} 的完整结构），退回 memory_snapshot()
        fn = getattr(getattr(torch.cuda, 'memory', None), '_snapshot', None) or torch.cuda.memory_snapshot
        snap = fn()
    except Exception as e:                               # noqa: BLE001
        _log('!!! memory_snapshot 失败（%r）' % (e,))
        return
    segs = snap.get('segments') if isinstance(snap, dict) else snap
    agg = {}
    tot = 0
    states = {}
    sample = None

    def _frame_tuple(fr):
        """把 frame 归一成 (filename, line, name)：dict / 序列 / namedtuple 三种形态都吃。"""
        if isinstance(fr, dict):
            return (str(fr.get('filename') or ''), fr.get('line'), str(fr.get('name') or ''))
        try:
            return (str(fr[0]), fr[1] if len(fr) > 1 else None, str(fr[2]) if len(fr) > 2 else '')
        except Exception:                                # noqa: BLE001
            return (str(fr), None, '')

    for seg in (segs or []):
        seg_type = str((seg.get('segment_type') if isinstance(seg, dict) else '') or '?')
        for blk in (seg.get('blocks') or []):
            st = str(blk.get('state') or '?')
            states[st] = states.get(st, 0) + 1
            if st not in ('active_allocated', 'active_pending_free'):
                if st == 'active_allocated':
                    pass
            size = int(blk.get('size', 0) or 0)
            frames = blk.get('frames') or []
            if sample is None and frames:
                sample = repr(frames[:2])[:300]           # 把真实形态记下来，下次不用猜
            if st not in ('active_allocated',):
                continue
            tot += size
            key = None
            for fr in frames:
                fn2, ln, nm = _frame_tuple(fr)
                cand = (fn2 + ':' + str(ln)) if fn2 else (nm or '')
                if cand:
                    key = cand[-120:]
                    break
            if key is None:
                # frames 缺失/为空（或全是无名 C++ 帧）：按 state+segment_type 分桶，至少给出可用分组
                key = 'no-frames[%s/%s]' % (st, seg_type)
            agg[key] = agg.get(key, 0) + size
    rows = sorted(agg.items(), key=lambda kv: -kv[1])
    out = _env('R4_MEMDUMP_OUT', '/cache/m1/r4_memdump.json')
    try:
        json.dump({'total_mib': tot / 2 ** 20, 'states': states, 'sample_frame': sample,
                   'rows': [{'where': k, 'mib': round(v / 2 ** 20, 1)} for k, v in rows]},
                  open(out, 'w'), ensure_ascii=False, indent=1)
        _log('显存拆账：active %.1f MiB，%d 项 → %s' % (tot / 2 ** 20, len(rows), out))
        for k, v in rows[:12]:
            _log('    %8.1f MiB  %s' % (v / 2 ** 20, k))
    except Exception as e:                               # noqa: BLE001
        _log('!!! 显存拆账写盘失败（%r）' % (e,))


# ---------------------------------------------------------------- R6-0 c：prefill 逐层时间线（hipEvent）
def _pf_tl_on():
    return _env('R4_PF_TL', '0') == '1'


def pf_tl_begin(l):
    """返回 (ev_compute, ev_copy) 或 None（关闭时零开销）。"""
    if not _pf_tl_on():
        return None
    try:
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        return (e0, e1)
    except Exception:                                    # noqa: BLE001
        return None


def pf_tl_end(l, tup, stage_ms=None):
    if tup is None:
        return
    try:
        e0, e1 = tup
        e1.record()
        _S.setdefault('pftl', []).append((int(l), e0, e1, stage_ms))
    except Exception:                                    # noqa: BLE001
        pass


def pf_tl_dump():
    """步边界落盘：每层 compute 耗时 + （若有）staging 耗时。"""
    rows = _S.get('pftl') or []
    if not rows:
        return
    _S['pftl'] = []
    try:
        torch.cuda.synchronize()
        out = _env('R4_PF_TL_OUT', '/cache/m1/r4_pf_tl.jsonl')
        with open(out, 'a') as f:
            for l, e0, e1, st in rows:
                f.write(json.dumps({'layer': l, 'compute_ms': round(e0.elapsed_time(e1), 3),
                                    'stage_ms': None if st is None else round(st, 3)}) + '\n')
        _log('prefill 时间线：%d 层 → %s' % (len(rows), out))
    except Exception as e:                               # noqa: BLE001
        _log('!!! prefill 时间线落盘失败（%r）' % (e,))


def _apply_pending():
    """步边界调用：把"拷贝已完成 + A2 无在途票据"的轮次一次性生效。返回生效了几轮。"""
    q = _fpend()
    if not q:
        return 0
    applied = 0
    cur = torch.cuda.current_stream()
    while q:
        it = q[0]
        if not it['ev'].query():                  # (a) 拷贝还没完 -> 下一界步再看
            break
        if _gc_inflight() != 0:                   # (b) 有票据在途 -> 不能改表（设备表与 A2 表要同时切）
            break
        pool = _tab_pool()['t']
        n = it['n']
        it['dev'].copy_(it['rows'], non_blocking=True)
        it['ids_dev'].copy_(it['ids'], non_blocking=True)
        pool.index_copy_(0, it['ids_dev'], it['dev'])
        la = _loc_all()
        la['d'].copy_(la['p'], non_blocking=True)
        _res_dev().copy_(_res_h()['p'], non_blocking=True)
        lib = _lib_gcpu()
        for l in it['layers']:
            fx = _S['layers'][l]
            lib.exec_set_tables(l, fx._slot_h_p, fx._hidx_p, C.c_void_p(cur.cuda_stream))
        q.pop(0)
        applied += 1
        _S['fdelay'] = _S.get('calls', 0) - it['step']
        _S['fapplied'] = _S.get('fapplied', 0) + 1
    return applied


def flush_tables(stream):
    """把本轮攒下的脏条目写进设备表：1 次 non_blocking H2D + 1 个 index_copy_ + loc/驻留位图各 1 次整块拷贝。

    返回 (主机耗时 µs, 条目数)。R4_SYNC_TABLES=1 时走旧的逐层同步路径（对照）。
    """
    t0 = time.perf_counter()
    if _flush_mode() == 'defer' and not _sync_tab():
        return _flush_defer(stream)
    if _sync_tab():
        for l in _S['order']:
            _S['layers'][l].sync_tables(stream)
        return (time.perf_counter() - t0) * 1e6, -1
    st = _S.get('tstg')
    nrow = 0
    if st is not None and st['layers']:
        if _flush_sync():
            # R4-6c（评审）：每轮只同步 1 次（等在途的交换都落地，再一起改 loc/A2/表）。
            # 纯异步版在 r6a–r6g 里出现每请求 54/108 ms/步的双峰；同步版（R4_SYNC_TABLES=1）无双峰。
            torch.cuda.current_stream().synchronize()
        n, b = st['n'], st['cur']
        nrow = n
        ev = st['ev'][b]
        with torch.cuda.stream(st['cs']):                    # pinned -> 设备暂存（一次，不排服务流的队）
            st['hdv'][:n].copy_(st['hpv'][:n], non_blocking=True)
            st['idv'][:n].copy_(st['ipv'][:n], non_blocking=True)
        ev.record(st['cs'])
        st['used'][b] = True
        torch.cuda.current_stream().wait_event(ev)
        _tab_pool()['t'].index_copy_(0, st['idv'][:n], st['hdv'][:n])   # 一个小 kernel 写进各层表
        la = _loc_all()
        la['d'].copy_(la['p'], non_blocking=True)                        # loc_map 整块（服务流，128 KiB）
        _res_dev().copy_(_res_h()['p'], non_blocking=True)               # 驻留位图整块
        lib = _lib_gcpu()
        if _flush_sync():
            # 同步版：同步已经把所有在途 ticket 等完了，A2 主机镜像可以立即生效（然后 H2D 设备表）。
            for l in st['layers']:
                fx = _S['layers'][l]
                lib.exec_set_tables(l, fx._slot_h_p, fx._hidx_p, C.c_void_p(stream))
        else:
            # R4-7 子项 3（无同步的正确顺序）：A2 主机表不再"立即"生效，而是写进下一代（4 代轮转），
            # 每张 ticket 由 k_gc_post 带上"这一步用第几代"，CPU 冷线程按票据自己的代读表 ——
            # 主机跑得再前面，也只会改到别的代，不会改到还在途那张票据正在用的代。
            _gen_api(lib)
            if not _S.get('gen_ready'):
                rc = lib.exec_gcpu_gen_init(1)
                if rc:
                    raise RuntimeError('exec_gcpu_gen_init = %d（A2 四代主机表分配失败）' % rc)
                _S['gen_ready'] = True
                _S['a2_gen'] = 0
                _log('A2 表改成"按 ticket 代数"（4 代轮转）：主机镜像不再立即生效，R4_FLUSH_SYNC=0 才走这条')
            g = (_S.get('a2_gen', 0) + 1) & 3
            for l in st['layers']:
                fx = _S['layers'][l]
                rc = lib.exec_set_tables_gen(l, g, fx._slot_h_p, fx._hidx_p, C.c_void_p(stream))
                if rc:
                    raise RuntimeError('exec_set_tables_gen(l=%d, g=%d) = %d' % (l, g, rc))
            rc = lib.exec_gcpu_gen(g, C.c_void_p(stream))
            if rc:
                raise RuntimeError('exec_gcpu_gen(%d) = %d' % (g, rc))
            _S['a2_gen'] = g
        st['n'] = 0
        st['layers'] = []
        st['dseen'] = {}
        st['row_of'] = {}
        st['cur'] = 1 - b
    if _S.get('has_own_tab'):                                # 自备表的兜底层（本工程不会走到）
        for l in _S['order']:
            fx = _S['layers'][l]
            if not fx.tab_async and fx.dirty:
                fx.sync_tables(stream)
    return (time.perf_counter() - t0) * 1e6, nrow


def _step_tick(tus=0.0, burst=False):
    """R4-7 子项 1：每步时间分解（步边界钩子之间），每 100 步打印一次均值。

    计入：步墙钟（相邻两次步边界的 perf_counter 差）、跟踪轮主机耗时、A2 的 CPU 冷耗时/层、
    GPU 自旋等 CPU 的累计（mailbox 里的 clock64 累加器，图内安全）。窗口只有主机读计数，无 GPU 同步。
    """
    S = _S
    now = time.perf_counter()
    w = S.get('sw')
    if w is None:
        w = S['sw'] = {'n': 0, 't0': now, 'st': _gc_stats(), 'wall': [], 'track': [],
                       'cpu_us': 0.0, 'calls': 0.0, 'spin': 0.0, 'clk': 0.0,
                       'burst_steps': 0, 'retry': 0.0, 'tout': 0.0}
        S.setdefault('hit_win', [])
        return
    w['wall'].append(now - w['t0'])
    w['t0'] = now
    st = _gc_stats()
    if st is not None:
        if w['st'] is not None:
            w['cpu_us'] += st[1] - w['st'][1]
            w['calls'] += st[0] - w['st'][0]
            w['spin'] += st[14] - w['st'][14]
            w['retry'] += st[13] - w['st'][13]
            w['tout'] += (st[3] - w['st'][3]) + (st[4] - w['st'][4])
            # R4-7 子项 2：命中窗口（每步的 分配数/冷分配数，滑到 100 步）——只用已有的 A2 计数，无新增同步
            da, dc = st[10] - w['st'][10], st[11] - w['st'][11]
            hw = S.setdefault('hit_win', [])
            hw.append((da, dc))
            lim = int(_env('R4_HIT_WIN', '100'))
            if len(hw) > lim:
                del hw[:len(hw) - lim]
        w['clk'] = st[15]
        w['st'] = st
    if tus:
        w['track'].append(tus)
    if burst:
        w['burst_steps'] += 1
    w['n'] += 1
    if w['n'] % int(_env('R4_STEP_LOG_EVERY', '100')) == 0:
        wall = w['wall']
        mean_ms = sum(wall) / len(wall) * 1e3
        srt = sorted(wall)
        p50 = srt[len(srt) // 2] * 1e3
        n = max(len(wall), 1)
        tc = sum(w['track']) / len(w['track']) if w['track'] else 0.0
        per_call_cpu = w['cpu_us'] / w['calls'] if w['calls'] > 0 else 0.0
        spin_us = _spin_us(w['spin'], w['clk'])
        spin_per_call = spin_us / w['calls'] if w['calls'] > 0 else 0.0
        _log('每步分解（近 %d 步）：待生效轮数 %d、上次生效延迟 %d 步（累计生效 %d）；'
             '步墙钟 均值 %.2f ms / p50 %.2f / 最大 %.2f（%.1f 步/秒）；'
             '跟踪轮主机 %.0f µs/轮（%d 轮）；A2 CPU 冷 %.0f µs/层（%.0f 次/步）；'
             'GPU 自旋等 CPU 累计 %.1f ms（%.0f µs/层，占步时间 %.0f%%；重试 %d、超时 %d）；'
             '其中爆发步 %d'
             % (n, len(_S.get('fpend') or []), _S.get('fdelay', 0), _S.get('fapplied', 0),
                mean_ms, p50, srt[-1] * 1e3, 1000.0 / max(mean_ms, 1e-6), tc, len(w['track']),
                per_call_cpu, w['calls'] / n, spin_us / 1e3, spin_per_call,
                100.0 * (spin_us / 1e3) / max(mean_ms * n, 1e-6), int(w['retry']), int(w['tout']),
                w['burst_steps']))
        w.update({'n': 0, 'wall': [], 'track': [], 'cpu_us': 0.0, 'calls': 0.0, 'spin': 0.0,
                  'burst_steps': 0, 'retry': 0.0, 'tout': 0.0})
        w['st'] = _gc_stats()


def _tb_add(a, b, c, rows):
    """R4-6 子项 3：一轮跟踪的主机耗时三段（秒）累加，每 R4_TBRK_EVERY 轮打印一次均值。

    (a) 消费上一轮结果 + 发起交换；(b) 表打包与拷贝（pinned 打包 + 一次异步 H2D + 一个 index_copy_）；
    (c) 打分 + 一次小 D2H 的发起。三段之和 ≈ 一轮 track_round 的主机墙钟。
    """
    k = _S.get('tbk')
    if k is None:
        k = {'a': [], 'b': [], 'c': [], 'rows': []}
        _S['tbk'] = k
    k['a'].append(a * 1e6)
    k['b'].append(b * 1e6)
    k['c'].append(c * 1e6)
    k['rows'].append(rows)
    every = int(_env('R4_TBRK_EVERY', '25'))
    n = len(k['a'])
    if every > 0 and n % every == 0:
        w = min(n, every)

        def m(key):
            return sum(k[key][-w:]) / w
        _log('主机耗时分解（近 %d 轮均值，共 %d 轮）：(a) 消费+交换发起 %.0f µs，'
             '(b) 表打包+拷贝 %.0f µs（%d 条/轮），(c) 打分+D2H 发起 %.0f µs，合计 %.0f µs'
             % (w, n, m('a'), m('b'), int(round(m('rows'))), m('c'), m('a') + m('b') + m('c')))


def track_policy(hit):
    """R4-7 子项 2：自适应 K / 间隔。命中 >= R4_TRACK_HIT_HI 时用 (K_LO, EVERY_LO)（收敛后少换），否则用 (K, EVERY)。"""
    hi = float(_env('R4_TRACK_HIT_HI', '0.94'))
    if hit is not None and hit >= hi:
        return max(1, int(_env('R4_TRACK_K_LO', '4'))), max(1, int(_env('R4_TRACK_EVERY_LO', '16')))
    return max(1, int(_env('R4_TRACK_K', '24'))), max(1, int(_env('R4_TRACK_EVERY', '4')))


def _hit_from(win, default=None):
    """近 N 步的命中率 = 1 - 冷分配/总分配。win 里是每步的 (分配数, 冷分配数)。空窗口返回 default。"""
    a = sum(x[0] for x in win)
    c = sum(x[1] for x in win)
    if a <= 0:
        return default
    return 1.0 - c / a


def _sel_buf():
    b = _S.get('sel')
    if b is None:
        t = [torch.zeros(64, 4, dtype=torch.int32, pin_memory=True) for _ in range(2)]
        b = {'t': t, 'ev': [torch.cuda.Event() for _ in range(2)], 'cur': 0, 'pend': False}
        _S['sel'] = b
    return b


def track_round(K=24, margin=1.15, decay=0.85, abs_min=0.0):
    """一轮"持续跟踪"：GPU 打分选择（异步 D2H，边界不 sync）+ 消费上一轮已经到位的结果去交换。

    返回 (本轮交换对数, 主机决策 µs, 上一轮 good 条数, 上一轮最大收益)。最后两项都是**从已到位的 pinned
    结果里数**的（子项 1 起 `track_sel_dev` 不再做 `int((g >= 0).sum())` 那种隐式同步）。
    """
    t0 = time.perf_counter()
    S = _S
    b = _sel_buf()
    stream = torch.cuda.current_stream().cuda_stream
    n = 0
    ngood = 0
    gain = 0.0
    t_a = time.perf_counter()
    _stg_begin()                                    # 本轮的表暂存缓冲（双缓冲，只等上一轮那次拷贝）
    # (a) 消费上一轮的结果（若已到位）
    if b['pend'] and b['ev'][b['cur']].query():
        p = b['t'][b['cur']].numpy()
        for row in p:
            if int(row[3]) < 0:
                break
            ngood += 1
            gain = max(gain, float(row[3]) / 1000.0)
            l, e_in, e_out = int(row[0]), int(row[1]), int(row[2])
            fx = S['layers'].get(l)
            if fx is None or e_in not in fx.cold_row_of or not bool(fx.hot_mask[e_out]):
                continue
            try:
                fx.exchange(e_in, fx.hot_slot[e_out], e_out, fx.cold_row_of[e_in], stream)
            except Exception as e:                  # noqa: BLE001
                S['exch_fail'] = S.get('exch_fail', 0) + 1
                _log('!!! 跟踪期交换失败（layer %d e_in %d e_out %d）：%r' % (l, e_in, e_out, e))
                if S['exch_fail'] >= 3:
                    S['res_off'] = True
                    S['track'] = False
                    _log('!!! 累计失败 3 次 → 关闭驻留与跟踪')
                    return n, (time.perf_counter() - t0) * 1e6, ngood, gain
                continue
            n += 1
        b['pend'] = False
    # (b) 表：把本轮脏条目一次性打包进设备表（1 次异步 H2D + 1 个 index_copy_，不 sync）
    t_b = time.perf_counter()
    t_flush, nrow = flush_tables(stream)
    t_c = time.perf_counter()
    # (c) 算下一轮的选择，异步拷到另一块 pinned（不阻塞服务流）
    ema, res = _ema_dev(), _res_dev()
    sc = _scratch()
    ema.mul_(decay)
    # R6-9 修（HIST=0 破正确性）：直方图被 R4_HIST=0 跳过后，ema 收到的是 0，
    # 若继续按"全零分数"选人，就会换出正当红的专家 → 驻留表与冷池错位、输出变错（r68a 第 5 档数数只到 19）。
    # 正确做法：本轮**跳过选择**（不动 b['pend']/不产生交换），只做衰减。
    if _S.pop('hist_skipped', 0):
        _log('跟踪：本轮直方图被 R4_HIST=0 跳过 → 跳过本次换入（保持现有热集）')
        return 0, (time.perf_counter() - t0) * 1e6, 0, 0.0
    ema.add_(sc['hist_dev'])
    sc['hist_dev'].zero_()
    nxt = 1 - b['cur']
    packed = track_sel_dev(ema, res, S['layers'][S['order'][0]].n_hot, K, margin, abs_min)
    b['t'][nxt].copy_(packed, non_blocking=True)     # 一次小 D2H（<= K 行）
    b['ev'][nxt].record(torch.cuda.current_stream())
    b['cur'] = nxt
    b['pend'] = True
    t_d = time.perf_counter()
    if nrow >= 0:                                   # 同步版（flush 返回 -1）不进分解统计
        _tb_add(t_b - t_a, t_c - t_b, t_d - t_c, nrow)
    return n, (t_d - t0) * 1e6, ngood, gain


def _burst_enter():
    carry = float(_env('R4_CARRY', '0.2'))
    for l in _S['order']:
        _S['layers'][l].scores *= carry
    st = _gc_stats()
    base = (st[10], st[11]) if st is not None else (0.0, 0.0)   # (总分配, 冷分配)
    if st is not None:
        fa = _S.get('frozen_at')
        if fa is not None:
            da, dc = st[10] - fa[0], st[11] - fa[1]
            if da > 0:
                _log('冻结期（上一个请求的后半段）：A2 分配=%d 冷=%d → 冷占比 %.3f（命中 %.3f）'
                     % (da, dc, dc / da, 1.0 - dc / da))
        seg = _S.get('seg')
        if seg is not None:
            da, dc = st[10] - seg[0], st[11] - seg[1]
            if da > 0:
                _log('上一整请求：A2 分配=%d 冷=%d → 冷占比 %.3f（命中 %.3f）'
                     % (da, dc, dc / da, 1.0 - dc / da))
        _S['seg'] = (st[10], st[11])
    _S['burst'] = {'steps': 0, 'base': base, 'swaps': 0, 'low': 0, 'curve': []}
    _log('爆发期开始（旧分数乘 %.2f；A2 累计 分配=%d 冷=%d）' % (carry, base[0], base[1]))


def _decide_round(hist, budget=48):
    """一轮决策：每层把"冷专家里最热的"和"热专家里最冷的"比较，超过 margin 就交换；全局最多 budget 次/步。"""
    margin = float(_env('R4_MARGIN', '1.15'))
    decay = float(_env('R4_DECAY', '0.9'))
    abs_min = float(_env('R4_ABS_MIN', '3'))       # 候选本轮的绝对计数门限（防噪声抖动/永不收敛）
    stream = torch.cuda.current_stream().cuda_stream
    cands = []
    for l in _S['order']:
        fx = _S['layers'][l]
        cnt = hist[l * NE:(l + 1) * NE].astype(np.float32)
        fx.scores = fx.scores * decay + cnt
        sc = fx.scores
        hot = np.flatnonzero(fx.hot_mask)
        if hot.size == 0:
            continue
        vic = int(hot[int(np.argmin(sc[hot]))])
        thr = max(margin * max(float(sc[vic]), 0.0), abs_min)
        idx = np.flatnonzero((~fx.hot_mask) & (sc > thr) & (cnt >= abs_min))   # 本轮真出现过 >= abs_min 次
        if idx.size == 0:
            continue
        e = int(idx[int(np.argmax(sc[idx]))])
        cands.append((float(sc[e]) - thr, l, e))
    cands.sort(key=lambda x: -x[0])
    tot = 0
    _stg_begin()                                   # 本轮的表暂存缓冲（双缓冲）
    for gain, l, e in cands[:max(1, int(budget))]:
        fx = _S['layers'][l]
        hot = np.flatnonzero(fx.hot_mask)
        if hot.size == 0 or e not in fx.cold_row_of:
            continue
        vic = int(hot[int(np.argmin(fx.scores[hot]))])
        fx.exchange(e, fx.hot_slot[vic], vic, fx.cold_row_of[e], stream)
        tot += 1
    # 表：一次打包 + 一次拷贝 + 一个 kernel（不再逐层手写同步拷贝）
    flush_tables(stream)
    return tot


# ---------------------------------------------------------------- R5-3：弹性热池（解码期借用空闲显存）
def _elastic_on():
    return _env('R4_ELASTIC', '0') == '1'


def _elastic_gib():
    """额外热槽的显存预算（GiB）。默认 = 暂存区大小的 1/2（保守；服务里空闲约 2 GiB）。"""
    st = _S.get('stage')
    dflt = (st.mib() / 1024.0 * 0.5) if st is not None else 0.7
    try:
        return max(0.0, float(_env('R4_ELASTIC_GIB', '%.3f' % dflt)))
    except ValueError:
        return dflt


def _elastic_state():
    e = _S.get('elastic')
    if e is None:
        e = _S['elastic'] = {'on': False, 'K': 0, 'ev': None, 'pend': None,
                             'steps': 0, 'idle': 0, 'applied': 0, 'reverted': 0, 'fails': 0}
    return e


def _elastic_free_gib():
    try:
        free, _total = torch.cuda.mem_get_info()
        return free / 2 ** 30
    except Exception:                              # noqa: BLE001
        return 0.0


def elastic_tick(is_prefill):
    """步边界调用（图外）：解码久了就多借几个热专家，prefill 要来就先全部还回去（只改表、零拷贝）。

    * 借：按跟踪器的 `ema`（设备上的路由 EMA）挑每层最热的 K 个冷专家，H2D + 转码进"弹性槽"（每层 K 行，
      Paiton 格式），copy 流异步；event 完成后在**下一个**步边界改表（ExpertSrc / loc_map / A2 主机表），
      与 R5-2 的 defer 一样，改表要求 A2 无在途票据。
    * 还：检测到本步是 prefill（num_scheduled_tokens > 64）时，先等拷贝 event、再把这几张表改回冷,
      然后把弹性缓冲整块释放（`torch.cuda.empty_cache()`），把显存交还 prefill。
    """
    if not _elastic_on():
        return
    S = _S
    e = _elastic_state()
    if S.get('elastic_off'):
        return
    layers = [S['layers'][l] for l in S['order']]
    if not layers:
        return
    e['steps'] += 1

    # --- 还：prefill 来了（或已经不空闲），先把表改回冷，再释放
    if is_prefill and (e['on'] or e['pend'] is not None
                       or any(getattr(fx, 'el', None) is not None for fx in layers)):
        try:
            elastic_revert(layers, e)
        except Exception as ex:                    # noqa: BLE001
            _log('!!! 弹性热池归还失败（%r）→ 关闭弹性（不影响服务）' % (ex,))
            S['elastic_off'] = True
        return

    if is_prefill:
        e['idle'] = 0
        return

    # --- 借：解码连续 idle 步数够、且空闲显存够
    e['idle'] += 1
    need_steps = int(_env('R4_ELASTIC_AFTER', '40'))
    if e['on'] or e['pend'] is not None:
        # 拷贝在途 -> 到齐了就改表
        if e['pend'] is not None and e['pend']['ev'].query() and _gc_inflight() == 0:
            try:
                _elastic_apply(layers, e)
            except Exception as ex:                # noqa: BLE001
                _log('!!! 弹性热池生效失败（%r）→ 放弃这一轮' % (ex,))
                e['pend'] = None
                e['fails'] += 1
                try:                               # r636a-C：放弃时必须把已经分配的弹性槽还掉，否则 2.5 GB 一直占着，
                    e['on'] = True                 # 下一条长提示词直接显存不足。可能已有一部分层标了热 → 按"已生效"
                    elastic_revert(layers, e)      # 处理：全部改回冷（没标过的改回冷也无害）再释放
                except Exception as ex2:           # noqa: BLE001
                    _log('!!! 弹性热池放弃后的清理失败（%r）→ 关闭弹性' % (ex2,))
                    S['elastic_off'] = True
                if e['fails'] >= 3:
                    S['elastic_off'] = True
        return
    if e['idle'] < need_steps:
        return
    gib = _elastic_gib()
    per_layer_rows = int(gib * 2 ** 30 / 48 / 1925122)
    if per_layer_rows < 1:
        return
    free = _elastic_free_gib()
    if (free < max(0.3, gib * 1.15) and _env('R4_ELASTIC_TRIM', '0') == '1'
            and e['steps'] - e.get('trim_at', -10 ** 9) >= 500):
        # R6-34：长提示词之后 torch 的缓存池攥着 prefill 用过的大块显存不还 → 空闲显存永远不够、弹性热池再也借不回来
        # （r625a / r634a 都如此）。池里闲置超过 0.5 GiB 时还给驱动一次再看。
        slack = (torch.cuda.memory_reserved() - torch.cuda.memory_allocated()) / 2 ** 30
        e['trim_at'] = e['steps']
        if slack > 0.5:
            torch.cuda.empty_cache()
            f2 = _elastic_free_gib()
            _log('弹性热池：缓存池闲置 %.2f GiB，已还给驱动（空闲显存 %.2f → %.2f GiB）' % (slack, free, f2))
            free = f2
    if free < max(0.3, gib * 1.15):                 # 留 15% 余量（内核工作区/碎片）
        if e['idle'] % 50 == 0:
            _log('弹性热池：空闲显存 %.2f GiB < 需要 %.2f GiB（+15%%）→ 先不借' % (free, gib))
        return
    try:
        _elastic_begin(layers, e, per_layer_rows)
    except Exception as ex:                        # noqa: BLE001
        _log('!!! 弹性热池借入失败（%r）→ 关闭弹性' % (ex,))
        S['elastic_off'] = True


def _elastic_candidates(layers, K):
    """每层挑 K 个"最热的冷专家"（用跟踪器的路由 EMA；设备 -> 主机一次 128 KiB）。"""
    ema = _S.get('ema')
    if ema is None:
        return None
    try:
        E = ema.detach().float().cpu().numpy()
    except Exception:                              # noqa: BLE001
        return None
    out = {}
    for fx in layers:
        if not fx.cold_local:
            continue
        eids = [fx.local_ids[i] for i in fx.cold_local]
        sc = E[fx.l, eids]
        order = np.argsort(-sc)[:K]
        cand = []
        for k in order:
            e = eids[int(k)]
            r = fx.cold_row_of.get(e)
            if r is not None:
                cand.append((e, r))
        if cand:
            out[fx.l] = cand
    return out


def _elastic_begin(layers, e, K):
    """借：分配每层 K 行、挑候选、发拷贝、记 event（不阻塞）。"""
    cand = _elastic_candidates(layers, K)
    if not cand:
        return
    if _S['cs'] is None:
        _S['cs'] = torch.cuda.Stream()
    cs = _S['cs']
    total = 0
    for fx in layers:
        c = cand.get(fx.l)
        if not c:
            continue
        fx.elastic_alloc(K)
        fx.elastic_copy(c, cs.cuda_stream)
        total += len(c)
    ev = torch.cuda.Event()
    ev.record(cs)
    e['pend'] = {'ev': ev, 'cand': cand, 'K': K}
    _log('弹性热池：借 %d 个热槽/层（共 %d 个专家，%.2f GiB 预算），拷贝已发出'
         % (K, total, _elastic_gib()))


def _elastic_apply(layers, e):
    """拷贝到齐 + A2 无在途票据 -> 改表（ExpertSrc/loc_map/A2），走 flush_tables 的同一套路径。"""
    p = e['pend']
    e['pend'] = None
    stream = torch.cuda.current_stream().cuda_stream
    for fx in layers:
        c = p['cand'].get(fx.l)
        if not c:
            continue
        if _tabstg()['n'] + len(c) + 8 > _tabstg()['cap']:   # r636a-C：K 大时一轮脏条目超过表暂存容量 → 分几次写
            flush_tables(stream)
        fx.elastic_mark(c, True)
    flush_tables(stream)
    e['on'] = True
    e['applied'] += 1
    _log('弹性热池：%d 层标热生效（K=%d，累计 %d 次）' % (len(p['cand']), p['K'], e['applied']))


def elastic_revert(layers, e):
    """还：等拷贝落地（在途的那一轮），把表全部改回冷，然后释放弹性缓冲（显存交还 prefill）。"""
    p = e['pend']
    if p is not None:
        try:
            p['ev'].synchronize()                  # 只等这一小块拷贝（一次性，prefill 之前）
        except Exception:                          # noqa: BLE001
            pass
        e['pend'] = None
    if e['on']:
        stream = torch.cuda.current_stream().cuda_stream
        for fx in layers:
            if getattr(fx, 'el', None) is None or not fx.el.get('rows'):
                continue
            cand = [(g, rr) for g, (row, rr) in sorted(fx.el['rows'].items(), key=lambda kv: kv[1][0])]
            if _tabstg()['n'] + len(cand) + 8 > _tabstg()['cap']:
                flush_tables(stream)
            fx.elastic_mark(cand, False)
        flush_tables(stream)
        e['reverted'] += 1
        _log('弹性热池：全部标回冷（累计归还 %d 次）' % e['reverted'])
    for fx in layers:
        if getattr(fx, 'el', None) is not None:
            fx.elastic_free()
    e['on'] = False
    e['idle'] = 0
    torch.cuda.empty_cache()



# ---------------------------------------------------------------- R6-7（评审）：graph 内时间戳（R4_TS=1）
_TS = {'lib': None, 'buf': None, 'cnt': None, 'cap': 65536, 'steps': 0, 'agg': []}


def _ts_on():
    return _env('R4_TS', '0') == '1'


def _ts_init():
    if _TS['lib'] is None:
        L = C.CDLL(_env('R4_TS_LIB', '/r4/libtsmark.so'))
        L.ts_mark.argtypes = [C.c_void_p, C.c_void_p, C.c_uint, C.c_uint, C.c_void_p]
        L.ts_mark.restype = C.c_int
        _TS['lib'] = L
        _TS['buf'] = torch.zeros(_TS['cap'] * 2, dtype=torch.int64, device='cuda')
        _TS['cnt'] = torch.zeros(1, dtype=torch.int32, device='cuda')
    return _TS['lib']


def ts_mark(tag):
    _k = _S.get('kc')
    if _k is not None:
        _k.r4_kc_mark(int(tag))
    """在当前流上发一个 1 线程内核写 wall_clock64 + tag；可被 graph 捕获。"""
    if not _ts_on():
        return
    L = _ts_init()
    L.ts_mark(C.c_void_p(_TS['buf'].data_ptr()), C.c_void_p(_TS['cnt'].data_ptr()), _TS['cap'], int(tag),
              C.c_void_p(torch.cuda.current_stream().cuda_stream))



_TS_OPS = [('gdn_native', '_gdn_op', 1, 'GDN'), ('qsa_native', '_qsa_op', 2, 'QSA'),
           ('moe', '_shared_op', 3, '共享专家'), ('moe', '_fin_op', 4, 'MoE收尾'),
           ('hc_native', '_cmix_moe_op', 5, 'HC-cmix_moe'), ('hc_native', '_cmix_op', 6, 'HC-cmix'),
           ('hc_native', '_mix_op', 7, 'HC-mix'), ('hc_native', '_combine_op', 8, 'HC-combine'),
           ('hc_native', '_combine_moe_op', 9, 'HC-combine_moe'),
           ('trunk_native', '_row_op', 10, 'trunk-row'), ('trunk_native', '_multi_op', 11, 'trunk-multi'),
           ('vllm.models.qwen4_exp.amd.ple_layer', 'qwen4_exp_amd_ple_ngram_embedding', 12, 'PLE-embed'),
           ('vllm.models.qwen4_exp.amd.ple_layer', 'qwen4_exp_ple_short_conv', 13, 'PLE-conv'),
           ('vllm.models.qwen4_exp.amd.qsa', 'qwen4_exp_qsa_with_output', 14, 'QSA-out'),
           ('moe', '_shared_gu_op', 15, '共享gu'), ('moe', '_shared_down_op', 16, '共享down'),
           ('hc_native', '_cmix_row_op', 17, 'HC-cmix_row'), ('hc_native', '_mix_n_op', 18, 'HC-mix_n'),
           ('fnq', '_mixed_op', 19, 'fnq-mixed')]


def _ts_w(*args, _ts_orig=None, _ts_tag=0, _ts_mark=None, **kw):
    _ts_mark((_ts_tag << 4) | 5)
    r = _ts_orig(*args, **kw)
    _ts_mark((_ts_tag << 4) | 6)
    return r


def _ts_patch_ops():
    """把 Paiton 已注册的 trunk 自定义算子的 Python 实现前后各插一个时间戳（改函数对象的 __code__，注册表里的引用不变）。"""
    import importlib, types
    done = []
    for mod, fn, oid, name in _TS_OPS:
        try:
            m = importlib.import_module(mod if mod.startswith('vllm.') else 'paiton_vllm_plugin.flashnext.' + mod)
            f = getattr(m, fn)
            if getattr(f, '_ts_patched', False) or f.__code__.co_freevars:
                continue
            orig = types.FunctionType(f.__code__, f.__globals__, f.__name__ + '_tsorig', f.__defaults__, f.__closure__)
            f.__code__ = _ts_w.__code__
            f.__kwdefaults__ = {'_ts_orig': orig, '_ts_tag': 0x100 + oid, '_ts_mark': ts_mark}
            f._ts_patched = True
            done.append(name)
        except Exception as e:                        # noqa: BLE001
            _log('R6-7 算子打点跳过 %s.%s：%r' % (mod, fn, e))
    _log('R6-7 trunk 算子打点：%s' % '、'.join(done))

def _ts_boundary():
    """步边界（图外）：读回上一步的时间戳、清零，再打本步起点 tag=0。每 R4_TS_N 步打印一次汇总。"""
    if not _ts_on() or torch.cuda.is_current_stream_capturing():
        return
    _ts_init()
    torch.cuda.current_stream().synchronize()
    n = int(_TS['cnt'].item())
    if n > 0:
        raw = _TS['buf'][: 2 * min(n, _TS['cap'])].view(-1, 2).cpu().numpy()
        _TS['cnt'].zero_()
        t = raw[:, 0].astype(np.float64) / 100.0          # wall_clock64 100 MHz → µs
        tag = (raw[:, 1] & 0xffffffff).astype(np.int64)
        o = np.argsort(t, kind='stable'); t, tag = t[o], tag[o]
        rec = {'n': int(n), 'span': float(t[-1] - t[0])}
        if tag[0] == 0:
            rec['span_from_step'] = float(t[-1] - t[0])
        pt = tag & 0xf
        lay = tag >> 4
        e1 = np.where(pt == 1)[0]
        hot = wait = gap = 0.0
        nmoe = 0
        for i in e1:
            if i + 2 < len(t) and pt[i + 1] == 2 and pt[i + 2] == 3 and lay[i + 1] == lay[i] == lay[i + 2]:
                hot += t[i + 1] - t[i]; wait += t[i + 2] - t[i + 1]; nmoe += 1
        # MoE 之外的时间 = 相邻两次 MoE 之间 + 第一次 MoE 之前 + 最后一次之后
        moe_tot = hot + wait
        rec.update(moe_calls=nmoe, hot_us=hot, wait_us=wait, other_us=rec['span'] - moe_tot,
                   first_moe_us=float(t[e1[0]] - t[0]) if len(e1) else 0.0,
                   after_last_us=float(t[-1] - t[np.where(pt == 3)[0][-1]]) if (pt == 3).any() else 0.0)
        ops = {}
        stack = {}
        for i in range(len(t)):
            if pt[i] == 5:
                stack.setdefault(int(tag[i] >> 4), []).append(t[i])
            elif pt[i] == 6:
                k = int(tag[i] >> 4)
                if stack.get(k):
                    t0 = stack[k].pop()
                    ops[k] = ops.get(k, [0.0, 0])
                    ops[k][0] += t[i] - t0; ops[k][1] += 1
        rec['ops'] = ops
        # R6-7b：相邻两个标记之间的空隙按 (前一个标记, 后一个标记) 归类——找出没被算子覆盖的时间落在哪
        def _nm(tg):
            p_ = int(tg & 0xf); k_ = int(tg >> 4)
            if p_ in (1, 2, 3):
                return 'MoE%d' % p_
            if p_ == 0:
                return 'step0'
            return ('%s%s' % ({0x100 + oid: nm for _, _, oid, nm in _TS_OPS}.get(k_, hex(k_)), '<' if p_ == 5 else '>'))
        gaps = {}
        for i in range(len(t) - 1):
            k = (_nm(tag[i]), _nm(tag[i + 1]))
            g_ = gaps.setdefault(k, [0.0, 0]); g_[0] += t[i + 1] - t[i]; g_[1] += 1
        rec['gaps'] = gaps
        _TS['agg'].append(rec)
        _TS['steps'] += 1
        N = int(_env('R4_TS_N', '50'))
        if _TS['steps'] % N == 0:
            a = _TS['agg'][-N:]
            med = lambda k: float(np.median([r[k] for r in a]))
            _log('[ts] graph 内时间戳（近 %d 步中位，µs）：一步 GPU 跨度 %.0f；MoE 调用 %.0f 次/步；'
                 'MoE 热(发票据→热内核完) %.0f；等 CPU 冷 %.0f；MoE 之外 %.0f（其中首个 MoE 之前 %.0f、末个 MoE 之后 %.0f）'
                 % (N, med('span'), med('moe_calls'), med('hot_us'), med('wait_us'), med('other_us'),
                    med('first_moe_us'), med('after_last_us')))
            names = {0x100 + oid: nm for _, _, oid, nm in _TS_OPS}
            keys = sorted({k for r in a for k in r.get('ops', {})})
            parts = []
            for k in keys:
                us = float(np.median([r['ops'].get(k, [0, 0])[0] for r in a]))
                cn = float(np.median([r['ops'].get(k, [0, 0])[1] for r in a]))
                parts.append('%s %.0f µs×%.0f 次' % (names.get(k, hex(k)), us, cn))
            _log('[ts] trunk 算子（每步中位）：' + '；'.join(parts))
            gk = {}
            for r in a:
                for k, v in r.get('gaps', {}).items():
                    gk.setdefault(k, []).append(v)
            top = sorted(((float(np.median([x[0] for x in v])), k, float(np.median([x[1] for x in v])))
                          for k, v in gk.items()), reverse=True)[:12]
            _log('[ts] 标记间空隙 top12（每步中位 µs；前→后：总µs×次）：' +
                 '；'.join('%s→%s %.0f×%.0f' % (k[0], k[1], us, cn) for us, k, cn in top))
    ts_mark(0)

def r4b_boundary(runner=None, scheduler_output=None):
    """每个 model_runner.execute_model 的开头调用一次 = 步边界（图外）。

    安全门（R4-5b W2 的教训：init/profile/CUDA graph 捕获期间发 H2D/D2H 会 invalid argument，还会毒化流）：
      1) 捕获中直接 return；
      2) 引擎还在 init（profile/capture/warmup）时不解锁——解锁条件是"调度器第一次给出新请求"
         且 execute_model 调用数已超过 R4_READY_CALLS（init 阶段通常 < 40 次）；
      3) 交换失败会打印参数；第一次直接 raise（显式暴露），累计 3 次就永久关掉驻留、服务继续。
    """
    try:
        _ts_boundary()
    except Exception as _e:                        # noqa: BLE001
        _log('!!! 时间戳汇总失败（%r）→ 关闭' % (_e,))
        os.environ['PAITON_FN_R4_TS'] = '0'
    S = _S
    if not S.get('res_on') or not S.get('gcpu') or S.get('res_off'):
        return
    if torch.cuda.is_current_stream_capturing():
        return
    try:
        new_req = bool(getattr(scheduler_output, 'scheduled_new_reqs', None))
    except Exception:
        new_req = False
    S['calls'] = S.get('calls', 0) + 1
    try:                                          # R4-9：本步 token 数（解码步 T <= 24），给"每步驻留修正"用
        nt = getattr(scheduler_output, 'num_scheduled_tokens', None)
        if nt:
            S['last_T'] = int(sum(nt.values()))
    except Exception:
        pass
    # R5-3：弹性热池（解码久了多借几个热专家；prefill 要来先全部还回去）。放在 defer 生效之前，
    # 这样"还"时的表更新能和本轮其它脏条目一起走同一条 flush 路径。
    try:                                           # R6-36：显存分配器计数（尾段变慢的排查）+ prefill 之后归还缓存池
        _nt2 = getattr(scheduler_output, 'num_scheduled_tokens', None)
        _pf2 = bool(_nt2) and int(sum(_nt2.values())) > 64
        if _pf2:
            _S['pf_seen'] = True
        elif _S.get('pf_seen'):
            _S['pf_seen'] = False
            if _env('R4_TRIM_AFTER_PF', '0') == '1':
                _r0 = torch.cuda.memory_reserved()
                torch.cuda.empty_cache()
                _S['trim_n'] = _S.get('trim_n', 0) + 1
                if _S['trim_n'] <= 5 or _S['trim_n'] % 20 == 0:
                    _log('R6-36：prefill 之后归还缓存池 %.2f GiB（保留 %.2f → %.2f GiB；第 %d 次）'
                         % ((_r0 - torch.cuda.memory_reserved()) / 2 ** 30, _r0 / 2 ** 30,
                            torch.cuda.memory_reserved() / 2 ** 30, _S['trim_n']))
        if _env('R4_ALLOC_STAT', '0') == '1':
            _S['as_n'] = _S.get('as_n', 0) + 1
            if _S['as_n'] % 100 == 0:
                _m = torch.cuda.memory_stats()
                _k = ('num_alloc_retries', 'num_device_alloc', 'num_device_free', 'num_ooms')
                _p = _S.get('as_prev') or {}
                _S['as_prev'] = {k: _m.get(k, 0) for k in _k}
                _fr, _tt = torch.cuda.mem_get_info()
                _log('显存分配器（近 100 步）：设备申请 %d 次、设备释放 %d 次、重试 %d 次；已分配 %.2f / 已保留 %.2f GiB，设备空闲 %.2f GiB'
                     % (_m.get(_k[1], 0) - _p.get(_k[1], 0), _m.get(_k[2], 0) - _p.get(_k[2], 0),
                        _m.get(_k[0], 0) - _p.get(_k[0], 0), _m.get('allocated_bytes.all.current', 0) / 2 ** 30,
                        _m.get('reserved_bytes.all.current', 0) / 2 ** 30, _fr / 2 ** 30))
    except Exception as _e:                        # noqa: BLE001
        _log('!!! 分配器计数/归还失败（%r）' % (_e,))
    if _S.get('arena') is not None and _S['arena']['dirty']:
        # R6-33：解码步之前把缓存转回来（只有刚做过 prefill 才有事做）。失败必须直接抛出 —— 带着坏缓存回放 CUDA graph 会静默算错。
        _nt0 = getattr(scheduler_output, 'num_scheduled_tokens', None)
        if not (bool(_nt0) and int(sum(_nt0.values())) > 64):
            _arena_refresh()
    try:
        _nt = getattr(scheduler_output, 'num_scheduled_tokens', None)
        _pref = bool(_nt) and int(sum(_nt.values())) > 64
        elastic_tick(_pref)
    except Exception as _e:                   # noqa: BLE001
        _log('!!! 弹性热池步边界失败（%r）→ 关闭弹性' % (_e,))
        _S['elastic_off'] = True
    if _seed_on() and _seed_state()['active']:  # R5-8：预算受限地把热集推向目标
        try:
            seed_tick()
        except Exception as _e:                # noqa: BLE001
            _log('!!! 播种推进失败（%r）→ 停止' % (_e,))
            _seed_state()['active'] = False
    if _env('R4_COLD_PF_NEXT', '0') == '1':   # R6-14（评审）：冷专家提前一层预读（层号/基址都在 executor 里，graph 回放也对）
        try:
            lib = _lib_gcpu()
            if not _S.get('pfn_on'):
                lib.cold_set_pf_next.argtypes = [C.c_int, C.c_int]
                lib.cold_set_pf_next.restype = None
                lib.cold_set_pf_hint.argtypes = [C.c_int]
                lib.cold_set_pf_hint.restype = None
                lib.cold_pf_stats.argtypes = [C.POINTER(C.c_longlong)] * 4
                lib.cold_pf_stats.restype = None
                lib.cold_set_pf_hint(int(_env('R4_COLD_PF_HINT', '2')))
                lib.cold_set_pf_next(1 if _env('R4_COLD_PF_STAT_ONLY', '0') == '1' else 2, int(_env('R4_COLD_PF_ROWS', '12')))
                _S['pfn_on'] = True
                _log('R6-14：冷专家预读下一层已开（每层最多 %s 个，hint %s）' % (_env('R4_COLD_PF_ROWS', '12'), _env('R4_COLD_PF_HINT', '2')))
            _S['pfn_n'] = _S.get('pfn_n', 0) + 1
            if _S['pfn_n'] % 50 == 0:
                v = [C.c_longlong(0) for _ in range(4)]
                lib.cold_pf_stats(*[C.byref(x_) for x_ in v])
                cur = [int(x_.value) for x_ in v]
                prev = _S.get('pfn_prev') or [0] * 4
                _S['pfn_prev'] = cur
                d = [a_ - b_ for a_, b_ in zip(cur, prev)]
                if d[1] > 0:
                    _log('冷专家预读（近 50 步）：召回 %.3f（%d/%d），发出 %d 个专家、完成 %d 块' % (d[0] / d[1], d[0], d[1], d[2], d[3]))
        except Exception as _e:                # noqa: BLE001
            _log('!!! 预读开关失败（%r）→ 关' % (_e,))
            os.environ['PAITON_FN_R4_COLD_PF_NEXT'] = '0'
    if _env('R4_COLD_PH', '0') == '1':        # R6-13（评审）：服务里 cold_layer 的分段计时（每 R4_COLD_PH_N 步一行）
        try:
            _S['cph_n'] = _S.get('cph_n', 0) + 1
            if _S['cph_n'] % max(1, int(_env('R4_COLD_PH_N', '50'))) == 0:
                lib = _lib_gcpu()
                st = (C.c_longlong * 8)()
                lib.cold_phase_stats(st)
                cur = [int(v) for v in st]
                prev = _S.get('cph_prev') or [0] * 8
                _S['cph_prev'] = cur
                d = [a_ - b_ for a_, b_ in zip(cur, prev)]
                steps = max(1, int(_env('R4_COLD_PH_N', '50')))
                if d[5] > 0:
                    _log('冷内核分段（近 %d 步）：%.1f 次调用/步，每次 %.1f 专家 / %.1f 分配；每次 %.0f µs = 准备 %.0f / gu %.0f / mid %.0f / dn %.0f / 求和 %.0f；每步合计 %.1f ms'
                         % (steps, d[5] / steps, d[6] / d[5], d[7] / d[5], sum(d[:5]) / d[5] / 1e3,
                            d[0] / d[5] / 1e3, d[1] / d[5] / 1e3, d[2] / d[5] / 1e3, d[3] / d[5] / 1e3, d[4] / d[5] / 1e3,
                            sum(d[:5]) / steps / 1e6))
        except Exception as _e:                # noqa: BLE001
            _log('!!! 冷内核分段统计失败（%r）→ 关' % (_e,))
            os.environ['PAITON_FN_R4_COLD_PH'] = '0'
    if _env('R4_PF_TL', '0') == '1':          # R6-0 c：prefill 时间线落盘（有数据才写）
        try:
            pf_tl_dump()
        except Exception as _e:                # noqa: BLE001
            _log('!!! prefill 时间线失败（%r）' % (_e,))
    try:                                       # R6-0 d：显存拆账（文件开关触发）
        memdump_tick()
    except Exception as _e:                    # noqa: BLE001
        _log('!!! 显存拆账失败（%r）' % (_e,))
    if _route_trace_on():                     # R5-8：路由录制落盘（每 R4_ROUTE_DUMP_N 步，边界上同步一次）
        try:
            rt_dump()
        except Exception as _e:                # noqa: BLE001
            _log('!!! 路由落盘失败（%r）' % (_e,))
    if _mb_trace_on():                        # R5-6：邮箱时间线（每 N 步落一次盘，不同步、不进图）
        try:
            mb_trace_tick()
        except Exception as _e:                # noqa: BLE001
            _log('!!! 邮箱时间线失败（%r）' % (_e,))
    if _S.get('fpend'):                       # R5-2：延迟生效的表/位图（不阻塞；条件不满足就留到下一个步边界）
        try:
            if _env('R4_PF_DRAIN', '0') == '1':
                # R6-35：交换的数据已经在服务流上排了队（槽里换成新专家、主机行换成旧专家），但表要到之后才切。
                # 这一步若是 prefill，会按旧表去读已经换过的数据（r638：解码之后第一条提示词的困惑度偏 ±0.3–2%）。
                # prefill 步之前把在途的轮次等完并生效。
                _nt1 = getattr(scheduler_output, 'num_scheduled_tokens', None)
                if bool(_nt1) and int(sum(_nt1.values())) > 64:
                    _t1 = time.perf_counter()
                    for _it in list(_fpend()):
                        _it['ev'].synchronize()
                    while _gc_inflight() != 0 and time.perf_counter() - _t1 < 0.5:
                        time.sleep(0.0002)
                    _S['pf_drain'] = _S.get('pf_drain', 0) + 1
                    if _S['pf_drain'] <= 3 or _S['pf_drain'] % 20 == 0:
                        _log('R6-35：prefill 之前等完在途交换（%d 轮，%.1f ms；第 %d 次）'
                             % (len(_fpend()), (time.perf_counter() - _t1) * 1e3, _S['pf_drain']))
            _apply_pending()
        except Exception as e:                # noqa: BLE001
            _log('!!! 延迟生效失败（%r）→ 本轮丢弃并转回同步模式' % (e,))
            _S['fpend'] = []
            os.environ['PAITON_FN_R4_FLUSH_MODE'] = 'sync'
    _step_tick(S.pop('last_tus', 0.0), burst=S.get('burst') is not None)   # R4-7 子项 1：每步时间分解
    if not S.get('ready'):
        prev_new = S.get('new_seen', False)
        if new_req:
            S['new_seen'] = True
        if new_req and (S['calls'] > int(_env('R4_READY_CALLS', '40')) or prev_new):
            S['ready'] = True
            _log('驻留已解锁（execute_model 第 %d 次）' % S['calls'])
        return
    if new_req:
        if _seed_on():                             # R5-8：新请求 -> 按 prefill 直方图播种
            try:
                seed_begin()
            except Exception as _e:                # noqa: BLE001
                _log('!!! 播种失败（%r）' % (_e,))
        S['track'] = False
        S['t_steps'] = 0
        S['t_since'] = 0
        S['hit_win'] = []                         # R4-7：新请求重新计命中（冷启动阶段按 K=24/每 4 步跟）
        S['t_swaps'] = 0
        S['t_curve'] = []
        S['t_us'] = []
        st0 = _gc_stats()
        S['hit_base'] = (st0[10], st0[11]) if st0 is not None else None
        S['hit_step'] = 0
        _burst_enter()                                # 新请求（含 prefill）：重新爆发
    b = S.get('burst')
    if b is None:
        if S.get('track'):                            # 持续跟踪（爆发的后续形态）
            _track_tick(new_req)
        return
    b['steps'] += 1
    hist = _hist_read(torch.cuda.current_stream().cuda_stream)
    if hist is None:
        return
    try:
        n = _decide_round(hist, budget=int(_env('R4_SWAP_STEP', '48')))
    except Exception as e:
        S['exch_fail'] = S.get('exch_fail', 0) + 1
        _log('!!! 交换失败 #%d：%r（步 %d；直方图总计 %d）'
             % (S['exch_fail'], e, b['steps'], int(hist.sum())))
        if S['exch_fail'] >= 3:
            S['res_off'] = True
            _log('!!! 交换累计失败 3 次 → 本 serve 关闭驻留（回退静态热集），服务继续')
            S['burst'] = None
        if S['exch_fail'] == 1:
            raise
        return
    b['swaps'] += n
    b['curve'].append(n)
    if _env('R4_LOG_DEC', '1') != '0' and (b['steps'] <= 12 or b['steps'] % 10 == 0):
        _log('决策 step=%d：hist=%d，本轮换入 %d（累计 %d）'
             % (b['steps'], int(hist.sum()), n, b['swaps']))
    bmin = int(_env('R4_BSTEPS_MIN', '16'))        # R4-7 子项 2：冷启动最少爆发步数（之前 4-6 步就冻结，命中爬不上去）
    if b['steps'] >= bmin and b['swaps'] >= int(_env('R4_SWAP_CAP', '1500')):
        S['burst'] = None
        S['track'] = True
        _freeze_log(b, '换入总数到上限 → 转持续跟踪')
        return
    if b['steps'] >= bmin and n < int(_env('R4_FREEZE_BELOW', '8')):
        b['low'] += 1
        if b['low'] >= 2:
            S['burst'] = None
            S['track'] = True
            _freeze_log(b, '连续 2 轮换入 < 阈值 → 转持续跟踪')
    else:
        b['low'] = 0
    if S.get('burst') is not None and b['steps'] >= int(_env('R4_BSTEPS', '200')):
        S['burst'] = None
        S['track'] = True
        _freeze_log(b, '满 %d 步 → 转持续跟踪' % b['steps'])


def _track_tick(new_req):
    S = _S
    S['t_steps'] = S.get('t_steps', 0) + 1
    # R4-7 子项 2：命中高（收敛）→ 少换、慢跟；命中低 → 恢复 K=24 / 每 4 步
    hit = _hit_from(S.get('hit_win') or [])
    K, every = track_policy(hit)
    # R4-9 子项 2（候选 b：冷专家按热度交给 GPU）：解码步（T<=24）且命中没到 HI 时，把跟踪改成**每步一轮**，
    # 让"最热的冷专家"在下一步之前就被换进 GPU 热槽 —— 这是 e_lo/e_hi 之外的另一种"GPU/CPU 分担"：
    # 换一个专家 = CPU 少读 1.9 MB（约 0.37 ms），GPU 多一次 H2D（1.9 MB / 13.4 GB/s ≈ 0.14 ms，并行）。
    # 默认关（R4_C4_TRACK_EVERY=0），因为每步一轮会增加 PCIe 与主机开销，等服务窗口验证。
    if (_env('R4_C4_TRACK_EVERY', '0') == '1' or _flag('r4_c4_every.on')) and S.get('last_T', 10 ** 9) <= 24 \
            and (hit is None or hit < float(_env('R4_TRACK_HIT_HI', '0.94'))):
        every = 1
    S['t_every'] = every
    S['t_hit'] = hit
    S['t_since'] = S.get('t_since', every) + 1
    if S['t_since'] >= every:
        S['t_since'] = 0
        n, t_dec, ngood, gain = track_round(K=K,
                                            margin=float(_env('R4_MARGIN', '1.15')),
                                            decay=float(_env('R4_TRACK_DECAY', '0.85')),
                                            abs_min=float(_env('R4_TRACK_ABS', '3')))
        S['t_swaps'] = S.get('t_swaps', 0) + n
        S.setdefault('t_curve', []).append(n)
        S.setdefault('t_us', []).append(t_dec)
        S['last_tus'] = t_dec                   # R4-7 子项 1：给步边界的时间分解
        if _env('R4_LOG_DEC', '1') != '0':
            _log('跟踪 round=%d 步=%d：交换 %d 对（累计 %d），主机决策 %.0f µs，上轮候选 %d 个、收益 top %.1f'
                 '；命中 %s → K=%d / 每 %d 步'
                 % (len(S['t_curve']), S['t_steps'], n, S['t_swaps'], t_dec, ngood, gain,
                    ('%.3f' % hit) if hit is not None else 'n/a', K, every))
    if S['t_steps'] % int(_env('R4_HIT_LOG_EVERY', '100')) == 0:
        st = _gc_stats()
        base = S.get('hit_base')
        if st is not None and base is not None:
            da, dc = st[10] - base[0], st[11] - base[1]
            if da > 0:
                _log('命中曲线：跟踪第 %d 步（近 %d 步）：分配=%d 冷=%d → 冷占比 %.3f（命中 %.3f）'
                     % (S['t_steps'], S['t_steps'] - S.get('hit_step', 0), da, dc, dc / da, 1.0 - dc / da))
        S['hit_base'] = (st[10], st[11]) if st is not None else None
        S['hit_step'] = S['t_steps']
    if S['t_steps'] % 40 == 0:
        us = S.get('t_us') or [0]
        cur = S.get('t_curve') or []
        _log('跟踪汇总：步=%d 累计交换=%d 曲线(前16)=%s 决策主机均值 %.0f µs 最大 %.0f µs'
             % (S['t_steps'], S.get('t_swaps', 0), cur[:16], sum(us) / len(us), max(us)))


def _freeze_log(b, why):
    st = _gc_stats()
    if st is not None:
        _S['frozen_at'] = (st[10], st[11])      # 冻结时刻的 A2 累计，用来量"冻结期"的命中
    hit = ''
    if st is not None:
        da = st[10] - b['base'][0]
        dc = st[11] - b['base'][1]
        calls = max(st[0], 1.0)
        hit = ('；本段 A2 分配=%d 冷=%d（冷占比 %.3f），每层 CPU 冷 %.0f µs、tickets=%d、等待超时=%d'
               % (da, dc, dc / max(da, 1.0), st[1] / calls, int(st[8]), int(st[4])))
    tot = 0.0
    top = 0.0
    for l in _S['order']:
        fx = _S['layers'][l]
        sc = fx.scores
        if float(sc.sum()) <= 0:
            continue
        srt = np.sort(sc)[::-1]
        tot += float(srt.sum())
        top += float(srt[:fx.n_hot].sum())
    ceil = top / tot if tot > 0 else 0.0
    cur = b['curve']
    cur_s = str(cur[:16]) + ('…共 %d 点' % len(cur) if len(cur) > 16 else '')
    _log('冻结（%s）：步数 %d、累计换入 %d、"任选 %d 槽"的理论命中上限 %.3f、换入曲线 %s%s'
         % (why, b['steps'], b['swaps'], 185, ceil, cur_s, hit))


def install_step_hook():
    """把 r4b_boundary 挂到 vLLM 的 GPUModelRunner.execute_model 上（每步一次，图外）。"""
    try:
        from vllm.v1.worker.gpu import model_runner as MR
    except Exception as e:
        _log('step 钩子不可用（%r）' % (e,))
        return False
    if getattr(MR.GPUModelRunner, '_r4b_hooked', False):
        return True
    orig = MR.GPUModelRunner.execute_model

    def execute_model(self, scheduler_output=None, *a, **kw):
        try:
            r4b_boundary(self, scheduler_output)
        except Exception as e:
            _log('步边界失败（忽略）：%r' % (e,))
        if _prof_should(scheduler_output):
            if _env('R4_PF_PROF', '1') == '2':
                return _prof_step_ops(self, scheduler_output, orig, *a, **kw)
            return _prof_step(self, scheduler_output, orig, *a, **kw)
        # R6-6：解码步自打 GPU 事件（只在 profiling 开关打开、且是解码步时）
        if _sp_on() and _prof_tokens(scheduler_output) <= int(_env('R4_SP_MAXT', '64')):
            _SP['targets'] = {'propose': getattr(self, 'speculator', None), 'runner': self}
            if _SP.get('wrapped') is None:
                _SP['wrapped'] = {
                    'propose': _sp_wrap('propose', 'draft', ),
                    'sample': _sp_wrap('sample_tokens', 'sample')}
            t0 = time.perf_counter()
            e0 = _sp_ev()
            _SP['cur'] = {}
            try:
                r = orig(self, scheduler_output, *a, **kw)
            finally:
                step_host = (time.perf_counter() - t0) * 1e3
                step_gpu = _sp_ms(e0, _sp_ev())
                cur = _SP['cur']
                _SP['cur'] = None
                if cur is not None:
                    def _sum(name, fld):
                        vals = cur.get(name, {}).get(fld) or [0.0]
                        return float(sum(vals))
                    row = {'step': step_gpu if step_gpu is not None else step_host,
                           'forward': step_gpu if step_gpu is not None else step_host,
                           'draft': _sum('draft', 'gpu') if step_gpu is not None else _sum('draft', 'host'),
                           'sample': _sum('sample', 'gpu') if step_gpu is not None else _sum('sample', 'host'),
                           }
                    row['moe'] = _sum('moe', 'gpu') if step_gpu is not None else _sum('moe', 'host')
                    row['rest'] = max(0.0, (step_gpu or step_host) - row['draft'] - row['sample'])
                    _SP['rows'].append(row)
                    _SP['n'] += 1
                    every = int(_env('R4_SP_EVERY', '50'))
                    if _SP['n'] % every == 0:
                        _sp_summary()
            return r
        return orig(self, scheduler_output, *a, **kw)

    MR.GPUModelRunner.execute_model = execute_model
    MR.GPUModelRunner._r4b_hooked = True
    _log('step 边界钩子已装（GPUModelRunner.execute_model）')
    install_drop_dyn()                       # R6-42（R4_DROP_DYN=1 才装；装不上直接抛出）
    try:                                     # R6-10：后段融合（R4_FUSE_POST=1 才真的装）
        install_post_fuse()
    except Exception as _e:                  # noqa: BLE001
        _log('!!! 后段融合安装异常（%r）' % (_e,))
    return True


def install_post_fuse():
    """R6-10 子项 1：把 moe.py 的 `routed + sg*shared → to(dtype)` 收成 1 个内核。

    * `_shared_ungated`：有 shared_native 时，把 `F.silu(gu[:, :si].float()) * gu[:, si:].float()).to(dtype)`
      换成我们的 `r4_silu_mul`（1 个内核）；
    * `_forward_graph`：把 `routed + sg[:,None]*shared.float()` 与 `.to(x.dtype)` 换成 `r4_combine`（1 个内核 + 直接写 bf16）。
    失败一律退回原实现（打日志，不改行为）。
    """
    if not _fuse_on('POST'):
        return False
    try:
        from paiton_vllm_plugin.flashnext import moe as _moe      # noqa: F401
        L = getattr(_moe, 'MoeLayer', None) or _moe.PaitonFNMoE          # 镜像里的类名是 PaitonFNMoE
        if getattr(L, '_r4f_post', False):
            return True
        orig_su = L._shared_ungated
        orig_fg = L._forward_graph

        def _shared_ungated_fused(self, x):
            if getattr(self, 'shared_native', None) is None:
                return orig_su(self, x)                            # 非 native 路径不动
            try:
                si = self.shared_native.si
                gu = _fuse_bufs('gu_%d_%d' % (x.shape[0], 2 * si), (x.shape[0], 2 * si), x.dtype)
                torch.ops.vllm.paiton_fn_shared_gu(x, gu, self.prefix)
                h = fuse_silu_mul(gu, si)
                if h is None:
                    return orig_su(self, x)
                s = _fuse_bufs('sdown_%d_%d' % (x.shape[0], self.hidden), (x.shape[0], self.hidden), x.dtype)
                torch.ops.vllm.paiton_fn_shared_down(h, s, self.prefix)
                return s
            except Exception as e:                                 # noqa: BLE001
                _log('!!! 后段融合（silu_mul）失败（%r）→ 该次退回原路径' % (e,))
                return orig_su(self, x)

        def _forward_graph_fused(self, x):
            if getattr(self, 'fused', False) or getattr(self.experts, 'router', None) is None \
                    or not getattr(self, 'shared_inter', False):
                return orig_fg(self, x)                            # 只管"有 router + 有共享专家"这条
            try:
                routed = _fuse_bufs('routed_%d_%d' % (x.shape[0], self.hidden),
                                    (x.shape[0], self.hidden), torch.float32)
                sg = _fuse_bufs('sg_%d' % x.shape[0], (x.shape[0],), torch.float32)
                torch.ops.vllm.paiton_fn_moe_routed(x, routed, sg, self.prefix)
                sh = self._shared_ungated(x)
                out = torch.empty(x.shape[0], self.hidden, dtype=x.dtype, device=x.device)
                if not fuse_combine(routed, sh, sg, out):
                    return orig_fg(self, x)
                return out
            except Exception as e:                                 # noqa: BLE001
                _log('!!! 后段融合（combine）失败（%r）→ 该次退回原路径' % (e,))
                return orig_fg(self, x)

        L._shared_ungated = _shared_ungated_fused
        L._forward_graph = _forward_graph_fused
        L._r4f_post = True
        _log('后段融合已装：silu_mul + combine（R4_FUSE_POST=1）')
        return True
    except Exception as e:                                         # noqa: BLE001
        _log('!!! 后段融合装不上（%r）→ 保持原路径' % (e,))
        return False


# ---------------------------------------------------------------- R6-10：MoE 前后的融合内核（libgcpu 里）
def _fuse_on(which):
    return _env('R4_FUSE_%s' % which, '0') == '1'


def _fuse_lib():
    """libgcpu 里的 r4_silu_mul / r4_combine / r4_pre_fuse（失败返回 None，调用方退回原路径）。"""
    lib = _lib_gcpu()
    if _S.get('fuse_api') is not None:
        return _S['fuse_api'] if _S['fuse_api'] is not False else None
    try:
        V = C.c_void_p
        lib.r4_silu_mul.argtypes = [V, V, C.c_int, C.c_int, V]
        lib.r4_silu_mul.restype = C.c_int
        lib.r4_combine.argtypes = [V, V, V, V, C.c_int, C.c_int, V]
        lib.r4_combine.restype = C.c_int
        lib.r4_pre_fuse.argtypes = [V, V, V, V, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int, V]
        lib.r4_pre_fuse.restype = C.c_int
        # R6-40：Strata 式名次门槛（R4_DROP_MIN_RANK=7 → 只丢该 token top-10 里末三名中的冷分配；0 = 不看名次，原行为）
        _mr = int(_env('R4_DROP_MIN_RANK', '0') or 0)
        if _mr > 0:
            if not hasattr(lib, 'r4_set_drop_min_rank'):
                raise RuntimeError('R4_DROP_MIN_RANK=%d 但 libgcpu 里没有 r4_set_drop_min_rank（需要 r619 及以后）' % _mr)
            lib.r4_set_drop_min_rank.argtypes = [C.c_int]
            lib.r4_set_drop_min_rank.restype = None
            lib.r4_set_drop_min_rank(_mr)
            _log('R6-40：丢冷分配加名次门槛 %d（每 token 最多丢 %s 个、重归一=%s）'
                 % (_mr, _env('R4_DROP_COLD_N', '0'), _env('R4_DROP_RENORM', '1')))
        if _drop_dyn_on():
            _drop_dyn_init(lib)
        _S['fuse_api'] = {'lib': lib}
    except AttributeError as e:
        if _drop_dyn_on():
            raise RuntimeError('R4_DROP_DYN=1 但前段融合内核不可用（%r）' % (e,))
        _log('融合内核不可用（%r）→ 退回原路径' % (e,))
        _S['fuse_api'] = False
        return None
    return _S['fuse_api']


def _fuse_bufs(key, shape, dtype):
    """图内安全：按 key 复用缓冲（不在图内分配）。"""
    b = _S.setdefault('fuse_bufs', {})
    t = b.get(key)
    if t is None or tuple(t.shape) != tuple(shape) or t.dtype != dtype:
        t = torch.empty(shape, dtype=dtype, device='cuda')
        b[key] = t
    return t


def fuse_silu_mul(gu, si):
    """gu: [T, 2si] bf16 → h: [T, si] bf16（一个内核替掉 slice+float+silu+mul+cast）。"""
    api = _fuse_lib()
    if api is None:
        return None
    V = C.c_void_p
    T = gu.shape[0]
    h = _fuse_bufs('silu_mul_%d_%d' % (T, si), (T, si), gu.dtype)
    st = torch.cuda.current_stream().cuda_stream
    r = api['lib'].r4_silu_mul(V(gu.data_ptr()), V(h.data_ptr()), T, si, V(st))
    if r:
        raise RuntimeError('r4_silu_mul=%d' % r)
    return h


def fuse_combine(routed_f32, shared_bf16, sg, out_bf16):
    """out = bf16(routed + sg*shared)，一个内核。"""
    api = _fuse_lib()
    if api is None:
        return False
    V = C.c_void_p
    T, Hd = routed_f32.shape
    st = torch.cuda.current_stream().cuda_stream
    r = api['lib'].r4_combine(V(routed_f32.data_ptr()), V(shared_bf16.data_ptr()), V(sg.data_ptr()),
                             V(out_bf16.data_ptr()), T, Hd, V(st))
    if r:
        raise RuntimeError('r4_combine=%d' % r)
    return True


# ---------------------------------------------------------------- R6-42：丢弃个数改成运行期设备值（含 prompt 的步不丢）
# 问题：<=64 行的步走解码路径，k_pre_fuse 的 drop_n 是内核实参，CUDA graph 捕获时被固化 —— 前缀缓存命中后只剩 <=64 行的
# prompt、以及短提示词，都会按解码规则丢冷分配（不精确），Python 层的开关在图回放下不起作用。
# 做法：libgcpu（r621）里有进程级设备指针 g_drop_dyn；非空时 k_pre_fuse 每次从显存读个数（图里固化的是指针）。
# 每步在 vLLM 自己算出 is_prefilling 之后（GPUModelRunner.gather_batch_req_state，图外、任何模型内核之前）在当前流上写：
# 本步有请求还在算 prompt（含新请求第一步、每个后续 prompt 分块、抢占后的重算）→ 0，否则 → drop_n_now()。
def _drop_dyn_on():
    return _env('R4_DROP_DYN', '0') == '1'


def _drop_dyn_init(lib):
    if _S.get('drop_dyn') is not None:
        return _S['drop_dyn']
    if not hasattr(lib, 'r4_set_drop_dyn') or not hasattr(lib, 'r4_get_drop_dyn'):
        raise RuntimeError('R4_DROP_DYN=1 但 libgcpu 里没有 r4_set_drop_dyn（需要 r621 及以后）')
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError('R4_DROP_DYN：第一次登记发生在 CUDA graph 捕获里（缓冲会落进图内存池）→ 拒绝')
    if not _S.get('drop_dyn_hook'):
        install_drop_dyn()                   # 步边界钩子必须在（moe_native 里装钩子的异常会被吞掉，这里再确认一次；装不上就抛）
        if not _S.get('drop_dyn_hook'):
            raise RuntimeError('R4_DROP_DYN：步边界钩子没装上')
    lib.r4_set_drop_dyn.argtypes = [V]
    lib.r4_set_drop_dyn.restype = None
    lib.r4_get_drop_dyn.argtypes = []
    lib.r4_get_drop_dyn.restype = V
    v0 = drop_n_now()
    t = torch.full((1,), v0, dtype=torch.int32, device='cuda')
    lib.r4_set_drop_dyn(V(t.data_ptr()))
    got = lib.r4_get_drop_dyn()
    if int(got or 0) != int(t.data_ptr()):
        raise RuntimeError('R4_DROP_DYN：登记的指针读回不一致（%r vs 0x%x）' % (got, t.data_ptr()))
    d = {'t': t, 'cur': v0, 'n0': 0, 'nc': 0, 'nw': 0, 'steps': 0, 'lib': lib}
    _S['drop_dyn'] = d
    _log('R6-42：丢弃个数改成运行期设备值（指针 0x%x，初值 %d；含 prompt 的步 = 0，纯解码步 = %d；名次门槛 %s、重归一 %s）'
         % (t.data_ptr(), v0, v0, _env('R4_DROP_MIN_RANK', '0'), _env('R4_DROP_RENORM', '1')))
    return d


def _drop_dyn_step(has_prefill):
    """每个真实步调用一次（图外、本步任何模型内核之前）。写错/写不进去必须抛出 —— 静默会算错。"""
    d = _S.get('drop_dyn')
    if d is None:
        if _fuse_lib() is None:
            raise RuntimeError('R4_DROP_DYN=1 但前段融合内核不可用')
        d = _S.get('drop_dyn')
        if d is None:
            raise RuntimeError('R4_DROP_DYN：设备值没有登记')
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError('R4_DROP_DYN：真实步出现在捕获里')
    v = 0 if has_prefill else drop_n_now()
    if v != d['cur']:
        d['t'].fill_(v)                       # 当前流上的一个小内核（无主机同步）；本步的模型内核排在它后面
        d['cur'] = v
        d['nw'] += 1
    d['steps'] += 1
    if v == 0 and has_prefill:
        d['n0'] += 1
    else:
        d['nc'] += 1
    every = max(1, int(_env('R4_DROP_DYN_LOG_N', '500') or 500))
    if d['steps'] <= 2 or d['steps'] % every == 0:
        _log('R6-42 计数：真实步 %d（含 prompt → 丢 0：%d 步；纯解码 → 丢 %d：%d 步；写设备值 %d 次）'
             % (d['steps'], d['n0'], drop_n_now(), d['nc'], d['nw']))


def install_drop_dyn():
    """R4_DROP_DYN=1：包 GPUModelRunner.gather_batch_req_state（它在 update_requests 之后、prepare_inputs 之前，
    给出 vLLM 自己的 is_prefilling_np = num_computed_prefill_tokens < prefill_len）。"""
    if not _drop_dyn_on():
        return False
    if _env('R4_FUSE_PRE', '0') != '1':
        raise RuntimeError('R4_DROP_DYN=1 需要 R4_FUSE_PRE=1')
    from vllm.v1.worker.gpu import model_runner as MR
    orig = getattr(MR.GPUModelRunner, 'gather_batch_req_state', None)
    if orig is None:
        raise RuntimeError('R4_DROP_DYN=1 但 GPUModelRunner 没有 gather_batch_req_state')
    if getattr(orig, '_r4_dd', False):
        _S['drop_dyn_hook'] = True
        return True

    def gather_batch_req_state(self, scheduler_output, dummy_run, *a, **kw):
        r = orig(self, scheduler_output, dummy_run, *a, **kw)
        bs = r[0] if isinstance(r, tuple) else None
        if bs is not None and not dummy_run:
            _drop_dyn_step(bool(bs.has_prefill))
        return r

    gather_batch_req_state._r4_dd = True
    MR.GPUModelRunner.gather_batch_req_state = gather_batch_req_state
    _S['drop_dyn_hook'] = True
    _log('R6-42：步边界写丢弃个数的钩子已装（GPUModelRunner.gather_batch_req_state）')
    return True


def fuse_pre(ids, w, slot_d, hist, m, s, drop_n, renorm, do_hist):
    """out 清零（调用方先做）/ DROP / 重归一 / 直方图 一个小内核。返回 True 表示已由内核处理。"""
    api = _fuse_lib()
    if api is None:
        return False
    V = C.c_void_p
    st = torch.cuda.current_stream().cuda_stream
    r = api['lib'].r4_pre_fuse(V(ids.data_ptr()), V(w.data_ptr()), V(slot_d.data_ptr()), V(hist.data_ptr()),
                              m, s, drop_n, 1 if renorm else 0, 1 if do_hist else 0, V(st))
    if r:
        raise RuntimeError('r4_pre_fuse=%d' % r)
    return True


# ---------------------------------------------------------------- R6-6：解码步自打 GPU 事件计时（R4_STEP_PROF=1）
_SP = {'cur': None, 'rows': [], 'n': 0, 'printed': 0}


def _sp_on():
    return _env('R4_STEP_PROF', '0') == '1' or _flag('r4_step_prof.on')


def _sp_ev():
    try:
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        return e
    except Exception:                                     # noqa: BLE001
        return None


def _sp_ms(e0, e1):
    """两个事件之间的毫秒（会同步一次，只在 profiling 时用）。"""
    if e0 is None or e1 is None:
        return None
    try:
        e1.synchronize()
        return float(e0.elapsed_time(e1))
    except Exception:                                     # noqa: BLE001
        return None


def _sp_add(name, gpu_ms, host_ms):
    cur = _SP['cur']
    if cur is None:
        return
    d = cur.setdefault(name, {'gpu': [], 'host': []})
    if gpu_ms is not None:
        d['gpu'].append(gpu_ms)
    d['host'].append(host_ms)


def _sp_wrap(target_name, seg_name):
    """把某个方法（e.g. speculator.propose / runner.sample_tokens）包一层，累计该段耗时。"""
    tg = _SP.get('targets', {}) or {}
    obj = tg.get(target_name) or (tg.get('speculator') if target_name == 'propose' else tg.get('runner'))
    if obj is None:
        return False
    orig = getattr(obj, target_name, None)
    if orig is None or getattr(orig, '_r4sp', False):
        return False

    def wrapped(*a, **kw):
        if not _sp_on() or _SP['cur'] is None:
            return orig(*a, **kw)
        t0 = time.perf_counter()
        e0 = _sp_ev()
        r = orig(*a, **kw)
        host = (time.perf_counter() - t0) * 1e3
        gpu = _sp_ms(e0, _sp_ev())
        _sp_add(seg_name, gpu, host)
        return r

    wrapped._r4sp = True
    setattr(obj, target_name, wrapped)
    return True


def _sp_summary():
    rows = _SP['rows']
    if not rows:
        return
    def med(v):
        v = sorted(v)
        return v[len(v) // 2] if v else 0.0
    def p90(v):
        v = sorted(v)
        return v[min(len(v) - 1, int(0.9 * (len(v) - 1)))] if v else 0.0
    keys = ['step', 'moe', 'draft', 'sample', 'rest']
    line = []
    for k in keys:
        g = [r[k] for r in rows if r.get(k) is not None]
        if not g:
            continue
        line.append('%s 中位 %.2f / p90 %.2f ms' % (k, med(g), p90(g)))
    _log('[r4sp] 解码步打点（%d 步）：%s' % (len(rows), '；'.join(line)))
    _SP['rows'] = []


# ---------------------------------------------------------------- R4-12 子项 1：prefill 逐算子计时（默认关）
_PROF = {'done': 0}


def _prof_on():
    """默认关；`PAITON_FN_R4_PF_PROF=1`（torch.profiler）或 `=2`（op-timer）或文件
    `<cache>/m1/r4_pf_prof.on` 打开。"""
    return _env('R4_PF_PROF', '0') in ('1', '2') or _flag('r4_pf_prof.on')


def _prof_tokens(scheduler_output):
    try:
        nt = getattr(scheduler_output, 'num_scheduled_tokens', None)
        return int(sum(nt.values())) if nt else 0
    except Exception:                                    # noqa: BLE001
        return 0


def _prof_should(scheduler_output):
    if not _prof_on() or _PROF['done'] >= int(_env('R4_PF_PROF_N', '1')):
        return False
    # R4-12b 修：**引擎还在 init / 编译 / 图捕获时绝不进 TorchDispatchMode**。
    # 窗口 c12c 的教训：PF_PROF=2 的 op-timer 在 warmup 的 prefill 步里包了一层 TorchDispatchMode，
    # 让 VLLM_COMPILE 的 FX 图带着错误形状（24 行 vs 12 行）去捕获，崩在 reshape。
    try:
        import torch as _t
        if _t.cuda.is_current_stream_capturing():
            return False
        if _t._dynamo.is_compiling():
            return False
    except Exception:                                     # noqa: BLE001
        pass
    if not _S.get('ready'):                               # 驻留解锁之前 = 引擎还在 init/profile
        return False
    if _S.get('calls', 0) < int(_env('R4_PF_PROF_AFTER', '300')):
        return False
    if _prof_tokens(scheduler_output) <= 64:              # 只看 prefill 步
        return False
    _PROF['done'] += 1
    _log('[pfprof] 第 %d 次 prefill 计时（m=%d）' % (_PROF['done'], _prof_tokens(scheduler_output)))
    return True


_TIMED = None


def _timed_re():
    """只给这些算子挂 CUDA event：8 个分裂点（moe/gdn/qsa/ple/row）+ 大 GEMM + norm + 关键搬运。

    其余 aten 算子（elementwise/view/copy 之类，一步上万次）不逐个计，算进 other。名字是
    TorchDispatchMode 里的 `aten::mm.default` / `vllm::paiton_fn_gdn.default` 这种形式。
    """
    global _TIMED
    if _TIMED is None:
        import re
        _TIMED = re.compile(r'(paiton_fn_|qwen4_exp_|radiance|aten::(mm|addmm|bmm|baddbmm|linear|matmul|'
                            r'_scaled_mm|rms_norm|layer_norm|native_layer_norm|index_select|gather|'
                            r'copy_|cat|scatter)\b)')
    return _TIMED


def _prof_step_ops(runner, scheduler_output, fn, *a, **kw):
    """按算子计时的轻量版：TorchDispatchMode 只给"大算子"记 CUDA event（默认路径）。

    为什么不直接用 torch.profiler：这个 ROCm 构建里 `ProfilerActivity.CUDA` 拿不到 device 时间
    （实测 key_averages 的 self_device_time 全是 0），而 CPU 侧的记录又把一步拖到 25 s（正常 3.8 s）。
    这里只包 ~300 个算子，8K/16K 各 2 个 event，开销在几十 ms 量级。
    """
    import torch as _t
    from torch.utils._python_dispatch import TorchDispatchMode
    m = _prof_tokens(scheduler_output)
    pat = _timed_re()
    pend = []

    class _T(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            name = str(func)
            if not pat.search(name):
                return func(*args, **(kwargs or {}))
            e0 = _t.cuda.Event(enable_timing=True)
            e1 = _t.cuda.Event(enable_timing=True)
            e0.record()
            out = func(*args, **(kwargs or {}))
            e1.record()
            pend.append((name.split('.')[0], e0, e1))
            return out

    t0 = time.time()
    try:
        with _T():
            out = fn(runner, scheduler_output, *a, **kw)
    finally:
        try:
            _t.cuda.synchronize()
            agg = {}
            for name, e0, e1 in pend:
                a2 = agg.setdefault(name, {'name': name, 'count': 0, 'self_dev_us': 0.0,
                                           'dev_us': 0.0, 'self_cpu_us': 0.0})
                a2['count'] += 1
                a2['self_dev_us'] += e0.elapsed_time(e1) * 1e3
            rows = sorted(agg.values(), key=lambda r: -r['self_dev_us'])
            d = _env('R4_PF_PROF_DIR', '/cache/m1')
            path = os.path.join(d, 'r4_pf_ops_%d.json' % m)
            try:
                os.makedirs(d, exist_ok=True)
                json.dump({'m': m, 'wall_s': round(time.time() - t0, 3), 'rows': rows}, open(path, 'w'))
            except Exception as e:                   # noqa: BLE001
                _log('!!! 算子表写失败（%r）' % (e,))
            tot = sum(r['self_dev_us'] for r in rows) / 1e3
            _log('[pfprof] (op-timer) 步 m=%d 墙钟 %.2f s；计时算子合计 %.1f ms（%d 个名字 / %d 次）→ %s'
                 % (m, time.time() - t0, tot, len(rows), len(pend), path))
            for r in rows[:12]:
                _log('[pfprof]   %-46s n=%5d  %8.2f ms' % (r['name'][:46], r['count'],
                                                           r['self_dev_us'] / 1e3))
        except Exception as e:                       # noqa: BLE001
            _log('!!! op-timer 汇总失败（%r）' % (e,))
    return out


def _prof_step(runner, scheduler_output, fn, *a, **kw):
    """把一次 prefill 步包进 torch.profiler，把**按算子聚合**的 CUDA 时间写成 JSON（不导 big trace）。

    prefill 走的是 eager 后端（`compilation-config.backend=eager`），每个 aten/custom op 都会被 profiler
    记到；聚合后的名字就是 `vllm::paiton_fn_gdn` / `aten::...` 这类，正好能按类别加总。
    只在开关打开时执行，失败只打日志（仪表类原则），不影响服务。
    """
    import torch as _t
    m = _prof_tokens(scheduler_output)
    d = _env('R4_PF_PROF_DIR', '/cache/m1')
    path = os.path.join(d, 'r4_pf_ops_%d.json' % m)
    t0 = time.time()
    prof = None
    try:
        os.makedirs(d, exist_ok=True)
        from torch.profiler import profile, ProfilerActivity
        prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                       record_shapes=False, profile_memory=False, with_stack=False)
        prof.__enter__()
    except Exception as e:                               # noqa: BLE001
        _log('!!! torch.profiler 起不来（%r）→ 本步不加计时' % (e,))
        prof = None
    try:
        out = fn(runner, scheduler_output, *a, **kw)
    finally:
        if prof is not None:
            try:
                prof.__exit__(None, None, None)
                _t.cuda.synchronize()
                rows = []
                for e in prof.key_averages():
                    rows.append({'name': e.key, 'count': int(e.count),
                                 'self_dev_us': float(getattr(e, 'self_device_time_total', 0.0)),
                                 'dev_us': float(getattr(e, 'device_time_total', 0.0)),
                                 'self_cpu_us': float(getattr(e, 'self_cpu_time_total', 0.0))})
                rows.sort(key=lambda r: -r['self_dev_us'])
                json.dump({'m': m, 'wall_s': round(time.time() - t0, 3), 'rows': rows},
                          open(path, 'w'))
                tot = sum(r['self_dev_us'] for r in rows) / 1e3
                _log('[pfprof] 步 m=%d 墙钟 %.2f s；算子自耗 GPU 合计 %.1f ms（%d 项）→ %s'
                     % (m, time.time() - t0, tot, len(rows), path))
                for r in rows[:12]:
                    _log('[pfprof]   %-52s n=%6d  self %.2f ms'
                         % (r['name'][:52], r['count'], r['self_dev_us'] / 1e3))
            except Exception as e:                       # noqa: BLE001
                _log('!!! 逐算子聚合失败（%r）' % (e,))
    return out



class GpuStage:
    """跨层共享的 Paiton 暂存槽（buf A/B）。

    R4-8b 子项 2：每个槽的行数可以是"一批冷专家"的行数（`R4_PF_EBATCH` 分批），而不是整层冷专家数。
    `rows` = 每槽行数；`batching` = 是否按批（槽里只放一批）。
    """

    def __init__(self, n_cold, nchunk=4, rows=None, batching=False, slots=2):
        dev = torch.device('cuda')
        self.n = int(n_cold)
        self.rows = int(rows if rows else n_cold)
        self.batching = bool(batching)
        self.slots = int(slots)
        self.nchunk = max(1, int(nchunk))
        self.chunk = max(1, (self.rows + self.nchunk - 1) // self.nchunk)
        self.bufs = []
        R = self.rows
        _ar = None
        if _env('R4_ARENA', '0') == '1' and not self.batching:
            # R6-33：暂存块（只在 prefill 用）和 bf16 权重缓存（只在解码用）共用同一块显存。
            # 地址固定（CUDA graph 里录的缓存指针一直有效）；prefill 搬运会盖掉缓存内容，回到解码步时重新转换一遍（_arena_refresh）。
            _al = lambda v: (v + 255) // 256 * 256
            _szs = [R * pf.SZ[0], R * pf.SZ[1], R, R * pf.SZ[3], R * pf.SZ[4], R]
            _need = self.slots * sum(_al(v) for v in _szs)
            _capc = int(float(_env('R4_W8A16_CACHE_MB', '1700')) * 2 ** 20) if _env('R4_W8A16', '0') == '1' else 0
            _t = torch.empty(max(_need, _capc) + 4096, dtype=torch.uint8, device=dev)
            if _S.get('arena') is not None:
                _log('!!! R6-33：暂存槽重建，旧共用区上的缓存不再与暂存重叠（多占显存，但结果不受影响）')
            _ar = _S['arena'] = {'t': _t, 'size': int(_t.numel()), 'dirty': False, 'refresh': 0, 'ms': 0.0}
            _off = [0]

            def _cut(nb, shape, dt=torch.uint8):
                v = _t[_off[0]:_off[0] + nb]
                _off[0] += _al(nb)
                return (v if dt == torch.uint8 else v.view(dt)).view(*shape)
            for _ in range(self.slots):
                self.bufs.append(dict(
                    gu_codes=_cut(_szs[0], (R, pf.SZ[0])), gu_scales=_cut(_szs[1], (R, pf.SZ[1])),
                    gu_exp2=_cut(R, (R,), torch.int8),
                    dn_codes=_cut(_szs[3], (R, pf.SZ[3])), dn_scales=_cut(_szs[4], (R, pf.SZ[4])),
                    dn_exp2=_cut(R, (R,), torch.int8)))
            _log('R6-33：暂存块与 bf16 权重缓存共用 %.0f MiB（暂存 %.0f MiB，缓存上限 %.0f MiB）'
                 % (_t.numel() / 2 ** 20, _need / 2 ** 20, _capc / 2 ** 20))
        for _ in range(0 if _ar is not None else self.slots):
            self.bufs.append(dict(
                gu_codes=torch.empty(R, pf.SZ[0], dtype=torch.uint8, device=dev),
                gu_scales=torch.empty(R, pf.SZ[1], dtype=torch.uint8, device=dev),
                gu_exp2=torch.empty(R, dtype=torch.int8, device=dev),
                dn_codes=torch.empty(R, pf.SZ[3], dtype=torch.uint8, device=dev),
                dn_scales=torch.empty(R, pf.SZ[4], dtype=torch.uint8, device=dev),
                dn_exp2=torch.empty(R, dtype=torch.int8, device=dev)))
        # R4-8b：UVA 直转（默认关：服务里转码内核长时间读主机内存、占住 CU，Paiton prefill 内核 14→28 ms）
        self.uva = _env('R4_PF_UVA', '0') != '0'
        # R4-9 子项 0：双缓冲 v4 分块缓冲（两个块交替，H2D 与转码分别在不同流上，event 衔接）
        self.v4 = None if self.uva else [torch.empty(self.chunk * pf.V4_EXP, dtype=torch.uint8, device=dev)
                                         for _ in range(2)]
        self.dual = _env('R4_PF_STREAMS', '0') != '0'   # 1 = 转码独立流；0 = 同一条流（默认，见 R4-9 子项 0）
        self.cs2 = None                       # 转码流（双流模式第一次搬时才建）
        self.zero = None                       # R4-9 0b：1 行全零的 Paiton 槽（CPU 专家的表项指这里 → GPU 贡献 0）
        self.ev_h = [torch.cuda.Event() for _ in range(64)]
        self.ev_t = [torch.cuda.Event() for _ in range(64)]
        self.free = [torch.cuda.Event() for _ in range(2)]
        self.ev = [torch.cuda.Event() for _ in range(self.slots)]
        self.owner = [None] * self.slots
        self.evt = [None, None]      # (start, end) 计时事件

    def mib(self):
        v4 = sum(t.numel() for t in self.v4) if self.v4 else 0
        k = self.slots
        return (k * self.rows * sum(pf.SZ[:3] + pf.SZ[3:]) + k * self.rows * 2 + v4) / 2 ** 20


def _arena_refresh(side=None):
    """R6-33：共用区被 prefill 搬运盖过 → 回到解码前把 bf16 权重缓存重新转换一遍（原地写回，地址不变）。"""
    ar = _S.get('arena')
    if ar is None or not ar['dirty']:
        return
    t0 = time.perf_counter()
    cs = _S.get('cs')
    pe = ar.get('ev')
    if pe is not None and pe[2] is None:
        try:
            if pe[1].query():
                pe[2] = pe[0].elapsed_time(pe[1])  # 上一次转换在 GPU 上花的时间
        except Exception:                        # noqa: BLE001
            pe[2] = -1.0
    if cs is not None and side is None:           # 捕获中不能碰别的流（r633a：hipErrorStreamCaptureInvalidated）
        # 在途的搬运先落地（否则会把刚转换好的缓存又盖掉）。不在主机上同步（r633b：主机被挡 3.1 s，等的其实是
        # 上一步还没算完的 prefill）—— 让当前流等 copy 流上此刻的位置即可。
        _e = torch.cuda.Event()
        _e.record(cs)
        _e.wait(torch.cuda.current_stream())
    st = _S.get('w8a16_state') or {}
    items = st.get('arena_items') or ()
    if side is not None:
        with torch.cuda.stream(side):
            for w, wb in items:
                wb.copy_(w.to(torch.bfloat16))
    else:
        _e0, _e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        _e0.record()
        for w, wb in items:
            wb.copy_(w.to(torch.bfloat16))
        _e1.record()
        ar['ev'] = [_e0, _e1, None]
    stg = _S.get('stage')
    if stg is not None:
        for b in range(len(stg.owner)):
            stg.owner[b] = None                   # 暂存块里的内容已被缓存盖掉，下次 prefill 必须重搬
    ar['dirty'] = False
    ar['refresh'] += 1
    ar['ms'] += (time.perf_counter() - t0) * 1e3
    if ar['refresh'] <= 6 or ar['refresh'] % 20 == 0:
        _log('R6-33：bf16 权重缓存重新转换 %d 块（第 %d 次，主机侧 %.1f ms，累计 %.0f ms；上一次在 GPU 上 %s ms）'
             % (len(items), ar['refresh'], (time.perf_counter() - t0) * 1e3, ar['ms'],
                '%.1f' % pe[2] if pe is not None and pe[2] is not None else '?'))


def _ensure_stage(n_cold, rows=None, batching=False):
    slots = max(2, int(_env('R4_PF_SLOTS', '3'))) if batching else 2
    st = _S['stage']
    if (st is not None and st.n >= n_cold and st.rows >= int(rows or n_cold)
            and st.batching == batching and st.slots == slots):
        return st
    _S['stage'] = GpuStage(n_cold, int(_env('R4_NCHUNK', '8')), rows=rows, batching=batching, slots=slots)
    _log('暂存槽就绪：%d 行 x %d 块%s（%.0f MiB），搬运方式 = %s'
         % (n_cold, _S['stage'].slots,
            '（按批，每批最多 %d 行）' % _S['stage'].rows if batching else '',
            _S['stage'].mib(),
            'UVA 直转（无 v4 缓冲）' if _S['stage'].uva else 'v4 分块 H2D + 转码（分块 %d 行）' % _S['stage'].chunk))
    return _S['stage']


# ---------------------------------------------------------------- R4-8b 子项 2：按专家分批的暂存流水
def _pf_init():
    """全局批队列（48 层 × 每层若干批）与两个槽的事件。只在第一次分批 prefill 时建一次。"""
    if _S.get('pfq') is not None:
        return _S['pfq']
    q = []
    for l in _S['order']:
        fx = _S['layers'][l]
        if not getattr(fx, 'pf_batching', False):
            continue
        for k, (e0, e1, c0, c1, slot) in enumerate(fx.pf_batches):
            q.append((l, k, e0, e1, c0, c1, slot))
    _S['pfq'] = q
    _S['pfpos'] = {(x[0], x[1]): j for j, x in enumerate(q)}
    nsl = _S['stage'].slots
    _S['pf_ready'] = [torch.cuda.Event() for _ in range(nsl)]
    _S['pf_free'] = [torch.cuda.Event() for _ in range(nsl)]
    _S['pf_cur'] = [-1] * nsl
    _log('分批暂存队列就绪：%d 批（每层 %s 批，最大批 %d 行）'
         % (len(q), sorted({len(_S['layers'][l].pf_batches) for l in _S['order']
                            if getattr(_S['layers'][l], 'pf_batching', False)}),
            _S['stage'].rows))
    return q


def _pf_stage(j):
    """把第 j 批冷专家搬进它的槽（copy 流）。复用槽前只等"上一批已被算完"的事件。"""
    st = _S['stage']
    q = _S['pfq']
    l, k, e0, e1, c0, c1, slot = q[j]
    if _S['cs'] is None:
        _S['cs'] = torch.cuda.Stream()
    cs = _S['cs']
    if _S['pf_cur'][slot] >= 0:
        cs.wait_event(_S['pf_free'][slot])
    fx = _S['layers'][l]
    buf = st.bufs[slot]
    n = c1 - c0
    done = None
    if n:
        if st.uva:
            r4.transcode([fx.hp[key]['ptr'] + c0 * sz for key, sz in zip(_V4K, pf.SZ_V4)],
                         [buf['gu_codes'].data_ptr(), buf['gu_scales'].data_ptr(), buf['gu_exp2'].data_ptr(),
                          buf['dn_codes'].data_ptr(), buf['dn_scales'].data_ptr(), buf['dn_exp2'].data_ptr()],
                         n, src_stride=list(pf.SZ_V4), dst_stride=list(pf.SZ), stream=cs.cuda_stream)
        else:
            done = _stage_rows(fx, buf, c0, c1, cs)
    _S['pf_ready'][slot].record(done if done is not None else cs)
    _S['pf_cur'][slot] = j


def _pf_wait(j, cur):
    """等第 j 批到齐（按需补搬）。"""
    slot = _S['pfq'][j][6]
    if _S['pf_cur'][slot] != j:
        _pf_stage(j)
    cur.wait_event(_S['pf_ready'][slot])


def _pf_release(cur):
    """整层最后一块算完：所有槽都可以给下一层复用了。"""
    for e in _S['pf_free']:
        e.record(cur)


def _timing_on():
    return _env('R4_TIMING', '1') != '0'


def _ev_layer(l):
    t = _S['timing']
    if l not in t:
        t[l] = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True))
    return t[l]


def _ev_copy(l):
    c = _S['cev']
    if l not in c:
        c[l] = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
    return c[l]


def _flush_timing(tag='prefill', m=None):
    if not _timing_on():
        return
    try:
        _flush_timing1(tag, m)
    except Exception as e:
        _log('计时汇总失败（忽略）：%r' % (e,))
        _S['flush'] = {}


def _flush_timing1(tag='prefill', m=None):
    f = _S['flush']
    if not f.get('n'):
        return
    torch.cuda.synchronize()
    n = f['n']
    wait = sum(_S['timing'][l][0].elapsed_time(_S['timing'][l][1]) for l in f['layers'] if l in _S['timing'])
    kern = sum(_S['timing'][l][0].elapsed_time(_S['timing'][l][2]) for l in f['layers'] if l in _S['timing'])
    cps = [_S['cev'][l][0].elapsed_time(_S['cev'][l][1]) for l in f['layers'] if l in _S['cev']]
    cp = sum(cps) / len(cps) if cps else 0.0
    _log('## %s m=%s 层=%d：每层 MoE=%.2f ms（其中等数据 %.2f + 内核 %.2f），copy 阶段 %.2f ms，H2D %.1f MiB/层'
         % (tag, m if m is not None else f.get('m'), n, kern / n, wait / n, (kern - wait) / n, cp,
            f.get('bytes', 0) / max(n, 1) / 2 ** 20))
    _S['flush'] = {}


def _flush_begin(m):
    if not _timing_on():
        return
    _S['flush'] = {'n': 0, 'layers': [], 'bytes': 0, 'm': m}


class FnxExperts(nn.Module):
    """一层：Paiton 热池 + v4 主机冷池 + Paiton prefill/解码内核 + A2 邮箱冷专家。"""

    def __init__(self, n_local, fmt, max_tokens, top_k, tier=None):
        super().__init__()
        M, g = grouped()
        self.n = int(n_local)
        self.maxT = int(max_tokens)
        self.top_k = int(top_k)
        self.smode = int(fmt.get('smode', 0))
        self.contract = g.manifest.get('contract', '')
        self.y_dtype = torch.float32 if self.contract.endswith('-v1') else torch.bfloat16
        self.amode = int(os.environ.get('PAITON_FN_MOE_AMODE', fmt.get('amode', 0)))
        self.fmt_id = M.fmt(int(fmt['bits_gu']), self.smode)
        self.fmt_dn = M.fmt(int(fmt['bits_dn']), self.smode)
        self.fmt_gu = self.fmt_id | (M.AROW if self.amode else 0)
        self.fmt_pgu = self.fmt_id | (M.AROW if self.amode else 0)
        self.levels_gu = [int(v) for v in fmt.get('table_gu', pf.LEVELS)]
        self.levels_dn = [int(v) for v in fmt.get('table_dn', pf.LEVELS)]
        self.ready = False
        self.l = None
        self.tier = tier
        self.hot_rows = {}       # local slot -> 热池行
        self.cold_rows = {}      # local slot -> 暂存行
        self.hp = {}
        self.tab_dec = self.tab_pre = None
        self.tab_dev = [None, None, None, None]   # 设备：dec / pre0 / pre1 / pre2（表池切片）
        self.tabs_h = [None, None, None, None]   # 主机镜像（numpy [n,128]，128 B 一条 ExpertSrc）
        self.entry_tmpl = None                # 条目的非指针部分模板（三个指针区之外都一样）
        self.tab_pooled = False
        self.tab_base = None                  # 本层三张表在表池里的起始行号
        self._hb = self._sb = None             # 指针基址缓存（装载期一次）
        self._h6 = {}                          # 槽 -> 六段热池指针（按槽缓存）
        self._slot_h_p = self._hidx_p = None    # A2 表的两条 ctypes 指针（缓存，别每轮 data_as）
        self.loc_dec = None
        # R4-4b 自适应驻留（提升/降级）：静态热行 + 备用槽
        self.hot_slot = {}
        self.hot_mask = None
        self.res_h_row = None         # [512] bool 驻留位图的主机镜像行（设备由 flush 整块刷新）
        self.scores = np.zeros(NE, dtype=np.float32)
        self.dirty = False

    # ---------------------------------------------------------------- 装载
    def load_fnq(self, t, local_ids, threads=16):
        _ensure_exec()
        tier = self.tier or {}
        slot = tier.get('layer', None)
        if slot is None:                       # MTP/无 tier：按注册顺序取一个空闲层槽
            slot = 0
            while slot in _S['layers']:
                slot += 1
            _log('load_fnq 没拿到 tier.layer，按顺序用层槽 %d' % slot)
        self.l = int(slot)
        self.local_ids = [int(e) for e in local_ids]
        self.n = len(self.local_ids)
        dev = torch.device('cuda')
        # ---- 热集合：按该层的路由频率取前 N
        nhot = int(_env('R4_HOT_LAYER', '0')) or \
            max(1, int(float(_env('FNX_HOT_GIB', '16')) * 2 ** 30 / 48 / 1925122))
        order = None
        try:
            d = json.load(open(_env('R4_ROUTING_JSON', '/models/ck/common/routing-counts.json')))
            hits = np.array(d['calib_1M']['hits'], dtype=np.int64)[self.l]
            order = np.argsort(-hits)
        except Exception as e:
            _log('routing counts 不可用（%r）：热集合退化成前 %d 个 local id' % (e, nhot))
        # R4-5b：热池 nhot 行，任意热专家都可被"交换"出去（逆转码 + 主机行对调），所以不需要
        # 额外的主机 v4 副本、也不需要固定数量的交换槽 → 换入次数不受限（只受每步预算限制）。
        hot_global = set(int(e) for e in (order[:nhot] if order is not None
                                          else self.local_ids[:nhot]))
        self.hot_local = [i for i, e in enumerate(self.local_ids) if e in hot_global]
        self.cold_local = [i for i, e in enumerate(self.local_ids) if e not in hot_global]
        # R4-9 子项 0b：冷列表按路由频率**降序**排（最热的冷专家在前），这样"最冷的 FRAC"就是主机池末尾
        # 连续的一段行 —— 暂存只要搬 [0, n_keep) 这一整段，不用逐专家 gather。
        self.cold_sorted = order is not None
        if self.cold_sorted:
            self.cold_local.sort(key=lambda i: (-int(hits[self.local_ids[i]]), i))
        nh, nc = len(self.hot_local), len(self.cold_local)
        self.n_hot, self.n_cold = nh, nc
        self.hot_rows = {i: r for r, i in enumerate(self.hot_local)}
        self.cold_rows = {i: r for r, i in enumerate(self.cold_local)}
        self.local_index = {e: i for i, e in enumerate(self.local_ids)}
        self.cold_row_of = {self.local_ids[i]: self.cold_rows[i] for i in self.cold_local}
        self.row_expert = {self.cold_rows[i]: self.local_ids[i] for i in self.cold_local}
        self.hot_slot = {}                          # 全局专家 -> 热池槽（会随交换变动）
        self.hot_mask = np.zeros(NE, dtype=bool)    # 当前哪些全局专家是热的
        # ---- R4-11 子项 1：按静态频次跳过"最冷的 FRAC × 512 个专家"（只跳冷的；热池里的照算不跳）
        #      冷列表按频率降序 → 最冷的就是末尾连续的 n_skip 行；暂存只要搬 [0, n_keep) 这一整段。
        self.skip_frac = max(0.0, float(_env('R4_SKIP_COLD_FRAC', '0')))
        self.skip_w = max(0.0, float(_env('R4_SKIP_COLD_W', '0')))
        self.skip_renorm = _env('R4_SKIP_RENORM', '1') != '0'
        n_skip = 0
        if self.skip_frac > 0:
            if not self.cold_sorted:
                _log('!!! layer %d：没有 routing-counts，无法按频率挑最冷的 %.0f%%，跳过开关关闭'
                     % (self.l, self.skip_frac * 100))
            else:
                n_skip = min(nc, max(0, int(round(self.skip_frac * NE))))
        self.n_hist = _env('R4_HIST', '1') == '1'
        self.n_skip = n_skip
        self.skip_set = set()                       # local 槽下标（不是全局 id）
        self.skip_rows = {}
        for r in range(nc - n_skip, nc):
            i = self.cold_local[r]
            self.skip_set.add(i)
            self.skip_rows[r] = i
        self.skip_m_d = None                        # [512] bool：全局 id -> 跳过（设备，权重掩码用）
        self.skip_m_f = None                        # 同一份的 float（直方图掩码用：1 = 跳过）
        self.cold_m_d = None                        # [512] bool：全局 id -> 冷（W 门限只对冷专家生效）
        if n_skip:
            eids = [self.local_ids[i] for i in self.skip_set]
            m = np.zeros(NE, dtype=bool)
            m[eids] = True
            self.skip_m_d = torch.from_numpy(m).to(dev)
            self.skip_m_f = torch.from_numpy(m.astype(np.float32)).to(dev)
        if self.skip_w > 0:
            cm = np.zeros(NE, dtype=bool)
            for i in self.cold_local:
                cm[self.local_ids[i]] = True
            self.cold_m_d = torch.from_numpy(cm).to(dev)
        # ---- fnq -> v4（GPU）
        t0 = time.time()
        v4 = v4_from_fnq(t, self.n, chunk=int(_env('R4_REPACK_CHUNK', '8')))
        t_rep = time.time() - t0
        # ---- 热池：v4 行 -> Staging -> 转码 -> 只留 Paiton 槽（丢掉 v4/ge/de 省 1 倍显存）
        ih = torch.tensor(self.hot_local, device=dev, dtype=torch.long)
        st = pf.Staging(nh, dev)
        for k, off, sz in (('gw', pf.OFF_V4[0], pf.SZ_V4[0]), ('gs', pf.OFF_V4[1], pf.SZ_V4[1]),
                           ('dw', pf.OFF_V4[3], pf.SZ_V4[3]), ('ds', pf.OFF_V4[4], pf.SZ_V4[4])):
            st.v4.view(nh, pf.V4_EXP)[:, off:off + sz] = v4[k].index_select(0, ih)
        st.ge.copy_(v4['ge'].index_select(0, ih))
        st.de.copy_(v4['de'].index_select(0, ih))
        st.transcode(nh)
        torch.cuda.synchronize()
        self.hot_pool = {'gu_codes': st.gu_codes, 'gu_scales': st.gu_scales, 'gu_exp2': st.gu_exp2,
                         'dn_codes': st.dn_codes, 'dn_scales': st.dn_scales, 'dn_exp2': st.dn_exp2}
        del st
        torch.cuda.empty_cache()
        # ---- 冷池：主机 pinned（六段依次排开 = segment-major，A2 按整块注册）
        # R5-1：R4_POOL_THP=1 → 冷池走 2 MB 大页（mmap+MADV_HUGEPAGE+hipHostRegister；失败自动退回 hipHostMalloc）。
        # 冷专家 1.9 MB/个、随机访问，4 KB 页时一个专家 ≈475 个 TLB 项；大页后是 1 个。
        _thp = _env('R4_POOL_THP', '0') == '1'
        # R6-4：冷池 NUMA 化。R4_COLD_NUMA=1 时把这块池按 R4_COLD_NUMA_FRAC（默认 0.57）分给 node0/node1，
        # 并告诉 A2 内核"每行在哪个节点"（分派时只给本节点的线程组）。
        _numa = _env('R4_COLD_NUMA', '0') == '1'
        _frac = float(_env('R4_COLD_NUMA_FRAC', '0.57'))
        # R13 P0：PAITON_FN_R4_POOL_NODE=0 → 冷池整块 mbind 到 guest node0（MPOL_BIND），
        # 不调 cold_set_numa、不改 row_node（冷线程分派保持原样）。空 = 完全原行为。
        _pool_node = _env('R4_POOL_NODE', '')
        _bind0 = _pool_node == '0' and not _numa and _r13_pin_register_shim()
        _pbytes = max(nc * pf.V4_EXP, 1)
        if _bind0:
            # 补到 4 KiB 页边界：frac0=1.0 时 split == n，第二段长度 0 被 _alloc_numa 跳过。
            _pbytes = ((_pbytes + 4095) // 4096) * 4096
        self.hp_block = _r15_pool_take(self.l, _pbytes, _numa or _bind0) or pf.Pinned(_pbytes, thp=_thp,
                                  node_split=((_frac, 0, 1) if _numa else
                                              ((1.0, 0, 1) if _bind0 else None)))
        if _numa:
            split = int(self.hp_block.n * _frac)
            self.row_node = np.zeros(nc, dtype=np.int32)
            for r in range(nc):
                off_r = r * pf.V4_EXP
                self.row_node[r] = 0 if off_r < split else 1
            _log('layer %d：冷池 NUMA 分池（%.0f%% 在 node0，%d/%d 个专家在 node1，%.0f MiB）'
                 % (self.l, 100 * _frac, int(self.row_node.sum()), nc, self.hp_block.n / 2 ** 20))
            try:
                lib = _lib_gcpu()
                lib.cold_set_numa.argtypes = [C.c_int]
                lib.cold_set_node_map.argtypes = [C.POINTER(C.c_int), C.c_int]
                lib.cold_set_numa(1)
                lib.cold_set_node_map(self.row_node.ctypes.data_as(C.POINTER(C.c_int)), int(nc))
            except Exception as e:                   # noqa: BLE001
                _log('!!! cold_set_node_map 失败（%r）→ 退回单池' % (e,))
                os.environ['PAITON_FN_R4_COLD_NUMA'] = '0'
        elif _pool_node == '0':
            self.row_node = None
            _bound = _bind0 and getattr(self.hp_block, 'numa', None) is not None
            if not _bound and (_bind0 or not _R13POOL['fail_logged']):
                _log('!!! 冷池绑 node0 失败 layer=%d（%.0f MiB，退回原路径）'
                     % (self.l, self.hp_block.n / 2 ** 20))
                _R13POOL['fail_logged'] = True
            if _bind0 and not _bound:
                _R13POOL['shim'] = False      # 一层失败后不再重试，避免失败路径的 mmap 泄漏累积
            _r13pool_note(_bound, self.hp_block.n)
        else:
            self.row_node = None
        if _thp and getattr(self.hp_block, 'numa', None) is None:
            try:
                got = self.hp_block.thp_bytes()
            except Exception as e:                       # noqa: BLE001
                got = -1
                _log('!!! THP 诊断读不到（%r）' % (e,))
            _log('layer %d：冷池 %s（THP %s，%.0f MiB 中 %.0f MiB 在大页上）'
                 % (self.l, '大页' if self.hp_block.thp else '退回 hipHostMalloc',
                    'on' if self.hp_block.thp else 'off', self.hp_block.n / 2 ** 20,
                    (max(got, 0)) / 2 ** 20))
        ic = torch.tensor(self.cold_local, device=dev, dtype=torch.long)
        off = 0
        hbase = _iaddr(self.hp_block.ptr)
        for k, sz in zip(_V4K, pf.SZ_V4):
            n = nc * sz
            self.hp[k] = {'ptr': hbase + off,
                          'np': self.hp_block.np[off:off + n].reshape(nc, sz),
                          'off': off}
            src = v4[k].index_select(0, ic).cpu().contiguous().numpy()
            self.hp[k]['np'][:] = src.view(np.uint8).reshape(nc, sz)
            off += n
        del v4
        torch.cuda.empty_cache()
        # ---- exp2 字节（表项用，与转码写进暂存槽的值同源）
        self.exp2_gu = t['gu_exp2'].view(torch.int8).cpu().numpy().astype(np.int8)
        self.exp2_dn = t['dn_exp2'].view(torch.int8).cpu().numpy().astype(np.int8)
        # ---- A2 注册（slot_h/hidx 按全局专家 id 索引）
        self.slot_h_np = np.full(NE, -1, dtype=np.int32)
        for i in self.hot_local:
            self.slot_h_np[self.local_ids[i]] = self.hot_rows[i]
        for i in self.skip_set:                    # R4-11：跳过的专家对 A2 报"已在热槽"（0 号槽）
            # A2 的 gcpu_process 只看 `slot_h[e] < 0` 判断冷；报 >= 0 就既不排 CPU 冷活、也不会出现
            # hidx<0 的"坏行"计数。GPU 侧不靠 slot_h：plan 用 loc_map（这些专家仍是 -1 → 不算）。
            self.slot_h_np[self.local_ids[i]] = 0
        self.hidx_np = np.full(NE, -1, dtype=np.int32)
        for i in self.cold_local:
            self.hidx_np[self.local_ids[i]] = self.cold_rows[i]
        self.slot_d = torch.from_numpy(self.slot_h_np).to(dev)
        _lib_gcpu().exec_set_layer.argtypes = ([C.c_int] + [C.c_void_p] * 7
                                              + [C.POINTER(C.c_int)] + [C.c_void_p] * 6
                                              + [C.POINTER(C.c_int), C.c_int])
        r = _lib_gcpu().exec_set_layer(
            self.l, None, None, None, None, None, None, C.c_void_p(self.slot_d.data_ptr()),
            self.slot_h_np.ctypes.data_as(C.POINTER(C.c_int)),
            self.hp['gw']['ptr'], self.hp['gs']['ptr'], self.hp['ge']['ptr'],
            self.hp['dw']['ptr'], self.hp['ds']['ptr'], self.hp['de']['ptr'],
            self.hidx_np.ctypes.data_as(C.POINTER(C.c_int)), nc)
        if r:
            _log('exec_set_layer(%d) = %d' % (self.l, r))
        # ---- R4-9 子项 0b：最冷的 R4_PF_CPU_FRAC 部分**不搬**，交给 CPU（排在跳过段之前的那一段）
        frac = float(_env('R4_PF_CPU_FRAC', '0.0'))
        self.n_cpu = 0
        self.cpu_set = set()
        self.cpu_rows = {}
        if frac > 0 and nc - n_skip > 0:
            if not self.cold_sorted:
                _log('!!! layer %d：没有 routing-counts，无法按频率挑最冷的 %.0f%%，CPU 分担关闭'
                     % (self.l, frac * 100))
            else:
                self.n_cpu = max(0, min(nc - n_skip - 1, int(round(frac * (nc - n_skip)))))
                for r in range(nc - n_skip - self.n_cpu, nc - n_skip):
                    i = self.cold_local[r]
                    self.cpu_set.add(i)
                    self.cpu_rows[i] = r
                if self.n_cpu:
                    _log('layer %d：最冷的 %d/%d 个冷专家交给 CPU（主机行 %d..%d），prefill 不搬'
                         % (self.l, self.n_cpu, nc - n_skip, nc - n_skip - self.n_cpu, nc - n_skip - 1))
        self.n_keep = nc - self.n_cpu - n_skip
        self.cpu_ok = bool(self.n_cpu)          # CPU 用时超过同层 GPU 时自动置 False（退回全 GPU）
        self._idp = None
        # ---- R4-8b 子项 2：按专家分批的暂存计划（e_lo/e_hi 逐批算，暂存环只放 2 批）
        eb = max(1, int(_env('R4_PF_EBATCH', '1')))
        E = max(1, (self.n + eb - 1) // eb)
        self.pf_batches = []
        self.pf_row = {}
        for k in range(eb):
            e0, e1 = k * E, min(self.n, (k + 1) * E)
            if e0 >= e1:
                break
            colds = [i for i in range(e0, e1) if i in self.cold_rows]
            c0 = self.cold_rows[colds[0]] if colds else 0
            c1 = (self.cold_rows[colds[-1]] + 1) if colds else 0
            slot = len(self.pf_batches) % max(2, int(_env('R4_PF_SLOTS', '3')))
            self.pf_batches.append((e0, e1, c0, c1, slot))
            for i in colds:
                self.pf_row[i] = (slot, self.cold_rows[i] - c0)
        if not self.pf_batches:                       # 没有冷专家：一个空批
            self.pf_batches = [(0, self.n, 0, 0, 0)]
        self.pf_batching = len(self.pf_batches) > 1 and not self.n_cpu and not self.n_skip
        if (self.n_cpu or self.n_skip) and len(self.pf_batches) > 1:
            _log('layer %d：%s打开时不分批（暂存整层 [0,%d) 行）'
                 % (self.l, 'CPU 分担' if self.n_cpu else '跳过冷专家', self.n_keep))
        rows = max(1, max(b[3] - b[2] for b in self.pf_batches)) if self.pf_batching else max(1, self.n_keep)
        # ---- 暂存槽（跨层共享；分批时每槽只放一批，行数 = 最大批的冷专家数）
        _ensure_stage(max(1, self.n_keep), rows=rows, batching=self.pf_batching)
        # ---- loc_map：解码用（冷 = -1）；prefill 用 moe.py 传进来的 expert_map（本 rank 全本地）
        #      主机镜像 = 整块 pinned [64,512] 的第 l 行 → flush 时一次整块异步 H2D 覆盖所有层
        lm = np.full(NE, -1, dtype=np.int32)
        for i, e in enumerate(self.local_ids):
            if i in self.hot_rows:
                lm[e] = i
        la = _loc_all()
        self.loc_np = la['np'][self.l]              # 主机镜像（pinned 行）
        self.loc_np[:] = lm
        self.loc_dec = la['d'][self.l]              # 设备行视图（图里捕获的就是它的地址）
        # ---- ExpertSrc 表（解码一张 + 每块暂存各一张）：设备侧用"64 层 x 3 张合一"的表池
        pool = _tab_pool(self.n)
        self.tab_pooled = (pool['n'] == self.n)
        if self.tab_pooled:
            self.tab_base = tuple((self.l * 4 + k) * self.n for k in range(4))
        else:
            _S['has_own_tab'] = True
            _log('!!! layer %d：局部专家数 %d != 表池 %d → 本层自备表，走逐条同步写（会慢）'
                 % (self.l, self.n, pool['n']))
        if (self.n_cpu or self.n_skip) and _S['stage'].zero is None:
            # 供 CPU 专家 / R4-11 跳过的专家使用的一行全零 Paiton 槽（GPU 侧贡献恰为 0）
            dev2 = torch.device('cuda')
            _S['stage'].zero = {
                'gu_codes': torch.zeros(1, pf.SZ[0], dtype=torch.uint8, device=dev2),
                'gu_scales': torch.zeros(1, pf.SZ[1], dtype=torch.uint8, device=dev2),
                'gu_exp2': torch.zeros(1, dtype=torch.int8, device=dev2),
                'dn_codes': torch.zeros(1, pf.SZ[3], dtype=torch.uint8, device=dev2),
                'dn_scales': torch.zeros(1, pf.SZ[4], dtype=torch.uint8, device=dev2),
                'dn_exp2': torch.zeros(1, dtype=torch.int8, device=dev2)}
        nsl = _S['stage'].slots if _S['stage'] else 2
        raw = [self._tab_bytes('dec')] + [self._tab_bytes(k) for k in range(nsl)]
        for k in range(len(raw)):
            a = np.frombuffer(raw[k], dtype=np.uint8).reshape(self.n, 128).copy()
            self.tabs_h[k] = a
            dv = _tab_slice(pool, self.l, k) if self.tab_pooled else \
                torch.zeros(self.n, 128, dtype=torch.uint8, device=dev)
            self.tab_dev[k] = dv
            dv.copy_(torch.from_numpy(a))                  # 装载期：可分页同步拷贝，一次性，不敏感
        self.tab_dec = self.tab_dev[0]
        self.tab_pre = [self.tab_dev[1 + i] for i in range(max(2, len(raw) - 1))]
        self.entry_tmpl = self.tabs_h[0].copy()
        self.tab_async = self.tab_pooled
        _ptr_offsets()
        _tabstg()
        _stg_begin()
        self._ptr_bases()
        self._slot_h_p = self.slot_h_np.ctypes.data_as(C.POINTER(C.c_int))
        self._hidx_p = self.hidx_np.ctypes.data_as(C.POINTER(C.c_int))
        # loc 的初值也要进设备（第一轮跟踪前 loc_dec 就得是对的）
        self.loc_dec.copy_(torch.from_numpy(lm))
        self.scores = np.zeros(NE, dtype=np.float32)
        self.res_h_row = _res_h()['np'][self.l]     # 驻留位图的主机镜像行
        for i in self.hot_local:                    # 初始热集
            e = self.local_ids[i]
            self.hot_slot[e] = self.hot_rows[i]
            self.hot_mask[e] = True
        self.res_h_row[:] = self.hot_mask
        if _S.get('res_dev') is not None:           # 设备位图已建过：这一行也补上
            _S['res_dev'][self.l].copy_(torch.from_numpy(np.ascontiguousarray(self.hot_mask)))
        if _env('R4_RES', '1') != '0':
            _S['res_on'] = True
            if _S.get('x1') is None:          # 交换用的两个设备临时区：装载期就分配，别落进图捕获的私有池
                _S['x1'] = torch.empty(pf.V4_EXP, dtype=torch.uint8, device=dev)
                _S['x2'] = torch.empty(pf.V4_EXP, dtype=torch.uint8, device=dev)
        self.ready = True
        _S['layers'][self.l] = self
        if self.l == 0 and _mb_trace_on():          # R5-6：第一层装载时打开邮箱时间线（只一次）
            try:
                mb_trace_enable()
            except Exception as _e:                # noqa: BLE001
                    _log('!!! 邮箱时间线打不开（%r）' % (_e,))
        _S['order'] = sorted(_S['layers'].keys())
        _S['pos'] = {l: p for p, l in enumerate(_S['order'])}
        _r15_layer_done(self.l)
        _log('layer %d：热 %d（可交换）/ 冷 %d（池 %.0f MiB，冷 %.0f MiB pinned；v4 repack %.1fs）'
             '；跳过最冷 %d 个%s；暂存 %.0f MiB/层%s'
             % (self.l, nh, nc, nh * 1925122 / 2 ** 20, nc * pf.V4_EXP / 2 ** 20, t_rep,
                self.n_skip,
                ('（W=%.3g）' % self.skip_w) if self.skip_w > 0 else '',
                self.n_keep * pf.V4_EXP / 2 ** 20,
                '；按 %d 批（每批冷 %s 个）' % (len(self.pf_batches),
                                             [b[3] - b[2] for b in self.pf_batches])
                if self.pf_batching else '；整层一次'))

    def _tab_bytes(self, mode):
        """整张 ExpertSrc 表的字节（n*128）。mode: 'dec' = 冷走行 0 占位（loc_map=-1 时不会被用）；
        0/1 = 冷走暂存块 A/B。装载期建一次，之后只在主机镜像里改条目。"""
        M, g = grouped()
        lut_gu = M.lut_dwords(self.levels_gu)
        lut_dn = M.lut_dwords(self.levels_dn)
        hp = self.hot_pool
        gu0, gs0 = hp['gu_codes'].data_ptr(), hp['gu_scales'].data_ptr()
        dn0, ds0 = hp['dn_codes'].data_ptr(), hp['dn_scales'].data_ptr()
        buf = _S['stage'].bufs[mode] if mode != 'dec' else None
        tab = (M.ExpertSrc * self.n)()
        for i in range(self.n):
            e = self.local_ids[i]
            if i in self.hot_rows:
                r = self.hot_rows[i]
                gu_c, gu_s = gu0 + r * pf.SZ[0], gs0 + r * pf.SZ[1]
                dn_c, dn_s = dn0 + r * pf.SZ[3], ds0 + r * pf.SZ[4]
            elif buf is None:
                gu_c, gu_s = gu0, gs0
                dn_c, dn_s = dn0, ds0
            elif i in getattr(self, 'cpu_set', ()):      # 0b：CPU 专家 → 指向全零行（GPU 侧贡献恰为 0）
                z = _S['stage'].zero
                gu_c, gu_s = z['gu_codes'].data_ptr(), z['gu_scales'].data_ptr()
                dn_c, dn_s = z['dn_codes'].data_ptr(), z['dn_scales'].data_ptr()
            elif i in getattr(self, 'skip_set', ()):     # R4-11：跳过的冷专家 → 全零行（不搬、GPU 贡献 0）
                z = _S['stage'].zero
                gu_c, gu_s = z['gu_codes'].data_ptr(), z['gu_scales'].data_ptr()
                dn_c, dn_s = z['dn_codes'].data_ptr(), z['dn_scales'].data_ptr()
            elif getattr(self, 'pf_batching', False):
                # 分批：每个冷专家只属于自己的那一批 → 在自己的槽里有固定行号（表是静态的，
                # 每批只被 e_lo/e_hi 范围内的内核读，所以别的批的条目指向哪个槽都无人读）
                slot, r = self.pf_row[i]
                b2 = _S['stage'].bufs[slot]
                gu_c = b2['gu_codes'].data_ptr() + r * pf.SZ[0]
                gu_s = b2['gu_scales'].data_ptr() + r * pf.SZ[1]
                dn_c = b2['dn_codes'].data_ptr() + r * pf.SZ[3]
                dn_s = b2['dn_scales'].data_ptr() + r * pf.SZ[4]
            else:
                r = self.cold_rows[i]
                gu_c = buf['gu_codes'].data_ptr() + r * pf.SZ[0]
                gu_s = buf['gu_scales'].data_ptr() + r * pf.SZ[1]
                dn_c = buf['dn_codes'].data_ptr() + r * pf.SZ[3]
                dn_s = buf['dn_scales'].data_ptr() + r * pf.SZ[4]
            e2g, e2d = int(self.exp2_gu[e]), int(self.exp2_dn[e])
            for proj, cptr, sptr, e2, lut, f in (('gate_up', gu_c, gu_s, e2g, lut_gu, self.fmt_gu),
                                                 ('down', dn_c, dn_s, e2d, lut_dn, self.fmt_dn)):
                p = getattr(tab[i], proj)
                p.codes, p.scales = cptr, sptr
                p.lut[:] = lut
                p.exp2 = e2
                p.fmt = f
        return bytes(tab)

    # ---------------------------------------------------------------- 自适应驻留（R4-4b）
    def _entry_bytes_at(self, i, gu_c, gu_s, dn_c, dn_s):
        """local 槽 i 的一条 ExpertSrc（128 字节），四个指针由调用者给（热池行或暂存行）。"""
        M, g = grouped()
        lut_gu = M.lut_dwords(self.levels_gu)
        lut_dn = M.lut_dwords(self.levels_dn)
        e = self.local_ids[i]
        e2g, e2d = int(self.exp2_gu[e]), int(self.exp2_dn[e])
        tab = (M.ExpertSrc * 1)()
        for proj, cb, sb, e2, lut, f in (('gate_up', gu_c, gu_s, e2g, lut_gu, self.fmt_gu),
                                         ('down', dn_c, dn_s, e2d, lut_dn, self.fmt_dn)):
            p = getattr(tab[0], proj)
            p.codes, p.scales = cb, sb
            p.lut[:] = lut
            p.exp2 = e2
            p.fmt = f
        return bytes(tab)

    def _ptr_bases(self):
        """热池 / 两个暂存块的四个数据指针基址（装载期缓存，交换时只做加法——省掉每轮 24x4 次 data_ptr()）。"""
        if self._hb is None or self._stg_obj is not _S['stage']:      # 暂存块被换过（更大的冷池）→ 重算
            self._stg_obj = _S['stage']
            hp = self.hot_pool
            self._hb = (hp['gu_codes'].data_ptr(), hp['gu_scales'].data_ptr(),
                        hp['dn_codes'].data_ptr(), hp['dn_scales'].data_ptr())
            self._sb = []
            for b in range(_S['stage'].slots if _S['stage'] else 2):
                buf = _S['stage'].bufs[b]
                self._sb.append((buf['gu_codes'].data_ptr(), buf['gu_scales'].data_ptr(),
                                 buf['dn_codes'].data_ptr(), buf['dn_scales'].data_ptr()))
            self._h6 = {}
        return self._hb, self._sb

    def _hot_ptrs(self, row):
        hb = self._ptr_bases()[0]
        return (hb[0] + row * pf.SZ[0], hb[1] + row * pf.SZ[1],
                hb[2] + row * pf.SZ[3], hb[3] + row * pf.SZ[4])

    def _stage_ptrs(self, b, row):
        sb = self._ptr_bases()[1][b]
        return (sb[0] + row * pf.SZ[0], sb[1] + row * pf.SZ[1],
                sb[2] + row * pf.SZ[3], sb[3] + row * pf.SZ[4])

    def _entry_bytes(self, i, row):
        return self._entry_bytes_at(i, *self._hot_ptrs(row))

    def _put(self, tab, i, data):
        """可分页 H2D + 隐式同步（旧路径，只给 R4_SYNC_TABLES=1 的对照与兜底用）。"""
        tab[i] = torch.frombuffer(bytearray(data), dtype=torch.uint8).to(tab.device)

    def _set_entry(self, i, row):
        """同步版：dec 表第 i 条指向热池行 row（一次可分页 H2D，会等整个流）。"""
        self._put(self.tab_dec, i, self._entry_bytes(i, row))

    def _mirror_rows(self, i_in, i_out, slot, r):
        """把这次交换影响的 6 条 ExpertSrc 写进**主机镜像**，返回 [6][128] 字节（快路径与同步路径共用）。

        一条 ExpertSrc 只有四个指针随目标变（热槽 / 暂存行 / 热池行 0），其余字段由装载期的模板给出，
        所以这里只做：拷一行模板 + 打 4 个指针 + 写镜像（纯主机内存操作，~7 µs/交换）。
        顺序固定：(dec,i_in) (dec,i_out) (pre0,i_in) (pre0,i_out) (pre1,i_in) (pre1,i_out)。
        """
        poff = _ptr_offsets()
        tmpl = self.entry_tmpl
        p_hot = self._hot_ptrs(slot)
        p_zero = self._hot_ptrs(0)          # dec 表里被换出的那条指向热池行 0（loc_map=-1 用不到）
        p_s0, p_s1 = self._stage_ptrs(0, r), self._stage_ptrs(1, r)
        rows = [(0, i_in, p_hot), (0, i_out, p_zero),
                (1, i_in, p_hot), (1, i_out, p_s0),
                (2, i_in, p_hot), (2, i_out, p_s1)]
        if len(self.tabs_h) > 3 and len(self._ptr_bases()[1]) > 2:
            p_s2 = self._stage_ptrs(2, r)
            rows += [(3, i_in, p_hot), (3, i_out, p_s2)]
        rows = tuple(rows)
        out = []
        for k, i, ptrs in rows:
            row = tmpl[i].copy()
            for o, v in zip(poff, ptrs):
                struct.pack_into('<Q', row, o, v)
            self.tabs_h[k][i] = row
            out.append((k, i, row))
        return out

    def _stage_rows(self, i_in, i_out, slot, r):
        """镜像 + pinned 暂存：不碰设备、不 sync（本轮末由 flush_tables 一次写进设备表）。"""
        st = _tabstg()
        if st['n'] + 6 > st['cap']:
            raise RuntimeError('表暂存满了（%d 行）：本轮脏条目超出容量' % st['cap'])
        rows = self._mirror_rows(i_in, i_out, slot, r)
        hpn, ipn = st['hpnv'], st['ipnv']
        base, n = self.tab_base, st['n']
        for (k, i, row) in rows:
            gi = int(base[k]) + i
            at = st['row_of'].get(gi)
            if at is None:
                at = n
                st['row_of'][gi] = at
                ipn[at] = gi
                n += 1
            hpn[at] = row
        st['n'] = n
        if self.l not in st['dseen']:
            st['dseen'][self.l] = True
            st['layers'].append(self.l)

    def _rev(self, src6, dst6, n, stream):
        _xfer_args()
        """Paiton -> v4（R4-5b 的逆内核，libr4.so 里的 transcode_paiton_to_v4）。"""
        if not _S.get('rev_ok'):
            L = r4.lib()
            V = C.c_void_p
            L.transcode_paiton_to_v4.argtypes = [C.POINTER(V), C.POINTER(C.c_long), C.POINTER(V),
                                                C.POINTER(C.c_long), C.c_int, V]
            L.transcode_paiton_to_v4.restype = C.c_int
            _S['rev_ok'] = True
        a = (C.c_void_p * 6)(*src6)
        b = (C.c_void_p * 6)(*dst6)
        ss = (C.c_long * 6)(*[pf.SZ[0], pf.SZ[1], pf.SZ[2], pf.SZ[3], pf.SZ[4], pf.SZ[5]])
        ds = (C.c_long * 6)(*pf.SZ_V4)
        rc = r4.lib().transcode_paiton_to_v4(a, ss, b, ds, int(n), C.c_void_p(stream))
        if rc:
            raise RuntimeError('transcode_paiton_to_v4 = %d' % rc)

    def _xchg_c(self):
        """libr4.so 的 r4_xchg1（一次调用做完 ①-④）；没有这个符号就返回 None，退回逐段 ctypes。"""
        if _S.get('xchg_fn_ok'):
            return _S['xchg_fn']
        if _env('R4_XCHG_C', '1') == '0':
            _S['xchg_fn'], _S['xchg_fn_ok'] = None, True
            return None
        f = getattr(r4.lib(), 'r4_xchg1', None)
        if f is not None:
            f.argtypes = [C.POINTER(V), C.POINTER(V), V, V, C.POINTER(C.c_long), C.POINTER(C.c_long), V]
            f.restype = C.c_int
            _S['szc'] = ((C.c_long * 6)(*pf.SZ), (C.c_long * 6)(*pf.SZ_V4))
        _S['xchg_fn'], _S['xchg_fn_ok'] = f, True
        return f

    def exchange(self, x_in, slot, x_out, r, stream):
        """交换入：冷专家 x_in（主机冷池行 r 的 v4）<-> 热专家 x_out（Paiton 槽 slot）。

        ① 逆转码 槽 slot -> GPU 临时 1（x_out 的 v4）
        ② H2D 主机行 r -> GPU 临时 2（x_in 的 v4）
        ③ D2H 临时 1 -> 主机行 r（② 已读完 r，同流有序）
        ④ 正向转码 临时 2 -> 槽 slot
        ⑤ 表/loc_map/A2 表：只改主机镜像 + pinned 暂存（R4-6），本轮末由 flush_tables 一次写进设备

        ①②③④ 在 libr4.so 的 r4_xchg1 里一次做完（省 12 次 Python->C 的逐段调用）；没有就用回逐段版。
        """
        if _S.get('x1') is None:
            _S['x1'] = torch.empty(pf.V4_EXP, dtype=torch.uint8, device='cuda')
            _S['x2'] = torch.empty(pf.V4_EXP, dtype=torch.uint8, device='cuda')
        x1, x2 = _S['x1'], _S['x2']
        _xfer_args()
        hp = self.hot_pool
        hot6 = self._h6.get(slot)
        if hot6 is None:
            hb = self._ptr_bases()[0]
            hot6 = (hb[0] + slot * pf.SZ[0], hb[1] + slot * pf.SZ[1], hp['gu_exp2'].data_ptr() + slot,
                    hb[2] + slot * pf.SZ[3], hb[3] + slot * pf.SZ[4], hp['dn_exp2'].data_ptr() + slot)
            self._h6[slot] = hot6
        f = self._xchg_c()
        if f is not None:
            host6 = (V * 6)(*[self.hp[k]['ptr'] + r * sz for k, sz in zip(_V4K, pf.SZ_V4)])
            rc = f((V * 6)(*hot6), host6, V(x1.data_ptr()), V(x2.data_ptr()),
                   _S['szc'][0], _S['szc'][1], V(stream))
            if rc:
                raise RuntimeError('r4_xchg1 失败（e_in=%d e_out=%d slot=%d row=%d rc=%d）'
                                   % (x_in, x_out, slot, r, rc))
        else:
            # ① 逆转码 槽 -> x1
            self._rev(list(hot6), [x1.data_ptr() + o for o in _ch_off(1)], 1, stream)
            lib = r4.lib()
            # ② H2D 主机行 -> x2
            off = 0
            for k, sz in zip(_V4K, pf.SZ_V4):
                rc1 = lib.r4_h2d(x2.data_ptr() + off, self.hp[k]['ptr'] + r * sz, sz, stream)
                if rc1:
                    raise RuntimeError('r4_h2d 失败（e_in=%d seg=%s row=%d host=0x%x dev=0x%x bytes=%d rc=%d）'
                                       % (x_in, k, r, self.hp[k]['ptr'] + r * sz, x2.data_ptr() + off, sz, rc1))
                off += sz
            # ③ D2H x1 -> 主机行
            off = 0
            for k, sz in zip(_V4K, pf.SZ_V4):
                rc2 = lib.r4_d2h(self.hp[k]['ptr'] + r * sz, x1.data_ptr() + off, sz, stream)
                if rc2:
                    raise RuntimeError('r4_d2h 失败（e_out=%d seg=%s row=%d slot=%d host=0x%x dev=0x%x bytes=%d rc=%d）'
                                       % (x_out, k, r, slot, self.hp[k]['ptr'] + r * sz,
                                          x1.data_ptr() + off, sz, rc2))
                off += sz
            # ④ 正向转码 x2 -> 槽
            r4.transcode([x2.data_ptr() + o for o in _ch_off(1)], list(hot6),
                         1, src_stride=list(pf.SZ_V4), dst_stride=list(pf.SZ), stream=stream)
        # ⑤ 主机侧表（镜像）
        i_in, i_out = self.local_index[x_in], self.local_index[x_out]
        self.row_expert[r] = x_out
        self.cold_row_of[x_out] = r
        del self.cold_row_of[x_in]
        del self.hot_slot[x_out]
        self.hot_mask[x_out] = False
        self.slot_h_np[x_out] = -1
        self.hidx_np[x_out] = r
        self.loc_np[x_out] = -1
        self.res_h_row[x_out] = False
        self.hot_slot[x_in] = slot
        self.hot_mask[x_in] = True
        self.slot_h_np[x_in] = slot
        self.hidx_np[x_in] = -1
        self.loc_np[x_in] = i_in
        self.res_h_row[x_in] = True
        if _sync_tab() or not self.tab_async:
            # 对照/兜底：每一条都一次可分页 H2D（会等整个流）—— R4-5c 的 87 ms/轮就是这么来的
            self._mirror_rows(i_in, i_out, slot, r)
            self._set_entry(i_out, 0)
            self._set_entry(i_in, slot)
            for b in (0, 1):                # prefill 表：换入的指热槽、换出的指它新占的暂存行
                self._put(self.tab_pre[b], i_in, self._entry_bytes_at(i_in, *self._hot_ptrs(slot)))
                self._put(self.tab_pre[b], i_out, self._entry_bytes_at(i_out, *self._stage_ptrs(b, r)))
            self.dirty = True
        else:
            self._stage_rows(i_in, i_out, slot, r)

    # ---------------------------------------------------------------- R5-3 弹性热池（每层 K 行额外热槽）
    def elastic_alloc(self, K):
        """分配每层 K 行的 Paiton 格式弹性槽（解码期借用空闲显存；prefill 前整块释放）。"""
        dev = torch.device('cuda')
        if getattr(self, 'el', None) is not None:
            return self.el
        self.el = {'K': int(K), 'buf': {
            'gu_codes': torch.empty(K, pf.SZ[0], dtype=torch.uint8, device=dev),
            'gu_scales': torch.empty(K, pf.SZ[1], dtype=torch.uint8, device=dev),
            'gu_exp2': torch.empty(K, dtype=torch.int8, device=dev),
            'dn_codes': torch.empty(K, pf.SZ[3], dtype=torch.uint8, device=dev),
            'dn_scales': torch.empty(K, pf.SZ[4], dtype=torch.uint8, device=dev),
            'dn_exp2': torch.empty(K, dtype=torch.int8, device=dev)},
            'rows': {}, 'on': False}
        return self.el

    def elastic_free(self):
        if getattr(self, 'el', None) is not None:
            self.el['buf'] = {}
            self.el['rows'] = {}
            self.el['on'] = False
            self.el = None
        torch.cuda.empty_cache()

    def _el_ptrs(self, row):
        b = self.el['buf']
        return (b['gu_codes'].data_ptr() + row * pf.SZ[0], b['gu_scales'].data_ptr() + row * pf.SZ[1],
                b['dn_codes'].data_ptr() + row * pf.SZ[3], b['dn_scales'].data_ptr() + row * pf.SZ[4])

    def elastic_copy(self, cand, stream):
        """把主机冷池的若干行复制进弹性槽（H2D + 转码，copy 流异步；主机原件不动）。"""
        # 逐专家：6 段 H2D 到临时 v4 缓冲，再转码进弹性行（与 _stage_rows 同一套调用）
        _xfer_args()
        tmp = _S.get('elvtmp')
        if tmp is None:
            tmp = _S['elvtmp'] = torch.empty(pf.V4_EXP, dtype=torch.uint8, device='cuda')
        for row, (e, r) in enumerate(cand):
            off = 0
            for k, sz in zip(_V4K, pf.SZ_V4):
                if r4.lib().r4_h2d(tmp.data_ptr() + off, self.hp[k]['ptr'] + r * sz, sz, stream):
                    raise RuntimeError('弹性槽 H2D 失败（e=%d row=%d）' % (e, r))
                off += sz
            b = self.el['buf']
            r4.transcode([tmp.data_ptr() + o for o in _ch_off(1)],
                         [b['gu_codes'].data_ptr() + row * pf.SZ[0],
                          b['gu_scales'].data_ptr() + row * pf.SZ[1],
                          b['gu_exp2'].data_ptr() + row,
                          b['dn_codes'].data_ptr() + row * pf.SZ[3],
                          b['dn_scales'].data_ptr() + row * pf.SZ[4],
                          b['dn_exp2'].data_ptr() + row],
                         1, src_stride=list(pf.SZ_V4), dst_stride=list(pf.SZ), stream=stream)
            self.el['rows'][e] = (row, r)

    def _stage_entry(self, i, ptrs):
        """把 dec 表第 i 条改成 ptrs 指向的槽（只进主机镜像 + pinned 暂存，设备由 flush_tables 写）。"""
        st = _tabstg()
        if st['n'] + 1 > st['cap']:
            raise RuntimeError('表暂存满了（%d 行）' % st['cap'])
        poff = _ptr_offsets()
        row = self.entry_tmpl[i].copy()
        for o, v in zip(poff, ptrs):
            struct.pack_into('<Q', row, o, v)
        self.tabs_h[0][i] = row
        gi = int(self.tab_base[0]) + i
        at = st['row_of'].get(gi)
        if at is None:
            at = st['n']
            st['row_of'][gi] = at
            st['ipnv'][at] = gi
            st['n'] += 1
        st['hpnv'][at] = row
        if self.l not in st['layers']:
            st['layers'].append(self.l)

    def elastic_mark(self, cand, on):
        """只改表：on=True 让 cand 里的 (e,row) 变成"热"（GPU 算、CPU 不算）；on=False 改回冷。"""
        for row, (e, r) in enumerate(cand):
            i = self.local_index[e]
            if on:
                self._stage_entry(i, self._el_ptrs(row))
                self.loc_np[e] = i
                self.slot_h_np[e] = 0            # 对 A2 报"已在热槽" -> CPU 不算
                self.hidx_np[e] = -1
                self.res_h_row[e] = True
                self.cold_row_of.pop(e, None)    # 交换不要挑它（数据在弹性槽里）
                self.el['rows'][e] = (row, r)
            else:
                self._stage_entry(i, self._hot_ptrs(0))   # 冷条目：指向热池行 0（loc_map=-1 用不到）
                self.loc_np[e] = -1
                self.slot_h_np[e] = -1
                self.hidx_np[e] = r
                self.res_h_row[e] = False
                self.cold_row_of[e] = r
        self.el['on'] = bool(on)

    def sync_tables(self, stream):
        """同步版（R4_SYNC_TABLES=1 的对照 / 自备表兜底）：可分页拷贝 + 等整个流。"""
        if not self.dirty:
            return
        self.dirty = False
        self.loc_dec.copy_(torch.from_numpy(self.loc_np))
        lib = _lib_gcpu()
        lib.exec_set_tables(self.l, self.slot_h_np.ctypes.data_as(C.POINTER(C.c_int)),
                            self.hidx_np.ctypes.data_as(C.POINTER(C.c_int)), C.c_void_p(stream))

    # ---------------------------------------------------------------- 计算
    def partial(self, x, w, ids, loc_map, out=None):
        # R6-0 c：prefill 逐层时间线（R4_PF_TL=1 时才有开销；关闭时只是两次属性查找）
        _t = pf_tl_begin(self.l) if _pf_tl_on() else None
        try:
            return self._partial_impl(x, w, ids, loc_map, out)
        finally:
            pf_tl_end(self.l, _t)

    def _partial_impl(self, x, w, ids, loc_map, out=None):
        m, s = ids.shape
        if out is None:
            out = _out_buf(m)
        x, w, ids = x.contiguous(), w.contiguous(), ids.contiguous()
        if m <= DECODE_MAX_M:                     # 解码（含 k=5 的 24 行）：可整段进 CUDA graph
            w = self._mask_weights(w, ids, dynamic=True)
            return self._decode(x, w, ids, m, s, out)
        # R6-27（评审）：短提示词不走 PCIe 流式。流式路径不管多少 token，每层都要把整层冷专家搬一遍（实测 m=69 时每层
        # 等数据 64 ms，48 层 = 3.1 s 的首 token 延迟）；而 CPU 冷专家路径按 24 行一批走邮箱，每批每层约 1 ms。
        # m <= R4_PF_MIN_M 时改走解码路径（**不丢冷专家**：提示词要算准）。0 = 关。
        _pfmin = int(_env('R4_PF_MIN_M', '0'))
        if _pfmin and m <= _pfmin and not torch.cuda.is_current_stream_capturing():
            w = self._mask_weights(w, ids, dynamic=False)
            return self._decode(x, w, ids, m, s, out, no_drop=True)
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError('R4-4b: prefill(m>64) 不能在图捕获里跑（捕获尺寸应 <= 24）')
        w = self._mask_weights(w, ids, dynamic=False)
        return self._paiton_prefill(x, w, ids, m, s, loc_map, out)

    def partial_sh(self, x, w, ids, loc_map, shared, gate, out_bf16):
        _t = pf_tl_begin(self.l) if _pf_tl_on() else None
        try:
            return self._partial_sh_impl(x, w, ids, loc_map, shared, gate, out_bf16)
        finally:
            pf_tl_end(self.l, _t)

    def _partial_sh_impl(self, x, w, ids, loc_map, shared, gate, out_bf16):
        m, s = ids.shape
        x, w, ids = x.contiguous(), w.contiguous(), ids.contiguous()
        w = self._mask_weights(w, ids, dynamic=False)
        return self._paiton_prefill_sh(x, w, ids, m, s, loc_map, shared, gate, out_bf16)

    def _mask_weights(self, w, ids, dynamic=False):
        """R4-11：跳过太冷专家 /（解码时）丢掉权重过小的冷分配。开关全关时原样返回（逐位不变、零开销）。"""
        if not self.n_skip and not (dynamic and self.skip_w > 0 and self.cold_m_d is not None):
            return w
        return skip_weights(w, ids, self.skip_m_d,
                            self.cold_m_d if (dynamic and self.skip_w > 0) else None,
                            self.skip_w if dynamic else 0.0, self.skip_renorm)

    # ---- 解码（m <= 64，A2 邮箱 + Paiton 解码内核；每批 <= GCMAXT 行）
    def _decode(self, x, w, ids, m, s, out, no_drop=False):
        # R6-6 子项 2：MoE 段（本层的冷/热专家计算）单独计时
        if _sp_on() and _SP['cur'] is not None:
            _t0 = time.perf_counter()
            _e0 = _sp_ev()
            try:
                return self._decode_impl(x, w, ids, m, s, out, no_drop)
            finally:
                _sp_add('moe', _sp_ms(_e0, _sp_ev()), (time.perf_counter() - _t0) * 1e3)
        return self._decode_impl(x, w, ids, m, s, out, no_drop)

    def _decode_impl(self, x, w, ids, m, s, out, no_drop=False):
        _ensure_gcpu()
        g = grouped()[1]
        lib = _lib_gcpu()
        st = torch.cuda.current_stream().cuda_stream
        sc = _scratch()
        maxt = int(_env('R4_GC_MAXT', '24'))
        out.zero_()
        for r0 in range(0, m, maxt):
            r1 = min(m, r0 + maxt)
            T = r1 - r0
            xv, wv, iv, ov = x[r0:r1], w[r0:r1], ids[r0:r1], out[r0:r1]
            iv_mail = iv
            dn = 0 if no_drop else drop_n_now()
            _fp = _fuse_on('PRE') and _fuse_lib() is not None
            if _fp:
                # R6-10 前段融合：DROP + 重归一 + 直方图 一个小内核（直方图按 n_hist 决定要不要）
                # R6-10 v2 修：**必须写独立缓冲**。r610a 里原地把 ids 的冷分配改成 -1，
                # 而后面 g.plan(iv) 会做 loc_dec[ids] → -1 越界读，plan 变脏 → 每步算错/变慢（-29%）。
                if not self.n_hist:
                    _S['hist_skipped'] = 1
                _iv2 = _fuse_bufs('iv_mail_%d_%d' % (T, s), (T, s), iv.dtype)
                _wv2 = _fuse_bufs('wv_out_%d_%d_%d' % (T, s, self.l), (T, s), wv.dtype)
                _iv2.copy_(iv)
                _wv2.copy_(wv)
                # R6-42：DROP_DYN 时内核按设备值丢；no_drop（短提示词改走解码路径）传 -1 = 本次一个都不丢
                _dna = -1 if (no_drop and _drop_dyn_on()) else dn
                if not fuse_pre(_iv2, _wv2, self.slot_d, _scratch()['hist_dev'][self.l], T, s, _dna,
                                _env('R4_DROP_RENORM', '1') != '0', 1 if self.n_hist else 0):
                    _fp = False
                else:
                    iv_mail = _iv2          # 邮箱用"-1 版" ids
                    wv = _wv2               # GPU 与 CPU 都用重归一后的权重
            if _drop_dyn_on() and not _fp:
                raise RuntimeError('R4_DROP_DYN=1 但这一层没走前段融合内核（丢弃规则会不一致）')
            if dn and not _fp:                      # 原路径（未融合时）
                iv_mail, wv, drop, ndrop = drop_cold_lowest(
                    iv, wv, self.slot_d, dn, _env('R4_DROP_RENORM', '1') != '0')
            ts_mark((self.l << 4) | 1)
            r = lib.gcpu_post(self.l, V(xv.data_ptr()), V(iv_mail.data_ptr()), V(wv.data_ptr()), T, V(st))
            if r:
                raise RuntimeError(f'gcpu_post({self.l},{T}) = {r}')
            if _route_trace_on():                      # R5-8：真实路由录制（纯设备 index_copy_）
                try:
                    rt_record(self.l, iv, wv, T)
                except Exception as _e:                # noqa: BLE001
                    _log('!!! 路由录制失败（%r）→ 关闭' % (_e,))
                    os.environ['PAITON_FN_R4_ROUTE_TRACE'] = '0'
            # R6-8/R6-9：直方图只在需要时做（R4_HIST=0 可关）；关掉时打标记，让跟踪器本轮不换入
            if not self.n_hist:
                _S['hist_skipped'] = 1
            if self.n_hist and not _fp:              # R6-10：融合内核已经累加过直方图
                n = T * s
                sc['idx_l'][:n].copy_(iv.reshape(-1))
                if self.n_skip:                         # 跳过的专家不算"用到"
                    sc['hist_dev'][self.l].index_add_(
                        0, sc['idx_l'][:n], 1.0 - self.skip_m_f[sc['idx_l'][:n]])
                else:
                    sc['hist_dev'][self.l].index_add_(0, sc['idx_l'][:n], sc['ones'][:n])
            g.act_quant_ex(xv.data_ptr(), T, H, sc['a'].data_ptr(), sc['sa'].data_ptr(), 1, st)
            g.plan(iv.data_ptr(), self.loc_dec.data_ptr(), self.n, T, s, self.n, sc['plan_d'].data_ptr(),
                   ov.data_ptr(), H, st)
            g.layer(self.fmt_gu, sc['plan_d'].data_ptr(), self.tab_dec.data_ptr(), 0, self.n,
                    sc['a'].data_ptr(), sc['sa'].data_ptr(), sc['x2'].data_ptr(), sc['s2'].data_ptr(),
                    wv.data_ptr(), sc['y'].data_ptr(), sc['cnt'].data_ptr(), ov.data_ptr(),
                    sc['sync'].data_ptr(), T, s, self.n, H, I, st)
            ts_mark((self.l << 4) | 2)
            r = lib.gcpu_wait_add(self.l, V(ov.data_ptr()), T, V(st))
            if r:
                raise RuntimeError(f'gcpu_wait_add({self.l},{T}) = {r}')
            ts_mark((self.l << 4) | 3)
        return out

    # ---- prefill：暂存（H2D + 转码）-> 表切换 -> Paiton prefill 内核（行段 = 整步）
    def _prepare(self, m):
        """返回暂存块号：必要时就地补一次暂存，然后让计算流等它；再发出下一层的预取。

        诊断开关（文件在 /cache/m1 下，运行期翻转，不必重启）：
          r4b_pf.off        关掉跨层预取（串行：每层 copy + 内核 + trunk 相加）
          r4b_nostage.on    完全不搬/不等（数据是旧的 → 结果错，**只用于测时间**：纯 trunk + 内核）
        """
        stage = _S['stage']
        p = _S['pos'][self.l]
        b = p % 2
        cur = torch.cuda.current_stream()
        if _S.get('ro') is not None:
            return self._prepare_ro(b, cur)
        if _flag('r4b_nostage.on'):
            if _timing_on():
                _ev_layer(self.l)[0].record(cur)
                _ev_layer(self.l)[1].record(cur)
            return b
        if stage.owner[b] != self.l:
            _rel_wait(b)
            _stage_layer(self, b)
            stage.owner[b] = self.l
        if _cputc_on():
            _cputc_wait(b)                        # R6-41：H2D 是工作线程发的，事件记完之前不能去等它
            _cputc_verify(self, b)                # R6-41 自检（PAITON_FN_R4_PF_CPUTC_VERIFY=N，默认关）
        if _timing_on():
            _ev_layer(self.l)[0].record(cur)
        stage.ev[b].wait(cur)
        if _timing_on():
            _ev_layer(self.l)[1].record(cur)
        # 预取下一层（copy 流；与本层内核、与下一层 trunk 重叠）
        # R4-10b（评审）：EARLY=1 时，第 p+2 层的预取改在第 p 层 MoE 一发完就发（见 _pf_early），
        # 这里只在 p == 0 时补发第 1 层；块的复用一律先等上一个用户的 MoE 完成事件（修掉原来没等的竞争）。
        early = _env('R4_PF_EARLY', '1') == '1'
        if _env('R4_PREFETCH', '1') != '0' and not _flag('r4b_pf.off') and p + 1 < len(_S['order']) \
                and (not early or p == 0):
            nb = (p + 1) % 2
            nxt = _S['layers'][_S['order'][p + 1]]
            if stage.owner[nb] != nxt.l:
                _rel_wait(nb)
                _stage_layer(nxt, nb)
                stage.owner[nb] = nxt.l
        return b

    def _prepare_ro(self, b, cur):
        """R8：等本层路由出来（主机同步一次），把路由到的冷专家的主机行（hidx_np[e] >= 0）按连续段 UVA 直转进暂存块 b 的同一行号。
        块 b 的其余行是旧内容（本步不会被读）；owner 记成 ('ro', 层号)，之后的整层路径一定重搬。不预取后面的层。"""
        stage = _S['stage']
        if _S['cs'] is None:
            _S['cs'] = torch.cuda.Stream()
        cs = _S['cs']
        if _cputc_on():
            _cputc_wait(b)                           # 块 b 上可能还有整层路径发出的 CPU 转码任务
        rel = getattr(stage, 'rel_ok', [False, False])
        if rel[b]:
            cs.wait_event(stage.rel[b])              # 块 b 的上一个用户算完（ro 不经过转码工作线程，这里自己等）
        ids = _S['ro'].reshape(-1)
        u = np.unique(ids.to('cpu').numpy())         # 同步：GPU 走到本层路由之后
        u = u[(u >= 0) & (u < NE)]
        rows = np.unique(self.hidx_np[u])
        rows = rows[rows >= 0]
        if _S.get('arena') is not None:
            _S['arena']['dirty'] = True
        buf = stage.bufs[b]
        if _timing_on():
            ev0, ev1 = _ev_copy(self.l)
            ev0.record(cs)
        nrun = 0
        segs = []
        if rows.size:
            cut = np.nonzero(np.diff(rows) != 1)[0] + 1
            for seg in np.split(rows, cut):
                c0, n = int(seg[0]), int(seg.size)
                segs.append((c0, n))
                r4.transcode([self.hp[k]['ptr'] + c0 * sz for k, sz in zip(_V4K, pf.SZ_V4)],
                             [buf['gu_codes'].data_ptr() + c0 * pf.SZ[0], buf['gu_scales'].data_ptr() + c0 * pf.SZ[1],
                              buf['gu_exp2'].data_ptr() + c0, buf['dn_codes'].data_ptr() + c0 * pf.SZ[3],
                              buf['dn_scales'].data_ptr() + c0 * pf.SZ[4], buf['dn_exp2'].data_ptr() + c0],
                             n, src_stride=list(pf.SZ_V4), dst_stride=list(pf.SZ), stream=cs.cuda_stream)
                nrun += 1
        stage.ev[b].record(cs)
        if _timing_on():
            ev1.record(cs)
        if _S.get('ro_vleft', 1) > 0:
            _ro_verify(self, b, segs)                # R10 问题 4 自检（PAITON_FN_R4_RO_VERIFY=N，默认 0 = 关）
        stage.owner[b] = ('ro', self.l)
        _S['ro_last_l'] = self.l
        _S['ro_last'] = '%d/%d（%d 段）' % (int(rows.size), self.n_keep, nrun)
        _S['ro_rows'] = _S.get('ro_rows', 0) + int(rows.size)
        _S['ro_n'] = _S.get('ro_n', 0) + 1
        if self.l == _S['order'][-1]:
            _S['ro_steps'] = _S.get('ro_steps', 0) + 1
            if _S['ro_steps'] <= 20 or _S['ro_steps'] % 50 == 0:
                _log('R8-RO 本步 %d 层：每层平均搬 %.1f 行（冷池 %d 行，%.0f MiB/层），本层 %s'
                     % (_S['ro_n'], _S['ro_rows'] / max(1, _S['ro_n']), self.n_keep,
                        _S['ro_rows'] / max(1, _S['ro_n']) * pf.V4_EXP / 2 ** 20, _S['ro_last']))
            _S['ro_rows'] = _S['ro_n'] = 0
        if _timing_on():
            _ev_layer(self.l)[0].record(cur)
        stage.ev[b].wait(cur)
        if _timing_on():
            _ev_layer(self.l)[1].record(cur)
        return b

    def _pf_early(self):
        """R4-10b（评审）：本层 MoE 内核刚发完——记"块 b 释放"事件，并立刻把第 p+2 层搬进同一块（copy 流先等释放）。
        这样第 p+2 层的搬运与第 p+1 层的 trunk + MoE 重叠，不再等主机走到第 p+1 层的 MoE。"""
        _lm = _S.get('lm_seg')
        if _lm is not None and _lm[0] < _lm[1] - 1:
            return                                   # R6-2：本层还有后续分段要用这块暂存 —— 不释放、不把后面的层搬进来
        if _S.get('ro') is not None:                 # R8：只搬路由到的 → 记释放，不预取（后面层的路由还不知道）
            _rel_record(_S['pos'][self.l] % 2)
            return
        if _env('R4_PF_EARLY', '1') != '1' or _env('R4_PREFETCH', '1') == '0' or _flag('r4b_pf.off'):
            _rel_record(_S['pos'][self.l] % 2)
            return
        stage = _S['stage']
        p = _S['pos'][self.l]
        b = p % 2
        _rel_record(b)
        if p + 2 < len(_S['order']):
            nxt = _S['layers'][_S['order'][p + 2]]
            if stage.owner[b] != nxt.l:
                _rel_wait(b)
                _stage_layer(nxt, b)
                stage.owner[b] = nxt.l

    def _mark_done(self, m):
        """计时（仪表）：任何失败都不许影响服务本身。"""
        _lm = _S.get('lm_seg')
        if not _timing_on() or (_lm is not None and _lm[0] != _lm[1] - 1):
            return                                  # R6-2：分段时每层只在末段计一次
        try:
            _ev_layer(self.l)[2].record(torch.cuda.current_stream())
            f = _S['flush']
            if _lm is not None:
                m = 'lm%d' % _lm[1]                 # 尾段较短，不能拿行数当 key（会中途重置）
            if f.get('m') != m:
                _flush_begin(m)
                f = _S['flush']
            f['n'] = f.get('n', 0) + 1
            f['layers'].append(self.l)
            f['bytes'] = f.get('bytes', 0) + self.n_keep * pf.V4_EXP   # R4-11：跳过的不搬，不记字节
        except Exception as e:
            _log('计时失败（忽略）：%r' % (e,))

    def _paiton_prefill(self, x, w, ids, m, s, loc_map, out):
        _S['saw_prefill'] = True
        g = grouped()[1]
        sc = _scratch()
        if _S['pos'].get(self.l) == 0 and _S['flush'].get('n') and (_S.get('lm_seg') is None or _S['lm_seg'][0] == 0):
            _flush_timing('prefill', _S['flush'].get('m'))
        step = _rows()
        if self.n_cpu:
            raise RuntimeError('R4_PF_CPU_FRAC>0 只支持 partial_sh（非 sh 的 prefill 不支持 CPU 补算）')
        if self.pf_batching:
            # R4-8b 子项 2：Paiton 的 prefill_down 在"单次调用覆盖全部专家"时才负责初始化输出；
            # 拆成多个专家区间后只有 partial_sh（末尾 prefill_combine_sh 统一写输出）能逐位一致，
            # 非 sh 的 partial 拆开会出现 NaN（实测）。这里显式拒绝，不静默出错。
            raise RuntimeError('R4_PF_EBATCH>1 只支持 partial_sh；非 sh 的 prefill 请用 R4_PF_EBATCH=1')
        batch = False
        b = self._prepare(m)
        src_tab = self.tab_pre[b]
        st = torch.cuda.current_stream().cuda_stream
        n_glob = loc_map.shape[0]
        g.act_quant_ex(x.data_ptr(), m, H, sc['a_p'].data_ptr(), sc['sa_p'].data_ptr(), 1, st)
        if _seed_on():                              # R5-8：prefill 路由直方图（给播种用）
            try:
                seed_prefill_acc(self.l, ids)
            except Exception as _e:              # noqa: BLE001
                _log('!!! prefill 直方图失败（%r）' % (_e,))
        for r0 in range(0, m, step):
            r1 = min(m, r0 + step)
            mm = r1 - r0
            o = out[r0:r1]
            g.prefill_plan(ids[r0:r1].data_ptr(), loc_map.data_ptr(), n_glob, mm, s, self.n,
                           sc['plan_p'].data_ptr(), o.data_ptr(), H, st)
            if batch:
                for k in range(len(self.pf_batches)):
                    j = j0 + k
                    slot = q[j][6]
                    e0, e1 = q[j][2], q[j][3]
                    _pf_wait(j, cur)                   # 这批到齐（copy 流 → 服务流 event）
                    src = self.tab_pre[slot].data_ptr()
                    g.prefill_gate_up(self.fmt_pgu, sc['plan_p'].data_ptr(), src, e0, e1,
                                      sc['a_p'].data_ptr() + r0 * H, sc['sa_p'].data_ptr() + r0 * 4,
                                      sc['x2_p'].data_ptr(), sc['s2_p'].data_ptr(), mm, s, self.n, H, I, st)
                    g.prefill_down(self.fmt_dn, sc['plan_p'].data_ptr(), src, e0, e1,
                                   sc['x2_p'].data_ptr(), sc['s2_p'].data_ptr(), w[r0:r1].data_ptr(),
                                   sc['y_p'].data_ptr(), sc['cnt'].data_ptr(), o.data_ptr(),
                                   mm, s, self.n, H, I, st)
                if r1 >= m:                            # 整层算完 → 槽可以给下一层
                    _pf_release(cur)
                    nb = len(self.pf_batches)
                    for jj in (j0 + nb, j0 + nb + 1, j0 + nb + 2):
                        if jj < len(q) and _S['pf_cur'][q[jj][6]] != jj:
                            _pf_stage(jj)              # 下一层头几批（与下一层 trunk 重叠）
            else:
                src = src_tab.data_ptr()
                g.prefill_gate_up(self.fmt_pgu, sc['plan_p'].data_ptr(), src, 0, self.n,
                                  sc['a_p'].data_ptr() + r0 * H, sc['sa_p'].data_ptr() + r0 * 4,
                                  sc['x2_p'].data_ptr(), sc['s2_p'].data_ptr(), mm, s, self.n, H, I, st)
                g.prefill_down(self.fmt_dn, sc['plan_p'].data_ptr(), src, 0, self.n,
                               sc['x2_p'].data_ptr(), sc['s2_p'].data_ptr(), w[r0:r1].data_ptr(),
                               sc['y_p'].data_ptr(), sc['cnt'].data_ptr(), o.data_ptr(), mm, s, self.n, H, I, st)
        self._mark_done(m)
        self._pf_early()
        return out

    def _paiton_prefill_sh(self, x, w, ids, m, s, loc_map, shared, gate, out_bf16):
        _S['saw_prefill'] = True
        # R14FD 诊断：本步若已被 FD 放行（prepare_attn 写 _LM['fd_rel']），主模型却仍进入
        # partial_sh（某层行数 != 整步行数 / native_route 未接等），打一行普通计数。
        # 绝对不能打 !!!：那会被判定器算成错误行。
        try:
            _frel = _LM.get('fd_rel')
            if _frel:
                _fsid = _frel[1]
                _fsh = _S.setdefault('fdsh', {'sid': None, 'steps': 0, 'calls': 0})
                _fsh['calls'] = _fsh.get('calls', 0) + 1
                if _fsh.get('sid') != _fsid:
                    _fsh['sid'] = _fsid
                    _fsh['steps'] = _fsh.get('steps', 0) + 1
                    if _fsh['steps'] <= 5 or _fsh['steps'] % 100 == 0:
                        _log('R14FD：放行步内主模型仍走 prefill_sh（m=%d 整步=%d 层=%d；'
                             '第 %d 步，累计 %d 次；普通计数，不是错误行）'
                             % (m, _frel[0], self.l, _fsh['steps'], _fsh['calls']))
        except Exception:                                 # noqa: BLE001
            pass
        g = grouped()[1]
        sc = _scratch()
        if _S['pos'].get(self.l) == 0 and _S['flush'].get('n') and (_S.get('lm_seg') is None or _S['lm_seg'][0] == 0):
            _flush_timing('prefill_sh', _S['flush'].get('m'))
        step = _rows()
        batch = self.pf_batching and m <= step and not _flag('r4b_pf.off') and not _flag('r4b_nostage.on')
        if batch:
            _pf_init()
            cur = torch.cuda.current_stream()
            j0 = _S['pfpos'][(self.l, 0)]
            q = _S['pfq']
            if _S['pf_cur'][q[j0][6]] != j0:
                _pf_stage(j0)
            for jj in (j0 + 1, j0 + 2):
                if jj < len(q) and _S['pf_cur'][q[jj][6]] != jj:
                    _pf_stage(jj)
        else:
            b = self._prepare(m)
            src_tab = self.tab_pre[b]
        if self.n_cpu and self.cpu_ok:
            # 0b：ids 的 D2H 现在发出（排在 router 之后、prefill 内核之前），到层末尾只需等这一小段
            self._cpu_ids_begin(ids, m, s)
        st = torch.cuda.current_stream().cuda_stream
        n_glob = loc_map.shape[0]
        g.act_quant_ex(x.data_ptr(), m, H, sc['a_p'].data_ptr(), sc['sa_p'].data_ptr(), 1, st)
        if _seed_on():                              # R5-8：prefill 路由直方图（播种用）
            try:
                seed_prefill_acc(self.l, ids)
            except Exception as _e:              # noqa: BLE001
                _log('!!! prefill 直方图失败（%r）' % (_e,))
        for r0 in range(0, m, step):
            r1 = min(m, r0 + step)
            mm = r1 - r0
            o = out_bf16[r0:r1]
            g.prefill_plan(ids[r0:r1].data_ptr(), loc_map.data_ptr(), n_glob, mm, s, self.n,
                           sc['plan_p'].data_ptr(), 0, H, st)
            if batch:
                for k in range(len(self.pf_batches)):
                    j = j0 + k
                    slot = q[j][6]
                    e0, e1 = q[j][2], min(q[j][3], self.n - 1)   # 共享专家（最后一个）单独算
                    if e0 >= e1:
                        continue
                    _pf_wait(j, cur)
                    src = self.tab_pre[slot].data_ptr()
                    g.prefill_gate_up(self.fmt_pgu, sc['plan_p'].data_ptr(), src, e0, e1,
                                      sc['a_p'].data_ptr() + r0 * H, sc['sa_p'].data_ptr() + r0 * 4,
                                      sc['x2_p'].data_ptr(), sc['s2_p'].data_ptr(), mm, s, self.n, H, I, st)
                    g.prefill_down(self.fmt_dn, sc['plan_p'].data_ptr(), src, e0, e1,
                                   sc['x2_p'].data_ptr(), sc['s2_p'].data_ptr(), w[r0:r1].data_ptr(),
                                   sc['y_p'].data_ptr(), sc['cnt'].data_ptr(), o.data_ptr(),
                                   mm, s, self.n, H, I, st)
                src = self.tab_pre[self.pf_batches[-1][4]].data_ptr()
                g.prefill_gate_up(self.fmt_pgu, sc['plan_p'].data_ptr(), src, self.n - 1, self.n,
                                  sc['a_p'].data_ptr() + r0 * H, sc['sa_p'].data_ptr() + r0 * 4,
                                  sc['x2_p'].data_ptr(), sc['s2_p'].data_ptr(), mm, s, self.n, H, I, st)
                g.prefill_down(self.fmt_dn, sc['plan_p'].data_ptr(), src, self.n - 1, self.n,
                               sc['x2_p'].data_ptr(), sc['s2_p'].data_ptr(), w[r0:r1].data_ptr(),
                               sc['y_p'].data_ptr(), sc['cnt'].data_ptr(), o.data_ptr(),
                               mm, s, self.n, H, I, st)
                if r1 >= m:
                    _pf_release(cur)
                    nb = len(self.pf_batches)
                    for jj in (j0 + nb, j0 + nb + 1, j0 + nb + 2):
                        if jj < len(q) and _S['pf_cur'][q[jj][6]] != jj:
                            _pf_stage(jj)
            else:
                src = src_tab.data_ptr()
                g.prefill_gate_up(self.fmt_pgu, sc['plan_p'].data_ptr(), src, 0, self.n,
                                  sc['a_p'].data_ptr() + r0 * H, sc['sa_p'].data_ptr() + r0 * 4,
                                  sc['x2_p'].data_ptr(), sc['s2_p'].data_ptr(), mm, s, self.n, H, I, st)
                for e_lo, e_hi in ((0, self.n - 1), (self.n - 1, self.n)):
                    g.prefill_down(self.fmt_dn, sc['plan_p'].data_ptr(), src, e_lo, e_hi,
                                   sc['x2_p'].data_ptr(), sc['s2_p'].data_ptr(), w[r0:r1].data_ptr(),
                                   sc['y_p'].data_ptr(), sc['cnt'].data_ptr(), o.data_ptr(),
                                   mm, s, self.n, H, I, st)
            g.prefill_combine_sh(sc['plan_p'].data_ptr(), w[r0:r1].data_ptr(), sc['y_p'].data_ptr(),
                                 o.data_ptr(), mm, s, self.n, H, shared[r0:r1].data_ptr(),
                                 gate[r0:r1].data_ptr(), st)
        if self.n_cpu and self.cpu_ok:                  # R4-9 0b：最冷的那批由 CPU 补上
            try:
                self._cpu_prefill_part(x, ids, w, out_bf16, m, s)
            except Exception as e:                      # noqa: BLE001
                # R6-30：这里也不能悄悄继续 —— 那批专家没被搬，CPU 又没算成，结果就是错的。直接报错。
                raise RuntimeError('CPU 分担失败（layer %d）：%r；这批专家未搬上 GPU，不能继续' % (self.l, e))
        self._mark_done(m)
        self._pf_early()
        return out_bf16

    # ---------------------------------------------------------------- R4-9 0b：最冷的一批冷专家由 CPU 算
    def _cpu_ids_begin(self, ids, m, s):
        """把本层的路由 ids 拷到 pinned 主机缓冲（异步），记一个 event 供层末消费。"""
        n = m * s
        if self._idp is None or self._idp.numel() < n:
            self._idp = torch.empty(n, dtype=torch.int32, pin_memory=True)
            self._idev = torch.cuda.Event()
        self._idp[:n].copy_(ids.reshape(-1), non_blocking=True)
        self._idev.record(torch.cuda.current_stream())

    def _cpu_prefill_part(self, x, ids, w, out, m, s):
        """对"没搬的那批最冷专家"用 CPU 成批算，结果加进 out。GPU 侧这批专家的表项指向全零行（贡献恰为 0）。

        R6-31（评审）重写：原版是 Python 双重循环（m×s 次字典查找）+ numpy 做 FWHT，8192 行一层要 1–3 秒。
        现在：用查找表向量化挑出落在 CPU 专家上的分配；激活的 bf16→fp32 + 旋转放进 libgcpu（cold_rot_bf16，冷线程池并行）；
        按 R4_PF_CPU_ROWS 行一批调 cold_layer（控制工作缓冲大小）。数学与原版相同。
        超预算只报警、继续算（这批专家没被搬上 GPU，不算就是丢）。
        """
        import ctypes as C0
        t0 = time.perf_counter()
        n = m * s
        if getattr(self, '_idev', None) is None:
            self._cpu_ids_begin(ids, m, s)
        self._idev.synchronize()                            # 只等 ids 那一小段拷贝（不等本层内核）
        idn = self._idp[:n].numpy().reshape(m, s)
        lut = getattr(self, '_cpu_lut', None)
        if lut is None:                                     # 全局专家号 → 主机池行号（不是 CPU 专家的为 -1）
            lut = np.full(NE, -1, dtype=np.int32)
            for e, i in self.local_index.items():
                if i in self.cpu_set and 0 <= e < NE:
                    lut[e] = int(self.cpu_rows[i])
            self._cpu_lut = lut
        valid = (idn >= 0) & (idn < NE)
        rows = np.where(valid, lut[np.clip(idn, 0, NE - 1)], -1)
        if not (rows >= 0).any():
            return
        L = _lib_gcpu()
        if not _S.get('cold_args'):
            L.cold_layer.argtypes = [V, V, V, V, V, V, C0.POINTER(C0.c_int), C0.POINTER(C0.c_int),
                                     C0.POINTER(C0.c_int), C0.POINTER(C0.c_float), C0.c_int, V,
                                     C0.c_int, V]
            L.cold_layer.restype = None
            _S['cold_args'] = True
        if not _S.get('rot_args'):
            L.cold_rot_bf16.argtypes = [V, C0.c_int, V]
            L.cold_rot_bf16.restype = None
            _S['rot_args'] = True
        if _S['cs'] is None:
            _S['cs'] = torch.cuda.Stream()
        with torch.cuda.stream(_S['cs']):                   # ids 已到 → x 早就算完了；在旁路流上拷，不等本层内核
            xh = x.contiguous().view(torch.int16).cpu().numpy()          # [m, H] bf16 位模式
            wn = w.float().cpu().numpy()                                  # [m, s]
        hp = self.hp
        step = max(64, int(_env('R4_PF_CPU_ROWS', '1024')))
        n_hit = n_exp = 0
        for r0 in range(0, m, step):
            r1 = min(m, r0 + step)
            rr = rows[r0:r1]
            ti, ji = np.nonzero(rr >= 0)
            if ti.size == 0:
                continue
            er = rr[ti, ji]
            order = np.argsort(er, kind='stable')
            er, ti, ji = er[order], ti[order], ji[order]
            js, jn = np.unique(er, return_counts=True)
            jt = ti.astype(np.int32)
            jw = wn[r0:r1][ti, ji].astype(np.float32)
            T = r1 - r0
            xf = np.empty((T, H), dtype=np.float32)
            L.cold_rot_bf16(V(xh[r0:r1].ctypes.data), T, V(xf.ctypes.data))
            y = np.zeros((T, H), dtype=np.float32)
            js32, jn32 = js.astype(np.int32), jn.astype(np.int32)
            L.cold_layer(V(hp['gw']['ptr']), V(hp['gs']['ptr']), V(hp['ge']['ptr']),
                         V(hp['dw']['ptr']), V(hp['ds']['ptr']), V(hp['de']['ptr']),
                         js32.ctypes.data_as(C0.POINTER(C0.c_int)), jn32.ctypes.data_as(C0.POINTER(C0.c_int)),
                         jt.ctypes.data_as(C0.POINTER(C0.c_int)), jw.ctypes.data_as(C0.POINTER(C0.c_float)),
                         int(js32.size), V(xf.ctypes.data), T, V(y.ctypes.data))
            out[r0:r1].add_(torch.from_numpy(y).to(out.device).to(out.dtype))
            n_hit += int(ti.size)
            n_exp = max(n_exp, int(js32.size))
        dt = (time.perf_counter() - t0) * 1e3
        self._cpu_n = getattr(self, '_cpu_n', 0) + 1
        budget = float(_env('R4_PF_CPU_MAXMS', '6.0'))
        if self._cpu_n <= 2 or self._cpu_n % 20 == 0:
            _log('CPU 分担（layer %d）：%d 行、%d 个分配、每批最多 %d 个专家，主机 %.2f ms（预算 %.1f）'
                 % (self.l, m, n_hit, n_exp, dt, budget))
        if dt > budget and getattr(self, '_cpu_warned', 0) < 1:
            self._cpu_warned = 1
            _log('!!! CPU 分担 %.2f ms > 预算 %.1f ms（layer %d）—— 继续由 CPU 算（不丢专家）' % (dt, budget, self.l))

    # ---------------------------------------------------------------- 其它接缝
    def setup_router(self, w_rows, top_k=None, renormalize=None, layer=None):
        """R6-8：接 Paiton 原生路由（M.Router + route_scratch）。任何前提不满足都返回 False（退回 Python 路由）。"""
        if _env('R4_ROUTE_NATIVE', '0') != '1':
            return False
        try:
            M, g = grouped()
            if not hasattr(g, 'route_plan') or not hasattr(M, 'Router'):
                _log('原生路由：胶囊没有 route_plan/Router → 不接')
                return False
            if w_rows.shape != (513, H) or (not w_rows.is_contiguous()):
                _log('原生路由：router 权重形状/连续性不符（%s）→ 不接' % (tuple(w_rows.shape),))
                return False
            k = int(top_k if top_k is not None else TOPK)
            self.router_rows = w_rows
            self.router = M.Router(w=w_rows.data_ptr(), n_routed=512, top_k=k, renormalize=int(bool(renormalize)),
                                  shared_gate_row=1, mode=0)
            bytes_needed = max(int(g.route_scratch_bytes(DECODE_MAX_M, 513)), 64)
            key = 'route:%s' % (w_rows.device,)
            buf = _S.get('route_scratch')
            if buf is None or buf.numel() < bytes_needed:
                buf = torch.zeros(bytes_needed, dtype=torch.uint8, device=w_rows.device)
                _S['route_scratch'] = buf
            self.route_scratch = buf
            self.native_route = True
            _log('原生路由已接：Router(top_k=%d, renorm=%s)，route_scratch=%.1f KiB'
                 % (k, bool(renormalize), bytes_needed / 1024))
            return True
        except Exception as e:                        # noqa: BLE001
            _log('!!! 原生路由接入失败（%r）→ 退回 Python 路由' % (e,))
            self.native_route = False
            return False

    def setup_fused(self, moe):
        return False

    def update_expert_map(self):
        return None

    def partial_routed(self, x, loc_map, out, shared_gate):
        """R6-8：原生融合路由（R4_ROUTE_NATIVE=1 且 setup_router 成功、PAITON_FN_MOE_GRAPH=1 时由 moe.py 调用，m <= 64）。

        与镜像 moe_native.partial_routed 同构，但冷路径接的是我们的 A2 邮箱（含 DROP / 直方图）：
          route_plan → ids/w/plan/shared_gate 一次出
          → A2 gcpu_post（按需 drop + 直方图）
          → act_quant_ex → g.layer（用我们的 tab_dec/loc_dec）
          → gcpu_wait_add
        R6-17（评审）：补 _ensure_gcpu()；邮箱一次最多 R4_GC_MAXT 行，超过就分批（装载期的 16/32 行探测会走到这里）；
        加 graph 内时间戳（与 _decode_impl 同一套 tag）。
        """
        if not getattr(self, 'native_route', False):
            raise NotImplementedError('native route 未接（R4_ROUTE_NATIVE=0）')
        _ensure_gcpu()
        maxt = int(_env('R4_GC_MAXT', '24'))
        m_all = x.shape[0]
        if m_all > maxt:
            for r0 in range(0, m_all, maxt):
                r1 = min(m_all, r0 + maxt)
                self._partial_routed_1(x[r0:r1], loc_map, out[r0:r1], shared_gate[r0:r1])
            return out
        return self._partial_routed_1(x, loc_map, out, shared_gate)

    def partial_routed_bw(self, x, out, shared_gate, before_wait):
        """R6-25：同 partial_routed，但在"热专家内核发出之后、等 CPU 冷专家之前"插一段调用方给的 GPU 工作
        （共享专家只依赖 x，放在这里正好和 CPU 算冷专家的时间重叠）。只用于 m <= R4_GC_MAXT 的解码批。"""
        if not getattr(self, 'native_route', False):
            raise NotImplementedError('native route 未接（R4_ROUTE_NATIVE=0）')
        _ensure_gcpu()
        return self._partial_routed_1(x, None, out, shared_gate, before_wait=before_wait)

    def _partial_routed_1(self, x, loc_map, out, shared_gate, before_wait=None):
        g = grouped()[1]
        lib = _lib_gcpu()
        sc = _scratch()
        st = torch.cuda.current_stream().cuda_stream
        m, s = x.shape[0], int(getattr(self, 'top_k', TOPK))
        ids = sc['r_ids'][:m * s].view(m, s)
        wv = sc['r_w'][:m * s].view(m, s)
        g.route_plan(self.router, x.data_ptr(), None, ids.data_ptr(), wv.data_ptr(),
                     shared_gate.data_ptr(), None, self.loc_dec.data_ptr(), self.n,   # R6-17：用我们自己的驻留表（与 g.plan 同参），不是 moe.py 的静态 expert_map
                     m, self.n, sc['plan_d'].data_ptr(), out.data_ptr(), H, None,
                     self.route_scratch.data_ptr(), st)
        # A2 冷路径（与 _decode_impl 同样的 drop / 直方图 / 邮箱）
        dn = drop_n_now()
        _fp = _fuse_on('PRE') and _fuse_lib() is not None
        iv_mail = ids
        if _fp:
            if not self.n_hist:
                _S['hist_skipped'] = 1
            _iv2 = _fuse_bufs('iv_mail_%d_%d' % (m, s), (m, s), ids.dtype)
            _wv2 = _fuse_bufs('wv_out_%d_%d_%d' % (m, s, self.l), (m, s), wv.dtype)
            _iv2.copy_(ids)
            _wv2.copy_(wv)
            _fp = fuse_pre(_iv2, _wv2, self.slot_d, sc['hist_dev'][self.l], m, s, dn,
                           _env('R4_DROP_RENORM', '1') != '0', 1 if self.n_hist else 0)
            if _fp:
                iv_mail = _iv2
                wv = _wv2
        if _drop_dyn_on() and not _fp:
            raise RuntimeError('R4_DROP_DYN=1 但这一层没走前段融合内核（丢弃规则会不一致）')
        if dn and not _fp:
            iv_mail, wv, _drop, _nd = drop_cold_lowest(ids, wv, self.slot_d, dn,
                                                       _env('R4_DROP_RENORM', '1') != '0')
        ts_mark((self.l << 4) | 1)
        r = lib.gcpu_post(self.l, V(x.data_ptr()), V(iv_mail.data_ptr()), V(wv.data_ptr()), m, V(st))
        if r:
            raise RuntimeError(f'gcpu_post({self.l},{m}) = {r}')
        if not self.n_hist:
            _S['hist_skipped'] = 1
        if self.n_hist and not _fp:               # R6-10：融合内核已累加
            n = m * s
            sc['idx_l'][:n].copy_(ids.reshape(-1))
            if self.n_skip:
                sc['hist_dev'][self.l].index_add_(
                    0, sc['idx_l'][:n], 1.0 - self.skip_m_f[sc['idx_l'][:n]])
            else:
                sc['hist_dev'][self.l].index_add_(0, sc['idx_l'][:n], sc['ones'][:n])
        g.act_quant_ex(x.data_ptr(), m, H, sc['a'].data_ptr(), sc['sa'].data_ptr(), 1, st)
        g.layer(self.fmt_gu, sc['plan_d'].data_ptr(), self.tab_dec.data_ptr(), 0, self.n,
                sc['a'].data_ptr(), sc['sa'].data_ptr(), sc['x2'].data_ptr(), sc['s2'].data_ptr(),
                wv.data_ptr(), sc['y'].data_ptr(), sc['cnt'].data_ptr(), out.data_ptr(),
                sc['sync'].data_ptr(), m, s, self.n, H, I, st)
        if before_wait is not None:               # R6-25：与 CPU 冷专家重叠的 GPU 工作（共享专家）
            before_wait()
        ts_mark((self.l << 4) | 2)
        r = lib.gcpu_wait_add(self.l, V(out.data_ptr()), m, V(st))
        if r:
            raise RuntimeError(f'gcpu_wait_add({self.l},{m}) = {r}')
        ts_mark((self.l << 4) | 3)
        return out

    def sh_ok(self):
        g = grouped()[1]
        return self.n >= 2 and self.y_dtype == torch.bfloat16 and hasattr(g, 'prefill_combine_sh')

    def pf_down_fused_ok(self):
        return False


def _stage_rows(layer, buf, c0, c1, done_stream):
    """把主机冷池的 [c0,c1) 行搬进暂存块 buf（R4-9 子项 0：双缓冲 v4 + 转码独立流 + 每块 event 衔接）。

    H2D 在 copy 流（`_S['cs']`）上背靠背；每块的转码在另一条流（`cs2`）上等本块 H2D 的 event 后立刻做，
    所以 H2D 引擎不会在转码期间空转；v4 缓冲两块交替，H2D 复用某块前只等"那块上一次转码读完"的 event。
    整层搬完后在 `done_stream`（= cs2，最后一块的转码流）上记一个事件，服务流等它。
    转码内核的网格按块（默认 8 块 = 每块 41 行），不会长时间占住 CU。

    返回：这笔搬运最后记事件的流（调用者用 stage.ev[b].record(它)）。
    """
    _xfer_args()
    stage = _S['stage']
    n = c1 - c0
    if n <= 0:
        return done_stream
    if _S['cs'] is None:
        _S['cs'] = torch.cuda.Stream()
    cs = _S['cs']
    if stage.cs2 is None:
        stage.cs2 = torch.cuda.Stream()
    cs2 = stage.cs2
    lib = r4.lib()
    ch = stage.chunk
    i = 0
    for i0 in range(0, n, ch):
        nn = min(ch, n - i0)
        b = i % 2
        with torch.cuda.stream(cs):
            if i >= 2 and stage.dual:                   # 双流：v4 块复用要等它上一次的转码读完
                cs.wait_event(stage.free[b])
            off = 0
            for k, sz in zip(_V4K, pf.SZ_V4):
                nb = nn * sz
                if nb and lib.r4_h2d(stage.v4[b].data_ptr() + off,
                                     layer.hp[k]['ptr'] + (c0 + i0) * sz, nb, cs.cuda_stream):
                    raise RuntimeError('r4_h2d 失败（层 %d 块 %d %s）' % (layer.l, i0, k))
                off += nb
            stage.ev_h[i % len(stage.ev_h)].record(cs)
        tstream = cs2 if stage.dual else cs
        with torch.cuda.stream(tstream):
            if stage.dual:
                cs2.wait_event(stage.ev_h[i % len(stage.ev_h)])
            r4.transcode([stage.v4[b].data_ptr() + o for o in _ch_off(nn)],
                         [buf['gu_codes'].data_ptr() + i0 * pf.SZ[0],
                          buf['gu_scales'].data_ptr() + i0 * pf.SZ[1],
                          buf['gu_exp2'].data_ptr() + i0,
                          buf['dn_codes'].data_ptr() + i0 * pf.SZ[3],
                          buf['dn_scales'].data_ptr() + i0 * pf.SZ[4],
                          buf['dn_exp2'].data_ptr() + i0],
                         nn, src_stride=list(pf.SZ_V4), dst_stride=list(pf.SZ), stream=tstream.cuda_stream)
            stage.ev_t[i % len(stage.ev_t)].record(tstream)
            stage.free[b].record(tstream)
        i += 1
    return tstream


# ---------------------------------------------------------------- R6-41：prefill 的格式重排挪到 CPU（显卡只做 H2D）
# 16K 的 PP 现在卡在显卡算力上（每层 87 ms，搬运只要 70 ms），而 v4 → Paiton 的转码也在占显卡。prefill 期间冷专家的 CPU 核是闲的：
# 让它们提前把下一层转码进 pinned 的 Paiton 格式缓冲，显卡只管搬。PAITON_FN_R4_PF_CPUTC=1 打开；需要 libgcpu 里的 r4_tc_cpu。
# 流水：_stage_layer 只把任务丢给一个工作线程（FIFO）；工作线程：等这块主机缓冲上一次 H2D 落地 → 转码 → copy 流上等释放事件 →
# 6 段 H2D → 记 stage.ev[b] → 置"已发出"。主线程在 _prepare 里先等"已发出"再让计算流等 stage.ev[b]。
def _cputc_on():
    return _env('R4_PF_CPUTC', '0') == '1'


def _cputc_state():
    st = _S.get('cputc')
    if st is not None:
        return st
    _xfer_args()
    import queue
    import threading
    lib = _lib_gcpu()
    if not hasattr(lib, 'r4_tc_cpu'):
        raise RuntimeError('R4_PF_CPUTC=1 但 libgcpu 里没有 r4_tc_cpu')
    V = C.c_void_p
    lib.r4_tc_cpu.argtypes = [C.POINTER(V), C.POINTER(C.c_long), C.POINTER(V), C.POINTER(C.c_long), C.c_int, C.c_int,
                              C.POINTER(C.c_int)]
    lib.r4_tc_cpu.restype = C.c_int
    stage = _S['stage']
    R = stage.rows
    nb = max(2, int(_env('R4_PF_CPUTC_BUFS', '2')))
    bufs = _r15_xcode_bufs(R, nb) or [[torch.empty(R * sz, dtype=torch.uint8).pin_memory() for sz in pf.SZ]
                                      for _ in range(nb)]
    cpus = []
    for part in _env('R4_PF_CPUTC_CPUS', _env('R4_COLD_CPUS', '0-17')).split(','):
        a_, _, b_ = part.partition('-')
        cpus += list(range(int(a_), int(b_ or a_) + 1))
    nth = int(_env('R4_PF_CPUTC_THREADS', str(len(cpus))))
    st = {'lib': lib, 'bufs': bufs, 'free': [None] * nb, 'next': 0, 'q': queue.Queue(),
          'issued': [threading.Event() for _ in range(stage.slots)], 'err': None,
          'cpus': (C.c_int * len(cpus))(*cpus), 'nth': nth, 'ms': [], 'n': 0}
    for e in st['issued']:
        e.set()

    def _worker():
        while True:
            layer, b, hi = st['q'].get()
            try:
                t0 = time.perf_counter()
                _r15_cputc_phase(st, 'synchronize', b)
                fe = st['free'][hi]
                if fe is not None:
                    fe.synchronize()               # 这块主机缓冲上一次 H2D 还没落地就不能覆盖
                n = layer.n_keep
                src = (V * 6)(*[layer.hp[k]['ptr'] for k in _V4K])
                dst = (V * 6)(*[t.data_ptr() for t in bufs[hi]])
                _r15_cputc_phase(st, 'r4_tc_cpu', b)
                t1 = time.perf_counter()
                rc = lib.r4_tc_cpu(src, (C.c_long * 6)(*pf.SZ_V4), dst, (C.c_long * 6)(*pf.SZ), int(n), st['nth'], st['cpus'])
                if rc:
                    raise RuntimeError('r4_tc_cpu = %d（layer %d）' % (rc, layer.l))
                t2 = time.perf_counter()
                _r15_cputc_phase(st, 'H2D', b)
                cs = _S['cs']
                _rel_wait(b)
                if _timing_on():
                    _ev_copy(layer.l)[0].record(cs)
                dev = stage.bufs[b]
                h2d = r4.lib().r4_h2d
                for seg, name in enumerate(('gu_codes', 'gu_scales', 'gu_exp2', 'dn_codes', 'dn_scales', 'dn_exp2')):
                    r_ = h2d(dev[name].data_ptr(), bufs[hi][seg].data_ptr(), int(n) * pf.SZ[seg], cs.cuda_stream)
                    if r_:
                        raise RuntimeError('R6-41 H2D 失败（layer %d seg %s rc=%d）' % (layer.l, name, r_))
                fe2 = torch.cuda.Event()
                fe2.record(cs)
                st['free'][hi] = fe2
                stage.ev[b].record(cs)
                if _timing_on():
                    _ev_copy(layer.l)[1].record(cs)
                st['ms'].append(((t1 - t0) * 1e3, (t2 - t1) * 1e3))
                st['n'] += 1
                _r15_cputc_phase(st, 'idle', b)
                if st['n'] in (48, 96) or st['n'] % 960 == 0:
                    m_ = st['ms'][-48:]
                    _log('R6-41：CPU 转码 近 %d 层：等缓冲 中位 %.1f ms，转码 中位 %.1f / 最大 %.1f ms（%d 线程，%.0f MiB/层）'
                         % (len(m_), sorted(x[0] for x in m_)[len(m_) // 2], sorted(x[1] for x in m_)[len(m_) // 2],
                            max(x[1] for x in m_), st['nth'], int(n) * sum(pf.SZ) / 2 ** 20))
                    st['ms'] = st['ms'][-48:]
            except BaseException as ex:            # noqa: BLE001
                st['err'] = ex
                _log('!!! R6-41 转码工作线程出错：%r' % (ex,))
            finally:
                st['issued'][b].set()

    th = threading.Thread(target=_worker, name='r4-cputc', daemon=True)
    th.start()
    _S['cputc'] = st
    _log('R6-41：prefill 转码走 CPU（%d 线程，主机缓冲 %d × %.0f MiB pinned）' % (nth, nb, R * sum(pf.SZ) / 2 ** 20))
    if _r15_cputc_wait_max() != 30:
        _log('R6-41：等待上限=%d s（PAITON_FN_R4_TC_WAIT_MAX）' % _r15_cputc_wait_max())
    return st


def _cputc_submit(layer, b):
    st = _cputc_state()
    if st['err'] is not None:
        raise RuntimeError('R6-41 转码工作线程此前出错：%r' % (st['err'],))
    # 修：块 b 上一份任务还没发出（如出错后 owner 被清空又重搬）→ 先等，免得 clear 丢掉它的"已发出"
    # R6-41 等待上限可配（默认 30 = 原超时）；等待 > 5 s 起每 5 s 打诊断告警
    if not _r15_cputc_wait_ev(st, st['issued'][b], b):
        raise RuntimeError('R6-41：块 %d 上一份转码任务 %d s 未发出' % (b, _r15_cputc_wait_max()))
    hi = st['next']
    st['next'] = (hi + 1) % len(st['bufs'])
    st['issued'][b].clear()
    vf = st.setdefault('vleft', int(_env('R4_PF_CPUTC_VERIFY', '0')))
    st.setdefault('vpend', [False] * len(st['issued']))[b] = vf > 0
    if vf > 0:
        st['vleft'] = vf - 1
    st['q'].put((layer, b, hi))


def _cputc_wait(b):
    st = _S.get('cputc')
    if st is None:
        return
    if not _r15_cputc_wait_ev(st, st['issued'][b], b):
        raise RuntimeError('R6-41：等转码工作线程发出 H2D 超过 %d s（块 %d）'
                           % (_r15_cputc_wait_max(), b))
    if st['err'] is not None:
        raise RuntimeError('R6-41 转码工作线程出错：%r' % (st['err'],))


def _cputc_verify(layer, b):
    """R6-41 自检（调试用，阻塞）：CPU 路径刚把 layer 填进暂存块 b → 再用原 GPU 路径（_stage_rows：v4 分块 H2D + GPU 转码）
    把同一层转进一块小的临时缓冲（按 VROWS 行一段段做，省显存），与块 b 的前 n_keep 行六段逐字节比较。
    不碰 stage.owner / stage.ev / 释放事件；只用 copy 流 + 临时事件，然后主机同步。"""
    st = _S.get('cputc')
    if st is None or not st.get('vpend', [False] * (b + 1))[b]:
        return
    st['vpend'][b] = False
    if torch.cuda.is_current_stream_capturing():
        return
    stage = _S['stage']
    n = int(layer.n_keep)
    stage.ev[b].synchronize()                     # CPU 路径的 H2D 已落地
    VR = max(1, min(stage.rows, int(_env('R4_PF_CPUTC_VROWS', '64'))))
    vb = st.get('vbuf')
    if vb is None:
        dev = stage.bufs[b]['gu_codes'].device
        vb = st['vbuf'] = dict(
            gu_codes=torch.empty(VR, pf.SZ[0], dtype=torch.uint8, device=dev),
            gu_scales=torch.empty(VR, pf.SZ[1], dtype=torch.uint8, device=dev),
            gu_exp2=torch.empty(VR, dtype=torch.int8, device=dev),
            dn_codes=torch.empty(VR, pf.SZ[3], dtype=torch.uint8, device=dev),
            dn_scales=torch.empty(VR, pf.SZ[4], dtype=torch.uint8, device=dev),
            dn_exp2=torch.empty(VR, dtype=torch.int8, device=dev))
    names = ('gu_codes', 'gu_scales', 'gu_exp2', 'dn_codes', 'dn_scales', 'dn_exp2')
    bad = dict.fromkeys(names, 0)
    blk = stage.bufs[b]
    cur = torch.cuda.current_stream()
    for c0 in range(0, n, VR):
        c1 = min(n, c0 + VR)
        done = _stage_rows(layer, vb, c0, c1, _S['cs'])
        e = torch.cuda.Event()
        e.record(done)
        e.synchronize()                           # GPU 路径的 H2D + 转码已落地
        for k in names:
            bad[k] += int((vb[k][:c1 - c0].view(-1).view(torch.uint8) !=
                           blk[k][c0:c1].reshape(-1).view(torch.uint8)).sum().item())
    cur.synchronize()
    tot = sum(bad.values())
    if tot:
        _log('R6-41 自检：layer %d 六段 不一致（不一致字节数 %s，共 %d 行）'
             % (layer.l, ' '.join('%s=%d' % kv for kv in bad.items()), n))
        raise RuntimeError('R6-41 自检：layer %d CPU 转码与 GPU 转码不一致（%d 字节）' % (layer.l, tot))
    _log('R6-41 自检：layer %d 六段 一致（不一致字节数 0，共 %d 行）' % (layer.l, n))
    if st.get('vleft', 0) <= 0 and not any(st['vpend']):
        st['vbuf'] = None                         # 查完了：临时缓冲还给分配器


def _ro_verify(layer, b, segs):
    """R10 问题 4 自检（调试用，阻塞）：rt（_prepare_ro）刚用 GPU 分段转码（主机冷池 UVA 直读 → r4.transcode）把路由到的行
    写进暂存块 b → 对同样的行再用 CPU 转码（libgcpu r4_tc_cpu，= R6-41 旧路径用的同一个函数）转进主机缓冲，六段逐字节比较。
    PAITON_FN_R4_RO_VERIFY=N：查前 N 次 ro 搬运（每次 = 一层），默认 0 = 关（关时只多一次 dict 查）。不一致只打 "!!!" 行、不抛错。"""
    left = _S.get('ro_vleft')
    if left is None:
        try:
            left = int(_env('R4_RO_VERIFY', '0') or 0)
        except ValueError:
            left = 0
        _S['ro_vleft'] = left
    if left <= 0 or not segs or torch.cuda.is_current_stream_capturing():
        return
    _S['ro_vleft'] = left - 1
    st = _cputc_state()
    for e in st['issued']:
        e.wait(timeout=30.0)                         # 转码工作线程手上没有任务（r4_tc_cpu 不和它并发）
    stage = _S['stage']
    stage.ev[b].synchronize()                        # GPU 分段转码已落地
    V = C.c_void_p
    lib = st['lib']
    names = ('gu_codes', 'gu_scales', 'gu_exp2', 'dn_codes', 'dn_scales', 'dn_exp2')
    bad = dict.fromkeys(names, 0)
    blk = stage.bufs[b]
    nrow = 0
    for c0, n in segs:
        host = [torch.empty(n * sz, dtype=torch.uint8) for sz in pf.SZ]
        src = (V * 6)(*[layer.hp[k]['ptr'] + c0 * sz for k, sz in zip(_V4K, pf.SZ_V4)])
        dst = (V * 6)(*[t.data_ptr() for t in host])
        rc = lib.r4_tc_cpu(src, (C.c_long * 6)(*pf.SZ_V4), dst, (C.c_long * 6)(*pf.SZ), int(n), st['nth'], st['cpus'])
        if rc:
            _log('!!! R10-ROV 自检：r4_tc_cpu = %d（layer %d 行 %d+%d）' % (rc, layer.l, c0, n))
            return
        for i, k in enumerate(names):
            g = blk[k][c0:c0 + n].reshape(-1).view(torch.uint8).cpu()
            bad[k] += int((g != host[i][:g.numel()]).sum().item()) + abs(int(g.numel()) - n * pf.SZ[i])
        nrow += n
    tot = sum(bad.values())
    _log('%sR10-ROV 自检：layer %d GPU 分段转码 vs CPU 转码 %s（%d 段 %d 行；不一致字节数 %s）；还剩 %d 次'
         % ('!!! ' if tot else '', layer.l, '不一致' if tot else '逐字节一致', len(segs), nrow,
            ' '.join('%s=%d' % kv for kv in bad.items()), _S['ro_vleft']))


def _rel_record(b):
    """块 b 的"上一个用户的 MoE 已发完"事件（计算流上记）。"""
    st = _S['stage']
    if not hasattr(st, 'rel'):
        st.rel = [torch.cuda.Event(), torch.cuda.Event()]
        st.rel_ok = [False, False]
    st.rel[b].record(torch.cuda.current_stream())
    st.rel_ok[b] = True


def _rel_wait(b):
    """copy 流在复用块 b 之前先等它的释放事件（R4-10b 修：原来不等，存在覆盖在用暂存块的竞争）。"""
    st = _S['stage']
    if _S['cs'] is None:
        _S['cs'] = torch.cuda.Stream()
    if _cputc_on() and not st.uva and __import__('threading').current_thread().name != 'r4-cputc':
        return                                    # R6-41：等释放事件要紧贴 H2D 排进 copy 流 —— 由转码工作线程在发 H2D 前调用
    if getattr(st, 'rel_ok', [False, False])[b]:
        _S['cs'].wait_event(st.rel[b])


def _stage_layer(layer, b):
    """在 copy 流上把一层的冷专家搬进暂存块 b。

    R4-8b 子项 1：默认走 **UVA 直转** —— 转码内核直接从 pinned 主机池读（六段 segment-major 的 src 指针 +
    每段步长），一次调用把整层冷专家转进暂存块。实测（`stage_pcie_mb.py`，层 L00、598.8 MiB/层）：
      * 纯 H2D 上限 13.6 GB/s（46.1 ms/层）；现状（单 v4 块 + 同流 H2D→转码）12.43 GB/s（50.5 ms）；
      * UVA 整层 13.38 GB/s（46.9 ms，逐字节与整层一次一致）；双缓冲 v4 + 转码独立流 13.27 GB/s；
      * 整层一次 H2D 再整层一次转码反而只有 9.57 GB/s（大网格转码内核比 4 块慢 4 倍）。
    所以：省掉 v4 分块缓冲（150 MiB 显存）与一次 PCIe 往返，H2D 引擎不再被转码阻塞。
    `R4_PF_UVA=0` 退回旧的分块 H2D + 转码路径。
    """
    if _S['cs'] is None:
        _S['cs'] = torch.cuda.Stream()
    cs = _S['cs']
    stage = _S['stage']
    if _S.get('arena') is not None:
        _S['arena']['dirty'] = True               # R6-33：共用区要被搬运覆盖 → 缓存失效，回解码前重转
    buf = stage.bufs[b]
    stream = cs.cuda_stream
    n = layer.n_keep                             # R4-11：跳过 / 交给 CPU 的尾部行不搬
    if _timing_on():
        ev0, ev1 = _ev_copy(layer.l)
        ev0.record(cs)
    done = cs
    if n and _cputc_on() and not stage.uva:
        _cputc_submit(layer, b)                   # R6-41：主机上转码 → 纯 H2D（工作线程里发；stage.ev[b] 也在那里记）
        return
    if n and stage.uva:
        r4.transcode([layer.hp[k]['ptr'] for k in _V4K],
                     [buf['gu_codes'].data_ptr(), buf['gu_scales'].data_ptr(), buf['gu_exp2'].data_ptr(),
                      buf['dn_codes'].data_ptr(), buf['dn_scales'].data_ptr(), buf['dn_exp2'].data_ptr()],
                     n, src_stride=list(pf.SZ_V4), dst_stride=list(pf.SZ), stream=stream)
    elif n:
        done = _stage_rows(layer, buf, 0, layer.n_keep, cs)   # 0b：末尾 n_cpu 行不搬（CPU 算）
    stage.ev[b].record(done)
    if _timing_on():
        _ev_copy(layer.l)[1].record(cs)


def _ch_off(nn):
    off, out = 0, []
    for sz in pf.SZ_V4:
        out.append(off)
        off += nn * sz
    return out


def make_experts(n_local, fmt, max_tokens, top_k, tier=None):
    if supported(fmt):
        return FnxExperts(n_local, fmt, max_tokens, top_k, tier)
    log = getattr(MN, 'PAITON_NATIVE', MN.NativeExperts)
    _log('fmt 不支持（%r）：退回 Paiton 原生 %s' % (fmt, getattr(log, '__name__', log)))
    return log(n_local, fmt, max_tokens, top_k)


def supported(fmt):
    return (int((fmt or {}).get('smode', 0)) == 1 and fmt.get('bits_gu') == 3
            and fmt.get('bits_dn') == 3 and int(fmt.get('group', 0)) == 64)


# ---------------------------------------------------------------- R6-16（评审）：把捕获到的 CUDA graph 导出成 DOT（数内核）
# AMD 上每个内核边界有固定的 GPU 侧开销（vLLM 官方博客：MI300X 一层 32 个内核 320 µs → 2 个内核 115 µs），
# 所以"每步多少个内核、都是谁"就是 GPU 侧的账本。PAITON_FN_R4_GRAPH_DUMP=1 时在 capture_end 之后 debug_dump。
def _graph_dump_patch():
    if _env('R4_GRAPH_DUMP', '0') != '1':
        return
    G = torch.cuda.CUDAGraph
    if getattr(G, '_r4_dump', False):
        return
    ob, oe = G.capture_begin, G.capture_end
    st = {'n': 0, 'max': int(_env('R4_GRAPH_DUMP_MAX', '60'))}

    try:
        import ctypes as _ct
        _kc = _ct.CDLL(None)
        _kc.r4_kc_end.argtypes = [_ct.c_char_p]
        _kc.r4_kc_begin, _kc.r4_kc_mark                      # 垫片没预载时这里抛 AttributeError
        _S['kc'] = _kc
        _log('R6-16：内核序列垫片在（LD_PRELOAD）')
    except Exception:                                # noqa: BLE001
        _kc = None

    def cb(self, *a, **k):
        if _kc is not None:
            _kc.r4_kc_begin()
        return ob(self, *a, **k)

    def ce(self, *a, **k):
        r = oe(self, *a, **k)
        try:
            st['n'] += 1
            if _kc is not None:
                p = '/cache/m1/kseq_%03d.txt' % st['n']
                n = _kc.r4_kc_end(p.encode())
                _log('内核序列 → %s（%d 条）' % (p, n))
        except Exception as e:                       # noqa: BLE001
            _log('!!! graph dump 失败（%r）' % (e,))
        return r

    G.capture_begin, G.capture_end, G._r4_dump = cb, ce, True
    _log('R6-16：CUDA graph 导出已挂上（最多 %d 个）' % st['max'])


try:
    _graph_dump_patch()
except Exception as _e:                              # noqa: BLE001
    print('[r4ov] !!! graph dump 挂载失败：%r' % (_e,), flush=True)


# ---------------------------------------------------------------- R6-19（评审）：fp8 线性层的 bf16 权重缓存（替掉 fnq.w8a16 的每次转换）
def install_w8a16():
    """PAITON_FN_R4_W8A16=1：Paiton 的 fnq.w8a16（PAITON_FN_TRUNK_ACT=bf16 时所有 fp8 线性层都走它）每次调用都把整块 fp8 权重
    `.to(bfloat16)` 转一遍（2560×2560 = 6.5 MB 读 + 13 MB 写，实测转换 31–58 µs、GEMM 才 33 µs），每步 ~147 次。
    这里把转换结果缓存下来（数学完全不变：同一个 bf16 权重、同一个 torch.mm、同样乘行尺度），代价是显存
    （o_proj 51 个 × 13 MB + 共享专家 48 × 19.5 MB ≈ 1.6 GB；R4_W8A16_CACHE_MB 设上限，超了的层照旧每次转换）。
    做成 vLLM 自定义算子（算子内部查缓存），所以能进 torch.compile / CUDA graph。只管解码尺寸（<= R4_W8A16_MAX_M 行）。
    注：试过自己写直接读 fp8 的内核（libgcpu 里的 r4_w8a16），两版都比 hipBLASLt 慢（92 / 185 µs 对 85 µs），没有用它。"""
    if _env('R4_W8A16', '0') != '1':
        return False
    try:
        from paiton_vllm_plugin.flashnext import fnq as _fnq
        if getattr(_fnq, '_r4_w8a16', False):
            return True
        from vllm.utils.torch_utils import direct_register_custom_op
        cache = {}
        st = {'bytes': 0, 'cap': int(float(_env('R4_W8A16_CACHE_MB', '1700')) * 2 ** 20), 'miss_cap': 0, 'logged': 0}

        def _r4_w8a16_op(x: torch.Tensor, w: torch.Tensor, ws: torch.Tensor, out: torch.Tensor) -> None:
            if x.shape[0] == 0:
                return
            if x.shape[0] > st['maxm']:                              # prefill 等大批量：原式（行数判断必须在算子里做 ——
                out.copy_(st['orig'](x, w, ws, out.dtype))           # vLLM 用大批量示例追踪，Python 里按行数分支会被定死）
                return
            ar = _S.get('arena')
            if ar is not None and ar['dirty']:
                if torch.cuda.is_current_stream_capturing():
                    if st.get('side') is None:
                        st['side'] = torch.cuda.Stream(device=w.device)
                    _arena_refresh(st['side'])               # 捕获中：缓存必须是好的（指针会被录进图里）
                else:                                        # prefill 步里的小批量（共用区正被暂存占着）：原式，不碰缓存
                    out.copy_(st['orig'](x, w, ws, out.dtype))
                    return
            key = (w.data_ptr(), w.shape[0], w.shape[1])
            wb = cache.get(key)
            if wb is None and st.get('shared_ptrs') is None:
                # 共享专家的两块权重（每层 ~19.5 MB）每 GB 显存换来的时间只有注意力输出投影的 1/4，不如把显存留给热专家：
                # 默认不缓存它们（R4_W8A16_SHARED=1 才缓存）。用前向上下文里登记的 MoE 层认出这些权重。
                ptrs = set()
                try:
                    from vllm.forward_context import get_forward_context
                    for obj in get_forward_context().no_compile_layers.values():
                        for nm in ('shared_w13', 'shared_w2'):
                            t_ = getattr(obj, nm, None)
                            if isinstance(t_, torch.Tensor) and t_.numel():
                                ptrs.add(t_.data_ptr())
                except Exception as e_:                           # noqa: BLE001
                    _log('R6-19：认共享专家权重失败（%r）→ 全部按普通层处理' % (e_,))
                st['shared_ptrs'] = ptrs
                _log('R6-19：共享专家权重 %d 块，%s缓存' % (len(ptrs), '' if st['cache_shared'] else '不'))
            if wb is None and (not st['cache_shared']) and w.data_ptr() in st['shared_ptrs']:
                y = torch.mm(x, w.to(torch.bfloat16).t(), out_dtype=torch.float32)
                y.mul_(ws)
                out.copy_(y)
                return
            if wb is None:
                need = w.shape[0] * w.shape[1] * 2
                if st['bytes'] + need <= st['cap']:
                    # 第一次用到这块权重：在旁路流上转换（不会被正在捕获的 CUDA graph 录进去；实测 vLLM 直接在捕获里跑第一遍，
                    # 所以不能等"捕获之外"的机会）。捕获中的内核只记录不执行，回放时转换早已完成；非捕获时同步等它。
                    if st.get('side') is None:
                        st['side'] = torch.cuda.Stream(device=w.device)
                    aoff = (st.get('arena_off', 0) + 255) // 256 * 256
                    use_ar = ar is not None and aoff + need <= ar['size']
                    with torch.cuda.stream(st['side']):
                        if use_ar:
                            wb = ar['t'][aoff:aoff + need].view(torch.bfloat16).view(w.shape[0], w.shape[1])
                            wb.copy_(w.to(torch.bfloat16))
                            st['arena_off'] = aoff + need
                            st.setdefault('arena_items', []).append((w, wb))
                        else:
                            if ar is not None and not st.get('arena_full'):
                                st['arena_full'] = 1
                                _log('R6-33：共用区放满（%.0f MiB），其余缓存单独分配' % (aoff / 2 ** 20))
                            wb = w.to(torch.bfloat16).contiguous()
                    if not torch.cuda.is_current_stream_capturing():
                        st['side'].synchronize()
                    cache[key] = wb
                    st['bytes'] += need
                    if len(cache) in (1, 25, 50, 100, 147, 200, 300):
                        _log('R6-19：bf16 权重缓存 %d 个，%.0f MiB' % (len(cache), st['bytes'] / 2 ** 20))
                else:
                    st['miss_cap'] += 1
                    if st['miss_cap'] == 1:
                        _log('R6-19：bf16 权重缓存到上限（%.0f MiB），其余层照旧每次转换' % (st['bytes'] / 2 ** 20))
                    wb = w.to(torch.bfloat16)                       # 没缓存上：照原式每次转换
            y = torch.mm(x, wb.t(), out_dtype=torch.float32)
            y.mul_(ws)
            out.copy_(y)

        def _r4_w8a16_fake(x: torch.Tensor, w: torch.Tensor, ws: torch.Tensor, out: torch.Tensor) -> None:
            return None

        direct_register_custom_op(op_name='r4_w8a16', op_func=_r4_w8a16_op, mutates_args=['out'],
                                  fake_impl=_r4_w8a16_fake)
        orig = _fnq.w8a16
        maxm = int(_env('R4_W8A16_MAX_M', '32'))
        fp8 = _fnq.FP8

        st['maxm'], st['orig'] = maxm, orig
        st['cache_shared'] = _env('R4_W8A16_SHARED', '0') == '1'

        def w8a16_r4(x, w, ws, out_dtype):
            if (x.dim() == 2 and w.dim() == 2 and w.dtype == fp8 and w.is_contiguous()
                    and ws.dtype == torch.float32 and ws.dim() == 1
                    and out_dtype in (torch.bfloat16, torch.float32)):
                xb = x.to(torch.bfloat16).contiguous()           # 与原实现一致：激活先落到 bf16
                out = torch.empty(x.shape[0], w.shape[0], dtype=out_dtype, device=x.device)
                torch.ops.vllm.r4_w8a16(xb, w, ws, out)
                return out
            return orig(x, w, ws, out_dtype)

        _fnq.w8a16 = w8a16_r4
        # FNQLinear.apply 里"fnq_op_name + bf16"分支是内联写的（每次 weight.to(bf16) + cat + mm），不经过 w8a16：
        # 纯 fp8 的层（注意力输出投影等）也改走同一个带缓存的算子；带 bf16 分片/int6/有原生实现的层不动。
        orig_apply = _fnq._FNQLinearImpl.apply

        def apply_r4(self, layer, x, bias=None):
            if (getattr(layer, 'fnq_native', None) is None and getattr(layer, 'fnq_op_name', None)
                    and (not self.out_fp32) and x.dtype == torch.bfloat16 and _fnq.act_mode() == 'bf16'
                    and all(f == 'fp8' for f in layer.fnq_fmts) and layer.weight.dim() == 2
                    and layer.weight.shape[0] == sum(layer.fnq_sizes)):
                shape = x.shape
                x2 = x.reshape(-1, shape[-1])
                y = torch.empty(x2.shape[0], layer.weight.shape[0], dtype=x.dtype, device=x.device)
                torch.ops.vllm.r4_w8a16(x2.contiguous(), layer.weight, layer.weight_scale, y)
                if bias is not None:
                    y = y + bias
                return y.reshape(*shape[:-1], y.shape[-1])
            return orig_apply(self, layer, x, bias)

        _fnq._FNQLinearImpl.apply = apply_r4
        _fnq._r4_w8a16 = True
        _S['w8a16_state'] = st
        _log('R6-19：fnq.w8a16 已换成带 bf16 权重缓存的算子（<= %d 行，缓存上限 %.0f MiB）' % (maxm, st['cap'] / 2 ** 20))
        return True
    except Exception as e:                           # noqa: BLE001
        _log('!!! R6-19 w8a16 装不上（%r）→ 保持原路径' % (e,))
        return False


try:
    install_w8a16()
except Exception as _e:                              # noqa: BLE001
    print('[r4ov] !!! w8a16 安装异常：%r' % (_e,), flush=True)


# ---------------------------------------------------------------- R6-24（评审）：MoE 之后的共享专家 + 合并，收进一个注册算子
def install_moe_tail():
    """PAITON_FN_R4_MOE_TAIL=1：moe.py 图模式前向里 `routed + sg[:,None] * _shared_ungated(x).float()` 再 `.to(dtype)`
    这一串（实测每层 ~17 个内核、每步 ~3.9 ms）换成一个注册算子 r4_moe_tail，算子内部：
      gu = w8a8(x, shared_w13)      （走 R6-19 的缓存算子时是 mm + 乘尺度 + 拷贝）
      h  = r4_silu_mul(gu)           （1 个内核，替掉 切片/转 float/silu/乘/转回 5 个）
      s  = w8a8(h, shared_w2)
      out = r4_combine(routed, s, sg)（1 个内核，替掉 广播乘/加/转 dtype）
    行数判断在算子内部（> R4_MOE_TAIL_MAX_M 行或内核不可用时用原式），所以不受 vLLM 追踪的影响。
    只接管"有 router + 有共享专家 + shared_fp8 + 没有 shared_native + 单卡"这一种；其余情况原样。"""
    if _env('R4_MOE_TAIL', '0') != '1':
        return False
    try:
        from paiton_vllm_plugin.flashnext import moe as _moe
        L = _moe.PaitonFNMoE
        if getattr(L, '_r4_tail', False):
            return True
        from vllm.utils.torch_utils import direct_register_custom_op
        maxm = int(_env('R4_MOE_TAIL_MAX_M', '32'))
        st = {'fast': 0, 'slow': 0}

        def _r4_moe_tail_op(x: torch.Tensor, routed: torch.Tensor, sg: torch.Tensor, out: torch.Tensor,
                            layer_name: str) -> None:
            from vllm.forward_context import get_forward_context
            from paiton_vllm_plugin.flashnext.fnq import w8a8
            layer = get_forward_context().no_compile_layers[layer_name]
            m = x.shape[0]
            if m == 0:
                return
            if m <= maxm and _fuse_lib() is not None and x.dtype == torch.bfloat16 and out.dtype == torch.bfloat16:
                si = layer.shared_w13.shape[0] // 2
                gu = w8a8(x, layer.shared_w13, layer.shared_w13_scale, x.dtype)
                h = fuse_silu_mul(gu.contiguous(), si)
                if h is not None:
                    s = w8a8(h, layer.shared_w2, layer.shared_w2_scale, x.dtype)
                    if fuse_combine(routed, s.contiguous(), sg, out):
                        st['fast'] += 1
                        if st['fast'] == 1:
                            _log('R6-24：共享专家 + 合并走融合路径（si=%d）' % si)
                        return
            st['slow'] += 1
            out.copy_(routed + sg[:, None] * layer._shared_ungated(x).float())

        def _r4_moe_tail_fake(x: torch.Tensor, routed: torch.Tensor, sg: torch.Tensor, out: torch.Tensor,
                              layer_name: str) -> None:
            return None

        direct_register_custom_op(op_name='r4_moe_tail', op_func=_r4_moe_tail_op, mutates_args=['out'],
                                  fake_impl=_r4_moe_tail_fake)
        orig_fg = L._forward_graph

        def _forward_graph_r4(self, x):
            if (getattr(self, 'fused', False) or getattr(self.experts, 'router', None) is None
                    or not self.shared_inter or not getattr(self, 'shared_fp8', False)
                    or getattr(self, 'shared_native', None) is not None or self.tp_size > 1):
                return orig_fg(self, x)
            routed = torch.empty(x.shape[0], self.hidden, dtype=torch.float32, device=x.device)
            sg = torch.empty(x.shape[0], dtype=torch.float32, device=x.device)
            torch.ops.vllm.paiton_fn_moe_routed(x, routed, sg, self.prefix)
            out = torch.empty(x.shape[0], self.hidden, dtype=x.dtype, device=x.device)
            torch.ops.vllm.r4_moe_tail(x, routed, sg, out, self.prefix)
            return out

        L._forward_graph = _forward_graph_r4
        L._r4_tail = True
        _log('R6-24：moe 图模式前向的共享专家段已换成 r4_moe_tail 算子（<= %d 行走融合内核）' % maxm)
        return True
    except Exception as e:                           # noqa: BLE001
        _log('!!! R6-24 moe_tail 装不上（%r）→ 保持原路径' % (e,))
        return False


try:
    install_moe_tail()
except Exception as _e:                              # noqa: BLE001
    print('[r4ov] !!! moe_tail 安装异常：%r' % (_e,), flush=True)


# ---------------------------------------------------------------- R9：按层分段两处缺陷的修复 + 显存记账（docs/R9-prefill两处缺陷修复_20261129.md）
def _tailfix_on():
    """R9 缺陷 1：按层分段不再产生 <= 64 行的末段（末两段重分成 (段长-64) + (末段+64)）+ 每个 prefill 步开头给两块暂存记释放栅栏。0 = 旧行为。"""
    return _env('R4_LM_TAILFIX', '1') == '1'


def _memfix_on():
    """R9 缺陷 2：MTP 层的长提示词 MoE（partial_sh）用进程共享的 prefill scratch，不再每段新分配 ~480 MiB。0 = 旧行为。"""
    return _env('R4_LM_MEMFIX', '1') == '1'


# ---------------------------------------------------------------- R8 阶段 1：续算步（单请求、ctx0 > 0）的小 prefill 走解码路径（docs/R8-会话停车_阶段1-2_20261130.md）
# PAITON_FN_R4_CONT_DEC_M=X（默认 0 = 关，行为与旧版逐位相同）：单请求、prefill、ctx0 > 0（续算：会话停车的续算段、长提示词的尾步）、
# 本步 64 < 行数 <= X 时，主模型 MoE 不走 partial_sh（每层先把整层 396 个冷专家搬上卡，≈55 ms/层，48 层 ≈ 2.65 s），
# 改走与 <= 64 行的 prompt 步完全相同的解码路径（partial_routed：热专家在 GPU，冷专家按 24 行一批交给 CPU 邮箱，prompt 行不丢）。
# 第一轮（ctx0 = 0）的提示词、多请求混批、MTP 层一律不动（困惑度提示词不受影响）。
# 每步的覆盖值由停车模块（r8_park.py）写进 _S['r8_step']：cont_dec 0 = 本步关 / 1 = 本步开且上限放宽到 4096（测量用）；rstat 1 = 本步打路由统计。
def _cont_dec_m():
    try:
        return int(_env('R4_CONT_DEC_M', '0') or 0)
    except ValueError:
        return 0


# C2 第一步：首轮（ctx0 = 0）提示词也走解码路径（只测量，默认 0 = 关，与旧版逐位相同）。
def _fresh_dec_m():
    try:
        return int(_env('R4_FRESH_DEC_M', '0') or 0)
    except ValueError:
        return 0


def _fresh_multi_on():
    """FD：=1 时首轮多请求 / 解码+首轮混合批也允许走 C2 解码路径；默认 0 = 逐位原行为。"""
    return _env('R4_FRESH_DEC_MULTI', '0') == '1'


def _fresh_log_all():
    """R15：=1 时 FD 放行日志不限流（每次放行都打，含混合步与首轮多请求步）；默认 0。

    只改日志条件，不改任何判定/数值路径。fd_lp 用它从容器日志里逐轮确认 FD 真的触发。
    """
    return _env('R4_FD_LOG_ALL', '0') == '1'


def _fresh_multi_ok(n, reqs, reqs_padded, tokens_padded, drafts, drafts_per_req,
                    computed, prefilling, cap):
    """首轮多请求 / 解码+首轮混合批能否复用 C2 解码路径（纯判定，便于离线单测）。

    n               = 本步总行数（input_batch.num_tokens）
    reqs            = 本步请求数（input_batch.num_reqs）
    reqs_padded     = num_reqs_after_padding（有假请求时 != reqs）
    tokens_padded   = num_tokens_after_padding（有 padding 行时 != n）
    drafts          = num_draft_tokens（全步 MTP 草稿总数）
    drafts_per_req  = num_draft_tokens_per_req（[num_reqs]；无草稿时为 None）
    computed        = 每个请求已算词元数（num_computed_tokens_np）
    prefilling      = 每个请求是否 prefill（is_prefilling_np）
    cap             = 总行数上限（R4_FRESH_DEC_M，生产 640；<=0 = 关）

    允许两种步：
      1) 全部是首轮 prefill（computed == 0、无草稿）；
      2) 解码行（prefilling == False、computed > 0，可带 MTP 草稿）+ 首轮 prefill 行
         （prefilling == True、computed == 0、无草稿）混合。
    只要有一个 prefill 请求是 computed > 0（中途续算）或带草稿，就不放行；
    全解码步（没有 prefill 请求）也不放行（不在本开关范围）。
    """
    if cap <= 0 or n <= 64 or n > cap:
        return False
    if reqs < 1 or reqs_padded != reqs or tokens_padded != n:
        return False
    if len(computed) < reqs or len(prefilling) < reqs:
        return False
    if drafts and drafts_per_req is None:
        return False                     # 有草稿但拿不到逐请求归属 → 保守不放行
    if drafts_per_req is not None and len(drafts_per_req) < reqs:
        return False
    if drafts and drafts_per_req is not None:
        if sum(int(drafts_per_req[i]) for i in range(reqs)) != int(drafts):
            return False
    n_pre = 0
    for i in range(reqs):
        d = int(drafts_per_req[i]) if drafts_per_req is not None else 0
        if bool(prefilling[i]):
            # 首轮 prefill：ctx0 == 0 且不能带 MTP 草稿
            if int(computed[i]) != 0 or d != 0:
                return False
            n_pre += 1
        else:
            # 解码行：必须已经算过（computed > 0），草稿可有（MTP 验证行）
            if int(computed[i]) <= 0:
                return False
    return n_pre >= 1                   # 至少一条首轮 prefill；全解码步不放行


def _cont_rt_m():
    try:
        return int(_env('R4_CONT_RT_M', '0') or 0)
    except ValueError:
        return 0


def _cont_rt_ok(m, layer):
    """R8 阶段 1（b）：续算步 X < 行数 <= Y（X = R4_CONT_DEC_M，Y = R4_CONT_RT_M，默认 0 = 关）走 prefill 路径，但每层**等路由出来、
    只把本步真正路由到的冷专家**搬上卡（_prepare 的 ro 分支），不预取后面的层。搬进暂存块的字节与整层搬运逐字节相同、
    prefill 内核只读被路由到的行 → 结果应与旧路径逐位相同（窗口里核对）。"""
    Y = _cont_rt_m()
    if not Y or m <= 64:
        return False
    ov = _S.get('r8_step') or {}
    if ov.get('cont_rt') == 0:
        return False
    if ov.get('cont_rt') != 1 and (ov.get('cont_dec') == 1 or m > Y or (ov.get('cont_dec') != 0 and m <= _cont_dec_m())):
        return False
    if m > 4096:
        return False
    c = _LM.get('cont')
    if c is None or c[0] != m or c[1] <= 0:
        return False
    ex = getattr(layer, 'experts', None)
    if (ex is None or not hasattr(ex, '_paiton_prefill_sh') or getattr(ex, 'pf_batching', False) or ex.n_cpu
            or ex.n_skip or _S.get('stage') is None or not hasattr(ex, 'hidx_np')):
        return False
    return not torch.cuda.is_current_stream_capturing()


def _cont_dump(ex, x, out, m):
    """R10 问题 4 诊断（调试用，每层同步一次）：续算步（ctx0 > 0、m > 64、走 partial_sh）每层打一行 MoE 输入 x 与输出 out 的
    整体和 / 绝对值和 / 最后一行绝对值和（float64），用来把 rt 续算、rt 切块冷算、oldx 续算逐层对齐，找第一处明显分开的层。
    PAITON_FN_R4_CONT_DUMP=N：记前 N 个续算步，默认 0 = 关（关时只多一次 dict 查）。不改任何计算。"""
    left = _S.get('cdump')
    if left is None:
        try:
            left = int(_env('R4_CONT_DUMP', '0') or 0)
        except ValueError:
            left = 0
        _S['cdump'] = left
    if left <= 0 or torch.cuda.is_current_stream_capturing():
        return
    c = _LM.get('cont')
    if c is None or c[0] != m or c[1] <= 0:
        return
    L = getattr(ex, 'l', None) if '_paiton_prefill_sh' in type(ex).__dict__ or hasattr(type(ex), '_paiton_prefill_sh') else None
    if L is None:
        return                                    # r10w4：MTP 层的 NativeExperts 没有 .l（不是覆盖层的专家类）→ 跳过，不再整层崩
    xs, os_ = x.float(), out.float()
    v = torch.stack([xs.sum(), xs.abs().sum(), os_.sum(), os_.abs().sum(), xs[-1].abs().sum(), os_[-1].abs().sum()]).double().cpu().tolist()
    _log('R10-CDUMP #%d ctx0=%d m=%d layer %d %s x=%.9e/%.9e out=%.9e/%.9e last x=%.9e out=%.9e'
         % (_S.get('cdump_k', 0), c[1], m, L, 'rt' if _S.pop('ro_last_l', None) == L else 'old', *v))
    order = _S.get('order') or ()
    if order and L == order[-1]:
        _S['cdump'] = left - 1
        _S['cdump_k'] = _S.get('cdump_k', 0) + 1


def _cont_dec_ok(m, layer):
    if m <= 64:
        return False
    c = _LM.get('cont')
    if c is None or c[0] != m or c[1] < 0:
        return False
    ov = (_S.get('r8_step') or {})
    if c[1] > 0:
        # 续算（ctx0 > 0）：行为与 R8 版一字不改。
        X = _cont_dec_m()
        if not X:
            return False
        if ov.get('cont_dec') == 0 or ov.get('cont_rt') == 1:
            return False
        lim = 4096 if ov.get('cont_dec') == 1 else X
    else:
        # 首轮（ctx0 = 0，C2 第一步）：只认本步覆盖值 fresh_dec 和开关 R4_FRESH_DEC_M；
        # 不受 cont_dec / cont_rt 影响（它们只管续算）。
        fo = ov.get('fresh_dec')
        if fo == 0:
            return False
        lim = 4096 if fo == 1 else _fresh_dec_m()
        if not lim:
            return False
    if m > lim:
        return False
    ex = getattr(layer, 'experts', None)
    if ex is None or not hasattr(ex, '_paiton_prefill_sh') or not getattr(ex, 'native_route', False):
        return False
    return not torch.cuda.is_current_stream_capturing()


def _rstat_on(m, layer):
    if m < 16 or torch.cuda.is_current_stream_capturing():
        return False
    if _env('R4_RSTAT', '0') != '1' and (_S.get('r8_step') or {}).get('rstat') != 1:
        return False
    ex = getattr(layer, 'experts', None)
    return ex is not None and hasattr(ex, '_paiton_prefill_sh') and getattr(ex, 'slot_d', None) is not None


def _rstat(layer, x, m):
    """R8 测量（默认关）：本层被路由到的不同专家数、其中冷专家数、冷分配占比、每 24 行块里的不同冷专家数。
    用 Python 路由（layer.route）另算一遍 —— 只读，不影响本步的计算；每层同步一次，只在测量时开。"""
    ex = layer.experts
    _w, ids = layer.route(x)
    ids = ids.reshape(m, -1).long()
    ok = (ids >= 0) & (ids < NE)
    idc = ids.clamp(0, NE - 1)
    cold_a = (ex.slot_d[idc] < 0) & ok
    u = torch.unique(idc[ok])
    nu = int(u.numel())
    nc = int((ex.slot_d[u] < 0).sum().item())
    ch = (torch.arange(m, device=ids.device) // 24)[:, None].expand_as(ids)
    key = torch.unique((ch * NE + idc)[cold_a])
    nch = (m + 23) // 24
    per = float(key.numel()) / nch
    pool = int((ex.slot_d < 0).sum().item())
    r = _S.setdefault('rst', {'m': m, 'rows': []})
    if r['m'] != m:
        r['m'], r['rows'] = m, []
    r['rows'].append((nu, nc, float(cold_a.float().mean().item()), per, pool))
    if ex.l == _S['order'][-1] and r['rows']:
        rows = r['rows']
        n = len(rows)
        _log('R8-RSTAT m=%d 层=%d：每层不同专家 均值 %.1f（最少 %d 最多 %d）；其中冷 均值 %.1f（最少 %d 最多 %d，冷池 %d）；'
             '冷分配占 %.1f%%；每 24 行块的不同冷专家 均值 %.1f'
             % (m, n, sum(a[0] for a in rows) / n, min(a[0] for a in rows), max(a[0] for a in rows),
                sum(a[1] for a in rows) / n, min(a[1] for a in rows), max(a[1] for a in rows),
                rows[0][4], 100.0 * sum(a[2] for a in rows) / n, sum(a[3] for a in rows) / n))
        r['rows'] = []


def _lm_tail_guard(ex):
    """兜底：按层分段的末段如果还是走了解码路径（TAILFIX=1 时不应出现），补记这一层暂存块的释放事件（与 prefill 路径一致）。"""
    lm = _S.get('lm_seg')
    if lm is None or lm[0] != lm[1] - 1 or not _tailfix_on() or not hasattr(ex, '_pf_early'):
        return
    n = _LM.get('tail_guard', 0) + 1
    _LM['tail_guard'] = n
    if n <= 2:
        _log('!!! R9：按层分段的末段走了解码路径（不应出现）→ 补记释放事件（第 %d 次）' % n)
    ex._pf_early()


def _mn_partial_sh(self, x, w, ids, loc_map, shared, gate, out_bf16):
    """R9：Paiton 原生专家类（MTP 层）的 partial_sh，逐行照抄 /opt/r4/moe_native_paiton.py 的 partial_sh，
    只把每段的 a / sa / plan / x2 / s2 / y 换成 _scratch() 里的共享 prefill 缓冲（同一条流串行使用；主模型的 MoE 此时已全部发完）。
    原实现这些都是 torch.empty（内容未初始化），所以换成复用缓冲不改变数值。尺寸/类型对不上就整次退回原实现。"""
    mod = sys.modules.get(type(self).__module__)
    try:
        M, g = mod.grouped()
        m, s = ids.shape
        Hm, Im, dmax = mod.H, mod.I, mod.DECODE_MAX_M
        step = min(m, max(dmax + 1, int(os.environ.get('PAITON_FN_MOE_PREFILL_ROWS', '2048'))))
        sc = _scratch()
        sizes = {step, m % step} - {0}
        why = None
        if not (m > dmax and self.sh_ok()):
            why = 'm/sh'
        elif not self.amode or Hm != H or Im != I:
            why = 'amode/dims'
        elif sc['y_p'].dtype != torch.bfloat16:
            why = 'y dtype'
        elif sc['a_p'].numel() < m * Hm or sc['sa_p'].numel() < m:
            why = 'a_p'
        elif (sc['x2_p'].numel() < step * s * Im or sc['s2_p'].numel() < step * s * (Im // 128)
              or sc['y_p'].numel() < step * s * Hm):
            why = 'x2/s2/y'
        elif any(sc['plan_p'].numel() < int(g.plan_words(mm, s, self.n, prefill=True)) for mm in sizes):
            why = 'plan'
    except Exception as e:                           # noqa: BLE001
        why = repr(e)
    if why is not None:
        k = 'mn_fb_' + why[:20]
        if not _S.get(k):
            _S[k] = 1
            _log('R9：MTP partial_sh 用不了共享 scratch（%s）→ 原实现' % why)
        return self.partial_sh(x, w, ids, loc_map, shared, gate, out_bf16)
    x, w, ids = (x.contiguous(), w.contiguous(), ids.contiguous())
    pids = mod.t6_plan_ids(w, ids)
    st = torch.cuda.current_stream().cuda_stream
    a, sa = sc['a_p'], sc['sa_p']
    g.act_quant_ex(x.data_ptr(), m, Hm, a.data_ptr(), sa.data_ptr(), 1, st)
    cnt, n_glob = (self.scratch['cnt'].data_ptr(), loc_map.shape[0])
    plan, x2, s2, y = sc['plan_p'], sc['x2_p'], sc['s2_p'], sc['y_p']
    for r0 in range(0, m, step):
        r1 = min(m, r0 + step)
        mm = r1 - r0
        o = out_bf16[r0:r1]
        g.prefill_plan(pids[r0:r1].data_ptr(), loc_map.data_ptr(), n_glob, mm, s, self.n, plan.data_ptr(), 0, Hm, st)
        self._cold(pids[r0:r1], mm * s, loc_map, self.src.data_ptr(), st)
        g.prefill_gate_up(self.fmt_pgu, plan.data_ptr(), self.src.data_ptr(), 0, self.n, a.data_ptr() + r0 * Hm,
                          sa.data_ptr() + r0 * 4, x2.data_ptr(), s2.data_ptr(), mm, s, self.n, Hm, Im, st)
        if mod.PF_DOWN_FUSED and self.pf_down_fused_ok():
            fuse = M.PfFuse()
            fuse.mode, fuse.no_local_rows = (2, 1)
            fuse.shared, fuse.shared_gate = (shared[r0:r1].data_ptr(), gate[r0:r1].data_ptr())
            g.prefill_down_fused(self.fmt_dn, plan.data_ptr(), self.src.data_ptr(), 0, self.n, x2.data_ptr(), s2.data_ptr(),
                                 w[r0:r1].data_ptr(), y.data_ptr(), cnt, o.data_ptr(), mm, s, self.n, Hm, Im, fuse, st)
            continue
        for e_lo, e_hi in ((0, self.n - 1), (self.n - 1, self.n)):
            g.prefill_down(self.fmt_dn, plan.data_ptr(), self.src.data_ptr(), e_lo, e_hi, x2.data_ptr(), s2.data_ptr(),
                           w[r0:r1].data_ptr(), y.data_ptr(), cnt, o.data_ptr(), mm, s, self.n, Hm, Im, st)
        g.prefill_combine_sh(plan.data_ptr(), w[r0:r1].data_ptr(), y.data_ptr(), o.data_ptr(), mm, s, self.n, Hm,
                             shared[r0:r1].data_ptr(), gate[r0:r1].data_ptr(), st)
    n_ = _S.get('mn_sh_n', 0) + 1
    _S['mn_sh_n'] = n_
    if n_ <= 2:
        _log('R9：MTP 层 partial_sh 走共享 scratch（m=%d，每段 %d 行；第 %d 次）' % (m, step, n_))
    return out_bf16


def _vram_on():
    return _env('R4_VRAM_LOG', '0') == '1'


def _tbytes(o):
    tot = 0
    if isinstance(o, torch.Tensor):
        return o.numel() * o.element_size() if o.is_cuda else 0
    if isinstance(o, dict):
        for v in o.values():
            tot += _tbytes(v)
    elif isinstance(o, (list, tuple)):
        for v in o:
            tot += _tbytes(v)
    return tot


def _vram_log(tag, extra=''):
    """R9 显存记账（PAITON_FN_R4_VRAM_LOG=1 才打）：torch 已分配 / 已保留 / 设备空闲 / 上次记账以来的峰值 /
    保留未用（及其中最大一块）/ 分配重试次数，再加几类大户。打完把峰值计数清零（下一行的峰值 = 两行之间的峰值）。"""
    if not _vram_on():
        return
    try:
        M_ = 2 ** 20
        a = torch.cuda.memory_allocated()
        r = torch.cuda.memory_reserved()
        pk = torch.cuda.max_memory_allocated()
        fr, _tot = torch.cuda.mem_get_info()
        ms = torch.cuda.memory_stats()
        big = inact = 0
        nseg = 0
        if _env('R4_VRAM_SNAP', '1') == '1':
            for seg in torch.cuda.memory_snapshot():
                nseg += 1
                for blk in seg.get('blocks', ()):
                    if blk.get('state') == 'inactive':
                        inact += blk.get('size', 0)
                        big = max(big, blk.get('size', 0))
        h = {}
        sc = _S.get('scratch')
        h['scratch'] = _tbytes(sc) if sc else 0
        ar = _S.get('arena')
        h['arena'] = int(ar['t'].numel()) if ar else 0
        stg = _S.get('stage')
        h['stage'] = 0 if (stg is None or ar) else _tbytes(stg.bufs)
        w8 = _S.get('w8a16_state') or {}
        h['w8_own'] = max(0, int(w8.get('bytes', 0)) - int(w8.get('arena_off', 0))) if w8 else 0
        h['fuse'] = _tbytes(_S.get('fuse_bufs') or {})
        h['outb'] = _tbytes(_S.get('outb') or {})
        try:
            from paiton_vllm_plugin.flashnext import subchunk as _SC
            h['sc_pers'] = _tbytes(getattr(_SC, '_PERS', {}) or {})
        except Exception:                        # noqa: BLE001
            h['sc_pers'] = -1
        mdl = _LM.get('model')
        h['mtp_hid'] = _tbytes(getattr(mdl, '_mtp_hidden_buffer', None)) if mdl is not None else -1
        cs = _S.get('cputc')
        h['cputc_v'] = _tbytes(cs.get('vbuf')) if cs else 0
        _log('R9-VRAM %-10s %s| 已分配 %.0f 已保留 %.0f 设备空闲 %.0f 峰值 %.0f MiB | 保留未用 %.0f（快照 %.0f，最大一块 %.0f，%d 段）'
             '| 重试 %d OOM %d | 大户 %s'
             % (tag, extra, a / M_, r / M_, fr / M_, pk / M_, (r - a) / M_, inact / M_, big / M_, nseg,
                ms.get('num_alloc_retries', 0), ms.get('num_ooms', 0),
                ' '.join('%s=%.0f' % (k, v / M_) for k, v in h.items())))
        torch.cuda.reset_peak_memory_stats()
    except Exception as e:                       # noqa: BLE001
        _log('R9-VRAM 记账失败（忽略）：%r' % (e,))


# ---------------------------------------------------------------- R6-25（评审）：整个 MoE（路由 + 热 + 共享 + 冷 + 合并）一个算子，共享专家与 CPU 冷专家重叠
def install_moe_full():
    """PAITON_FN_R4_MOE_FULL=1：图模式前向里的 `paiton_fn_moe_routed` + 共享专家 + 合并，换成一个算子 r4_moe_full。
    算子内部的顺序：route_plan → 发冷专家票据 → 热专家内核 → **共享专家（gu / silu / down）** → 等 CPU 冷专家 → 合并。
    共享专家只依赖 x，原来排在"等冷专家"之后；挪到之前后，它的 GPU 时间藏进了 CPU 算冷专家的那段等待里。
    解码批（m <= min(R4_MOE_TAIL_MAX_M, R4_GC_MAXT)）才走这条；其余情况在算子内部用原来的顺序和原式。"""
    if _env('R4_MOE_FULL', '0') != '1':
        return False
    try:
        from paiton_vllm_plugin.flashnext import moe as _moe
        L = _moe.PaitonFNMoE
        if getattr(L, '_r4_full', False):
            return True
        from vllm.utils.torch_utils import direct_register_custom_op
        maxm = min(int(_env('R4_MOE_TAIL_MAX_M', '32')), int(_env('R4_GC_MAXT', '24')))
        st = {'fast': 0, 'slow': 0}

        def _r4_moe_full_op(x: torch.Tensor, out: torch.Tensor, layer_name: str) -> None:
            from vllm.forward_context import get_forward_context
            from paiton_vllm_plugin.flashnext.fnq import w8a8
            layer = get_forward_context().no_compile_layers[layer_name]
            m = x.shape[0]
            if m == 0:
                return
            x = x.contiguous()
            if _rstat_on(m, layer):                    # R8 测量（默认关）
                try:
                    _rstat(layer, x, m)
                except Exception as e:               # noqa: BLE001
                    _log('!!! R8-RSTAT 失败（%r）→ 本进程关闭' % (e,))
                    os.environ['PAITON_FN_R4_RSTAT'] = '0'
                    _S['r8_step'] = {}
            if m > 64 and _cont_dec_ok(m, layer):
                # R8 阶段 1：续算步的小 prefill 走 <= 64 行 prompt 步的同一条路径（_moe._routed_op 的 m <= 64 分支 + 本算子 slow 分支）
                routed = torch.empty(m, layer.hidden, dtype=torch.float32, device=x.device)
                sg = torch.empty(m, dtype=torch.float32, device=x.device)
                layer.experts.partial_routed(x, layer.expert_map, routed, sg)
                out.copy_(routed + sg[:, None] * layer._shared_ungated(x).float())
                if _LM['cont'][1] > 0:
                    st['cd'] = st.get('cd', 0) + 1
                    if st['cd'] <= 2 or st['cd'] % 4800 == 0:
                        _log('R8：续算步 MoE 走解码路径（m=%d，ctx0=%d，上限 %d；第 %d 层次）'
                             % (m, _LM['cont'][1], _cont_dec_m(), st['cd']))
                else:
                    # C2 第一步：首轮步走解码路径（单独的计数器，日志每 2 次 + 每 4800 层次一行）
                    st['fd'] = st.get('fd', 0) + 1
                    if st['fd'] <= 2 or st['fd'] % 4800 == 0:
                        _log('R8：首轮步 MoE 走解码路径（m=%d，上限 %d；第 %d 层次）'
                             % (m, 4096 if (_S.get('r8_step') or {}).get('fresh_dec') == 1 else _fresh_dec_m(),
                                st['fd']))
                return
            if m > 64:
                # R6-28：长提示词用 Paiton 非图模式的那条完整路径（partial_sh：专家 + 共享专家一起做，支持 R4_PF_CPU_FRAC 的
                # CPU 分担）。图模式的 _routed_op 在 m > 64 时走的是不带共享专家的 partial，PP 低约 7%，也不支持 CPU 分担。
                ex_ = layer.experts
                if (_env('R4_PF_SH', '1') == '1' and out.dtype == torch.bfloat16 and out.is_contiguous()
                        and hasattr(ex_, 'sh_ok') and ex_.sh_ok()):
                    # R6-29：直接走"专家 + 共享专家一起做"的 partial_sh（Paiton 的 _prefill_partial 里那几行；单卡没有
                    # all-reduce，结果直接写 out）。只有这条支持 R4_PF_CPU_FRAC（最冷的一部分冷专家不搬、由 CPU 算）。
                    w_, ids_ = layer.route(x)
                    sg_ = torch.sigmoid(_moe.router_logits(x, layer.shared_gate_weight)).reshape(-1).contiguous()
                    sh_ = _moe._shared_eager(layer, x).contiguous()
                    if not hasattr(ex_, '_paiton_prefill_sh') and _memfix_on():
                        _mn_partial_sh(ex_, x, w_, ids_, layer.expert_map, sh_, sg_, out)   # R9：MTP 层用共享 scratch
                    elif _cont_rt_ok(m, layer):
                        _S['ro'] = ids_                       # R8：本层只搬路由到的冷专家（_prepare / _pf_early 的 ro 分支）
                        try:
                            ex_.partial_sh(x, w_, ids_, layer.expert_map, sh_, sg_, out)
                        finally:
                            _S['ro'] = None
                        st['rt'] = st.get('rt', 0) + 1
                        if st['rt'] <= 2 or st['rt'] % 4800 == 0:
                            _log('R8：续算步只搬路由到的冷专家（m=%d，ctx0=%d，区间 (%d, %d]；第 %d 层次；本层搬 %s 行）'
                                 % (m, _LM['cont'][1], _cont_dec_m(), _cont_rt_m(), st['rt'], _S.get('ro_last')))
                    else:
                        ex_.partial_sh(x, w_, ids_, layer.expert_map, sh_, sg_, out)
                    if _S.get('cdump', 1) > 0:
                        _cont_dump(ex_, x, out, m)              # R10 问题 4 诊断（PAITON_FN_R4_CONT_DUMP=N，默认 0 = 关）
                    if not st.get('sh_logged'):
                        st['sh_logged'] = 1
                        _log('R6-29：长提示词走 partial_sh（m=%d）' % m)
                    return
                layer.compute_partial(x, out)
                return
            routed = torch.empty(m, layer.hidden, dtype=torch.float32, device=x.device)
            sg = torch.empty(m, dtype=torch.float32, device=x.device)
            ex = layer.experts
            if (m <= maxm and _fuse_lib() is not None and x.dtype == torch.bfloat16 and out.dtype == torch.bfloat16
                    and hasattr(ex, 'partial_routed_bw') and getattr(ex, 'native_route', False)):
                si = layer.shared_w13.shape[0] // 2
                hold = {}

                def bw():
                    gu = w8a8(x, layer.shared_w13, layer.shared_w13_scale, x.dtype)
                    h = fuse_silu_mul(gu.contiguous(), si)
                    if h is None:
                        raise RuntimeError('r4_silu_mul 不可用')
                    hold['s'] = w8a8(h, layer.shared_w2, layer.shared_w2_scale, x.dtype).contiguous()

                ex.partial_routed_bw(x, routed, sg, bw)
                if not fuse_combine(routed, hold['s'], sg, out):
                    raise RuntimeError('r4_combine 不可用')
                _lm_tail_guard(ex)
                st['fast'] += 1
                if st['fast'] == 1:
                    _log('R6-25：整个 MoE 走一个算子，共享专家排在等冷专家之前（si=%d）' % si)
                return
            st['slow'] += 1
            _moe._routed_op(x, routed, sg, layer_name)               # 原顺序（含 m > 64 的 prefill 路由）
            out.copy_(routed + sg[:, None] * layer._shared_ungated(x).float())
            _lm_tail_guard(ex)

        def _r4_moe_full_fake(x: torch.Tensor, out: torch.Tensor, layer_name: str) -> None:
            return None

        direct_register_custom_op(op_name='r4_moe_full', op_func=_r4_moe_full_op, mutates_args=['out'],
                                  fake_impl=_r4_moe_full_fake)
        orig_fg = L._forward_graph

        def _forward_graph_full(self, x):
            if (getattr(self, 'fused', False) or getattr(self.experts, 'router', None) is None
                    or not self.shared_inter or not getattr(self, 'shared_fp8', False)
                    or getattr(self, 'shared_native', None) is not None or self.tp_size > 1):
                return orig_fg(self, x)
            out = torch.empty(x.shape[0], self.hidden, dtype=x.dtype, device=x.device)
            torch.ops.vllm.r4_moe_full(x, out, self.prefix)
            return out

        L._forward_graph = _forward_graph_full
        L._r4_full = True
        _log('R6-25：moe 图模式前向已换成 r4_moe_full 算子（<= %d 行时共享专家与 CPU 冷专家重叠）' % maxm)
        return True
    except Exception as e:                           # noqa: BLE001
        _log('!!! R6-25 moe_full 装不上（%r）→ 保持原路径' % (e,))
        return False


try:
    install_moe_full()
except Exception as _e:                              # noqa: BLE001
    print('[r4ov] !!! moe_full 安装异常：%r' % (_e,), flush=True)


# ---------------------------------------------------------------- R6-2（评审）：长提示词按层走完整段（每层冷专家只搬一遍）
# 方案见 docs/R6-2_实现方案.md。PAITON_FN_R4_LAYER_MAJOR=1 打开；段长 R4_LM_ROWS（默认 4096，必须是 4 的倍数）。
# 做法：包 MambaHybridModelState.prepare_attn，为"单请求、prefill、行数 > 段长"的步生成分段计划（复用 Paiton subchunk.build_plan：
# 每段一份 attn metadata / slot mapping，seq_lens = 已算 + 段尾，GDN/PLE 的状态靠它衔接）；再包 Qwen4ExpModel.forward，
# 把"按层循环"换成"每层：每段算一遍"，每段切换 forward context。层间状态按段保留（hidden [T,4H] 等）。
_LM = {'plan': None, 'n': 0, 'skip': {}}


def _bounds_tf(n, r):
    """R9：subchunk.bounds 的替身 —— 段长 r 切 n 行；末段 <= DECODE_MAX_M（64）行时，把最后两段重新分成
    (r - 64) + (末段 + 64) 行：每段都 > 64 行（走 prefill 路径、按正常流程记释放事件）且 <= r 行（不超过段长；
    r9a 实测并成 > 4096 行的一段数值离 4096 行的算法很远），新段界仍是 64 的倍数。"""
    b = [(a, min(a + r, n)) for a in range(0, n, r)]
    if len(b) >= 2 and b[-1][1] - b[-1][0] <= DECODE_MAX_M and r - DECODE_MAX_M > DECODE_MAX_M:
        a0 = b[-2][0]
        cut = a0 + r - DECODE_MAX_M
        b[-2] = (a0, cut)
        b[-1] = (cut, n)
    return b


def _vram_dump(top=45):
    """诊断：列出显存里最大的张量（按底层存储去重），找出按行数上限定大小的缓冲。"""
    import gc
    seen = {}
    def _add(o):
        try:
            if isinstance(o, torch.Tensor) and o.is_cuda:
                st = o.untyped_storage()
                k = st.data_ptr()
                nb = st.nbytes()
                if k not in seen or o.numel() > seen[k][1]:
                    seen[k] = (nb, o.numel(), tuple(o.shape), str(o.dtype).replace('torch.', ''))
        except Exception:                            # noqa: BLE001
            pass

    for o in gc.get_objects():                       # 张量本身不在 gc 里，要从装它的容器里找
        try:
            if isinstance(o, dict):
                for v in list(o.values()):
                    _add(v)
            elif isinstance(o, (list, tuple)):
                for v in o:
                    _add(v)
            else:
                _add(o)
        except Exception:                            # noqa: BLE001
            pass
    tot = sum(v[0] for v in seen.values())
    _log('## 显存清单：张量存储 %d 个共 %.2f GiB；torch 已分配 %.2f / 已保留 %.2f GiB'
         % (len(seen), tot / 2**30, torch.cuda.memory_allocated() / 2**30, torch.cuda.memory_reserved() / 2**30))
    agg = {}
    for nb, _n, shp, dt in seen.values():
        key = (shp, dt, nb)
        agg[key] = agg.get(key, 0) + 1
    rows = sorted(((nb * c, c, shp, dt, nb) for (shp, dt, nb), c in agg.items()), reverse=True)[:top]
    for totb, c, shp, dt, nb in rows:
        _log('## 显存清单  %8.1f MiB = %4d 个 × %8.1f MiB  %s %s' % (totb / 2**20, c, nb / 2**20, dt, list(shp)))


def install_layer_major():
    if _env('R4_LAYER_MAJOR', '0') != '1':
        return False
    try:
        from paiton_vllm_plugin.flashnext import subchunk as SC
        from vllm.v1.worker.gpu.model_states import mamba_hybrid as MH
        from vllm.models.qwen4_exp.amd import model as QM
        import vllm.forward_context as FC
        R = int(_env('R4_LM_ROWS', '4096'))
        if R % 4:
            raise ValueError('R4_LM_ROWS 必须是 4 的倍数')
        orig_pa = MH.MambaHybridModelState.prepare_attn
        if getattr(orig_pa, '_r4_lm', False):
            return True

        RALT = int(_env('R4_LM_ROWS_ALT', '0') or 0)
        if RALT and (RALT % 4 or RALT >= R or R % RALT):
            raise ValueError('R4_LM_ROWS_ALT 必须是 4 的倍数、小于 R4_LM_ROWS 且整除它')

        def _why(state, input_batch, cudagraph_mode, for_capture):
            """返回 (不分段的原因或 None, 本步段长)。"""
            if for_capture:
                return 'capture', R
            mode = getattr(cudagraph_mode, 'name', str(cudagraph_mode))
            if mode not in ('NONE', 'CUDAGraphMode.NONE'):
                return 'cudagraph', R
            if int(input_batch.num_reqs) != 1 or int(input_batch.num_reqs_after_padding) != 1:
                return 'num_reqs', R
            n = int(input_batch.num_tokens)
            if int(input_batch.num_tokens_after_padding) != n:
                return 'padding', R
            if not bool(input_batch.is_prefilling_np[0]):
                return 'not_prefilling', R
            if int(getattr(input_batch, 'num_draft_tokens', 0) or 0):
                return 'draft', R
            ctx0 = int(input_batch.seq_lens_cpu_upper_bound[0]) - n
            if getattr(state, '_align_mode', False):
                # R6-43：前缀缓存（mamba align 模式）。Paiton 自己的 subchunk 在这里一律拒绝；我们的分段默认也拒绝，
                # R4_LM_ALIGN=1 才放行（实验），并补上 subchunk.eligible 里其余的检查。只在 align 模式下生效（老模式行为不变）。
                if not _LM.get('align_logged'):
                    _LM['align_logged'] = 1
                    _log('R6-43：align 模式（前缀缓存）下按层分段 = %s（recoverssm=%s，备用段长 %d）'
                         % ('允许（实验）' if _env('R4_LM_ALIGN', '0') == '1' else '拒绝',
                            type(getattr(state, 'recoverssm', None)).__name__, RALT))
                if _env('R4_LM_ALIGN', '0') != '1':
                    return 'align', R
                if int(getattr(input_batch, 'prefill_len_np', [1])[0]) <= 0:
                    return 'not_prefilling', R
                if getattr(input_batch, 'dcp_local_seq_lens', None) is not None:
                    return 'dcp', R
                if os.environ.get('PAITON_FN_ROWHALVES', '0') == '1':
                    return 'rowhalves', R
                nc = getattr(input_batch, 'num_computed_tokens_np', None)
                if nc is not None and int(nc[0]) != ctx0:
                    return 'ctx', R
            if ctx0 % R:
                if RALT and ctx0 % RALT == 0:
                    return None, RALT                 # R6-43：前缀命中只落在 2048 边界 → 这一步用备用段长
                return 'unaligned', R
            return None, R

        def prepare_attn(self, input_batch, cudagraph_mode, block_tables, slot_mappings, attn_groups, kv_cache_config,
                         for_capture=False, **kw):
            _LM['plan'] = None
            md = orig_pa(self, input_batch, cudagraph_mode, block_tables, slot_mappings, attn_groups, kv_cache_config,
                         for_capture=for_capture, **kw)
            if int(input_batch.num_tokens) > R and _env('R4_VRAM_DUMP', '0') == '1' and not _LM.get('dumped'):
                _LM['dumped'] = 1
                try:
                    _vram_dump()
                except Exception as e:                # noqa: BLE001
                    _log('显存清单失败：%r' % (e,))
            _n = int(input_batch.num_tokens)
            _LM['cont'] = None
            _LM['fd_rel'] = None
            if ((_cont_dec_m() or _fresh_dec_m() or _fresh_multi_on()) and not for_capture and _n > 64):
                # R8 阶段 1：本步是不是"单请求的续算 prefill"（ctx0 > 0）。只有 R4_CONT_DEC_M > 0 时才算（关时零开销）
                try:
                    if (int(input_batch.num_reqs) == 1 and bool(input_batch.is_prefilling_np[0])
                            and not int(getattr(input_batch, 'num_draft_tokens', 0) or 0)
                            and int(input_batch.num_tokens_after_padding) == _n):
                        _LM['cont'] = (_n, int(input_batch.seq_lens_cpu_upper_bound[0]) - _n)
                    elif _fresh_multi_on():
                        # FD（判据第二批 §5）：首轮 prefill 行（prefill=True、ctx0==0、无草稿）与
                        # 解码行（prefill=False、computed>0，可带 MTP 草稿）混合、总行数 <=
                        # R4_FRESH_DEC_M 也走 C2 已验证的解码路径。行在 MoE 输入里本来就按
                        # query_start_loc 摊平、逐行独立路由；这里只放宽"单请求"限制，不碰
                        # attention / PLE / MTP / R8 plan（n <= 640 << R4_LM_ROWS=4096，
                        # 多请求本来也不会生成按层分段 plan）。中途续算 prefill 不放行。
                        _nb = input_batch
                        _rq = int(_nb.num_reqs)
                        if not _fresh_dec_m() and not _S.get('fdmulti_warn'):
                            _S['fdmulti_warn'] = 1
                            _log('R14FD：FRESH_DEC_MULTI=1 但 R4_FRESH_DEC_M=0 → 不启用（上限必须 > 0；普通计数）')
                        _fdok = _fresh_multi_ok(_n, _rq, int(_nb.num_reqs_after_padding),
                                                int(_nb.num_tokens_after_padding),
                                                int(getattr(_nb, 'num_draft_tokens', 0) or 0),
                                                getattr(_nb, 'num_draft_tokens_per_req', None),
                                                _nb.num_computed_tokens_np, _nb.is_prefilling_np,
                                                _fresh_dec_m())
                        _ndecR = sum(1 for _x in _nb.is_prefilling_np[:_rq] if not bool(_x))
                        if not _fdok and _S.get('fdmulti_rejn', 0) < 5:
                            # 只在窗口里需要解释"为什么没放行"时打前 5 次（正常 C3 多会话也会走到这里）
                            _S['fdmulti_rejn'] = _S.get('fdmulti_rejn', 0) + 1
                            try:
                                _fc = [int(x) for x in _nb.num_computed_tokens_np[:_rq]]
                                _fp = [bool(x) for x in _nb.is_prefilling_np[:_rq]]
                            except Exception:                 # noqa: BLE001
                                _fc, _fp = '?', '?'
                            _log('R14FD：多请求步未放行（reqs=%d n=%d decode=%d prefill=%d padded=%d/%d drafts=%d computed=%s prefill=%s 上限=%d；第 %d 次）'
                                 % (_rq, _n, _ndecR, _rq - _ndecR, int(_nb.num_reqs_after_padding),
                                    int(_nb.num_tokens_after_padding),
                                    int(getattr(_nb, 'num_draft_tokens', 0) or 0), _fc, _fp,
                                    _fresh_dec_m(), _S['fdmulti_rejn']))
                        if _fdok:
                            _LM['cont'] = (_n, 0)
                            _S['fdstep'] = _S.get('fdstep', 0) + 1
                            _LM['fd_rel'] = (_n, _S['fdstep'])
                            _ndec = _ndecR
                            _npre = _rq - _ndec
                            _fdm = _S.setdefault('fdmulti', {'n': 0, 'max': 0, 'rows': 0,
                                                             'mix': 0, 'fresh': 0})
                            _fdm['n'] += 1
                            _fdm['rows'] += _n
                            if _n > _fdm['max']:
                                _fdm['max'] = _n
                            if _ndec > 0:
                                _fdm['mix'] += 1
                                if _fresh_log_all() or _fdm['mix'] <= 5 or _fdm['mix'] % 100 == 0:
                                    _log('R14FD：混合步放行（decode=%d prefill=%d n=%d 上限 %d；第 %d 次，累计 %d 行，最大 %d 行）'
                                         % (_ndec, _npre, _n, _fresh_dec_m(), _fdm['mix'],
                                            _fdm['rows'], _fdm['max']))
                            else:
                                _fdm['fresh'] += 1
                                if _fresh_log_all() or _fdm['fresh'] <= 5 or _fdm['fresh'] % 100 == 0:
                                    _log('R14FD：首轮多请求步走解码路径（reqs=%d n=%d 上限 %d；第 %d 次，累计 %d 行，最大 %d 行）'
                                         % (_rq, _n, _fresh_dec_m(), _fdm['fresh'],
                                            _fdm['rows'], _fdm['max']))
                except Exception as e:                # noqa: BLE001
                    _fde = _S.get('fd_cont_err', 0) + 1
                    _S['fd_cont_err'] = _fde
                    if not _LM.get('cont_err'):
                        _LM['cont_err'] = 1
                    if _fde <= 2:
                        _log('R14FD：步判定失败（%r）→ 不走解码路径（普通计数；累计 %d 次）'
                             % (e, _fde))
            if not for_capture and (_n > 64 or _LM.get('v_big')) and (_vram_on() or _memfix_on()):
                try:
                    _ctx0 = int(input_batch.seq_lens_cpu_upper_bound[0]) - _n if int(input_batch.num_reqs) == 1 else -1
                except Exception:                     # noqa: BLE001
                    _ctx0 = -1
                _LM['v_big'] = _n > 64
                _vram_log('step-start', 'n=%d ctx0=%d reqs=%d ' % (_n, _ctx0, int(input_batch.num_reqs)))
                if _memfix_on() and _n > 64 and _ctx0 > 0 and bool(input_batch.is_prefilling_np[0]):
                    # R9 缺陷 2：多步 prefill 的步边界（续算步）把缓存池里整段空闲的显存还给驱动，让这一步的大块分配不被碎片挡住
                    _t0 = time.perf_counter()
                    torch.cuda.empty_cache()
                    _LM['ec'] = _LM.get('ec', 0) + 1
                    if _LM['ec'] <= 3 or _LM['ec'] % 50 == 0 or _vram_on():
                        _log('R9：多步 prefill 步边界 empty_cache（n=%d ctx0=%d，%.1f ms；第 %d 次）'
                             % (_n, _ctx0, (time.perf_counter() - _t0) * 1e3, _LM['ec']))
                    _vram_log('after-ec', 'n=%d ctx0=%d ' % (_n, _ctx0))
            try:
                if int(input_batch.num_tokens) > R:
                    why, Rs = _why(self, input_batch, cudagraph_mode, for_capture)
                    if why is None and _tailfix_on():
                        # R9 缺陷 1：末段 <= 64 行会走 MoE 的解码路径、漏记暂存块释放事件 → 最后两段重新分（每段 65..Rs 行）
                        _nb = _bounds_tf(int(input_batch.num_tokens), Rs)
                        _n0 = int(input_batch.num_tokens)
                        if _n0 % Rs and _n0 % Rs <= DECODE_MAX_M:
                            _LM['tf'] = _LM.get('tf', 0) + 1
                            if _LM['tf'] <= 3 or _LM['tf'] % 50 == 0:
                                _log('R9：按层分段末两段重分（%d 行 → %d 段，末两段 %d + %d 行；第 %d 次）'
                                     % (_n0, len(_nb), _nb[-2][1] - _nb[-2][0], _nb[-1][1] - _nb[-1][0], _LM['tf']))
                    if why is None and _tailfix_on():
                        _ob = SC.bounds
                        SC.bounds = _bounds_tf                 # build_plan 在调用时查模块里的 bounds：只在这次调用里换掉
                        try:
                            _LM['plan'] = SC.build_plan(input_batch, block_tables, slot_mappings, attn_groups,
                                                        kv_cache_config, Rs)
                        finally:
                            SC.bounds = _ob
                        if _LM['plan']['bounds'][-1][1] != int(input_batch.num_tokens) or any(
                                e - a <= DECODE_MAX_M or e - a > Rs for a, e in _LM['plan']['bounds']):
                            raise RuntimeError('R9：分段计划不符合预期 %r' % (_LM['plan']['bounds'],))
                    elif why is None:
                        _LM['plan'] = SC.build_plan(input_batch, block_tables, slot_mappings, attn_groups, kv_cache_config, Rs)
                    else:
                        _LM['skip'][why] = _LM['skip'].get(why, 0) + 1
                        if _LM['skip'][why] <= 2:
                            _log('R6-2：这一步不分段（%s，%d 行）' % (why, int(input_batch.num_tokens)))
            except Exception as e:                    # noqa: BLE001
                _LM['plan'] = None
                _log('!!! R6-2 生成分段计划失败（%r）→ 这一步走普通路径' % (e,))
            return md

        prepare_attn._r4_lm = True
        MH.MambaHybridModelState.prepare_attn = prepare_attn

        Model = QM.Qwen4ExpModel
        # 注意：Qwen4ExpModel.forward 会被 torch.compile（dynamo）追踪 —— 包装不能放在 forward 里（r630a：KeyError 'n'）。
        # 包在类的 __call__（编译装饰器装的那个）外面：有分段计划时完全绕开编译产物，直接在 Python 里逐层逐段调用各层。
        orig_call = Model.__call__

        def _lm_call(self, *args, **kwargs):
            plan = _LM['plan']
            _LM['plan'] = None
            if plan is None or args:
                return orig_call(self, *args, **kwargs)
            input_ids = kwargs.get('input_ids')
            positions = kwargs.get('positions')
            query_start_loc = kwargs.get('query_start_loc')
            ngram_context = kwargs.get('ngram_context')
            inputs_embeds = kwargs.get('inputs_embeds')
            # R14-B2 / ov2b（2026-12-03）：在 75db74c8（v2.3 生产）上叠加 R13 的分段修复。
            # 多模态模式下 vLLM 对所有请求（含纯文本）都送 inputs_embeds
            # （gpu_model_runner._preprocess：we always use embeddings ... even when the input is text）。
            # 原判定见到 inputs_embeds 就退回未分段路径，16,384 行整块进层 → 跑完图后 32K OOM。
            # 改为按段切 inputs_embeds（文本请求下与逐段 embed_input_ids 数值等价）。
            # deepstack 非空仍不分段（本检查点 deepstack_visual_indexes 为空）。
            _n_rows = int(inputs_embeds.shape[0]) if inputs_embeds is not None else (int(input_ids.shape[0]) if input_ids is not None else -1)
            if (input_ids is None or positions is None
                    or kwargs.get('deepstack_input_embeds') is not None or kwargs.get('intermediate_tensors') is not None
                    or _n_rows != plan['n'] or query_start_loc is None
                    or torch.cuda.is_current_stream_capturing()):
                if _n_rows == plan['n'] and _LM.get('r13_skip_logged', 0) < 2:
                    _LM['r13_skip_logged'] = _LM.get('r13_skip_logged', 0) + 1
                    _log('R13：分段未启用（n=%d emb=%s deepstack=%s）'
                         % (plan['n'], inputs_embeds is not None, kwargs.get('deepstack_input_embeds') is not None))
                return orig_call(self, *args, **kwargs)
            if inputs_embeds is not None and not _LM.get('r13_emb_logged'):
                _LM['r13_emb_logged'] = 1
                _log('R13：多模态 inputs_embeds 走按层分段（按段切 embedding）[ov2b]')
            bnds = plan['bounds']
            nseg = len(bnds)
            ctx = FC.get_forward_context()
            ctxs = SC._contexts(ctx, plan)
            hc = self.config.hc_count
            _LM['model'] = self
            _vram_log('lm-begin', 'n=%d segs=%d ' % (plan['n'], nseg))
            if inputs_embeds is not None:
                hs = [inputs_embeds[a:e].repeat(1, hc) for (a, e) in bnds]
            else:
                hs = [self.embed_input_ids(input_ids[a:e]).repeat(1, hc) for (a, e) in bnds]
            bo = [None] * nseg
            inj = [None] * nseg
            ngs = []
            for s_, (a, e) in enumerate(bnds):
                if ngram_context is None or s_ == 0:
                    ngs.append(ngram_context)
                else:
                    Lg = int(ngram_context.shape[-1])
                    ngs.append(input_ids[a - Lg:a].to(ngram_context.dtype).reshape(1, Lg))
            outs = []
            _dbg = _LM['n'] < 4 or _env('R4_LM_DBG', '0') == '1'
            _K = ('num_alloc_retries', 'num_sync_all_streams', 'num_device_alloc', 'num_device_free')
            _ms0 = torch.cuda.memory_stats() if _dbg else None
            _th = []
            _qsl = [q.to(device=input_ids.device, dtype=query_start_loc.dtype) for q in plan['qsl']]
            try:
                for layer in self.layers[self.start_layer:self.end_layer]:
                    _t0 = time.perf_counter()
                    for s_, (a, e) in enumerate(bnds):
                        FC._forward_context = ctxs[s_]
                        _S['lm_seg'] = (s_, nseg)
                        hs[s_], bo[s_], inj[s_] = layer(
                            hidden_states=hs[s_], prev_block_output=bo[s_], prev_injection=inj[s_],
                            positions=positions[..., a:e], input_ids=input_ids[a:e],
                            query_start_loc=_qsl[s_], ngram_context=ngs[s_])
                    if _dbg:
                        _th.append((time.perf_counter() - _t0) * 1e3)
                _S['lm_seg'] = None
                if _dbg:
                    _ms1 = torch.cuda.memory_stats()
                    _log('R6-2 诊断：分配器 %s；主机每层 ms 中位 %.1f / 最大 %.1f / 合计 %.0f'
                         % ({k: _ms1.get(k, 0) - _ms0.get(k, 0) for k in _K},
                            sorted(_th)[len(_th) // 2], max(_th), sum(_th)))
                _vram_log('lm-layers', 'n=%d ' % plan['n'])
                fm = self.hyper_connection_mixer
                _ob = None
                for s_, (a, e) in enumerate(bnds):
                    FC._forward_context = ctxs[s_]
                    multi, samp, _ = fm.combine_and_mix(hs[s_], bo[s_], inj[s_])
                    if self._mtp_hidden_buffer is not None:
                        self._mtp_hidden_buffer[a:e].copy_(multi)
                    multi = None
                    if _memfix_on():
                        # R9 缺陷 2：各段输出直接写进一块 [n, H]（原来先攒 nseg 块再 torch.cat，结尾多占一份）
                        if _ob is None:
                            _ob = torch.empty((plan['n'],) + tuple(samp.shape[1:]), dtype=samp.dtype, device=samp.device)
                        _ob[a:e].copy_(samp)
                    else:
                        outs.append(samp)
                    samp = None
                    hs[s_] = bo[s_] = inj[s_] = None
            except BaseException:
                try:                                 # 中途出错：某层可能没走到末段的释放 —— 让两块暂存都重新认主，避免下一轮覆盖在读的块
                    _rel_record(0); _rel_record(1)
                    _st = _S.get('stage')
                    if _st is not None:
                        for _b in range(len(_st.owner)):
                            _st.owner[_b] = None
                except Exception:                    # noqa: BLE001
                    pass
                raise
            finally:
                FC._forward_context = ctx
                _S['lm_seg'] = None
            _LM['n'] += 1
            if _LM['n'] <= 3 or _LM['n'] % 50 == 0:
                _log('R6-2：按层走完整段（%d 行 = %d 段 × %d，已算 %d 行；第 %d 次）'
                     % (plan['n'], nseg, plan['rows'], plan['ctx0'], _LM['n']))
            if _ob is not None:
                _vram_log('lm-end', 'n=%d ' % plan['n'])
                return _ob
            _r = torch.cat(outs, 0)
            outs = None
            _vram_log('lm-end', 'n=%d ' % plan['n'])
            return _r

        Model.__call__ = _lm_call
        if _env('R4_LM_DUMMY_CAP', '1') == '1':      # 启动探测/预热不要按 16,384 行走原路径（显存峰值会顶满）
            from vllm.v1.worker.gpu import model_runner as MR
            orig_dr = MR.GPUModelRunner._dummy_run
            if not getattr(orig_dr, '_r4_lm', False):
                def _dummy_run(self, num_tokens, *args, **kwargs):
                    if num_tokens > R and not kwargs.get('uniform_decode', False):
                        if not _LM.get('capped'):
                            _log('R6-2：启动探测 %d 行 → 按段长 %d 行跑' % (num_tokens, R))
                        _LM['capped'] = _LM.get('capped', 0) + 1
                        num_tokens = R
                    return orig_dr(self, num_tokens, *args, **kwargs)
                _dummy_run._r4_lm = True
                MR.GPUModelRunner._dummy_run = _dummy_run
        if _vram_on():
            from vllm.v1.worker.gpu import model_runner as MR2
            _ost = MR2.GPUModelRunner.sample_tokens
            if not getattr(_ost, '_r9v', False):
                def sample_tokens(self, *a, **kw):
                    r_ = _ost(self, *a, **kw)
                    if _LM.get('v_big'):
                        _vram_log('sample-end')
                    return r_
                sample_tokens._r9v = True
                MR2.GPUModelRunner.sample_tokens = sample_tokens
        _log('R9：按层分段末段并段 TAILFIX=%s，显存修复 MEMFIX=%s，显存记账 VRAM_LOG=%s'
             % (_env('R4_LM_TAILFIX', '1'), _env('R4_LM_MEMFIX', '1'), _env('R4_VRAM_LOG', '0')))
        _log('R6-2：长提示词按层分段已挂上（段长 %d 行）' % R)
        return True
    except Exception as e:                           # noqa: BLE001
        _log('!!! R6-2 装不上（%r）→ 保持原路径' % (e,))
        return False


try:
    install_layer_major()
except Exception as _e:                              # noqa: BLE001
    print('[r4ov] !!! layer-major 安装异常：%r' % (_e,), flush=True)


# ---------------------------------------------------------------- R6-33：共用区的模型级防护
def install_arena_guard():
    """R4_ARENA=1：每次主干前向之前（在 CUDA graph 捕获/回放之外），若共用区被 prefill 盖过且这次是小批量 → 先把缓存转回来。
    步边界那一处只管正常请求；启动时的捕获/预热不一定经过它（r633a：探测把共用区弄脏后，捕获里才发现 → 捕获失效）。"""
    if _env('R4_ARENA', '0') != '1':
        return False
    from vllm.models.qwen4_exp.amd import model as QM
    Model = QM.Qwen4ExpModel
    prev = Model.__call__
    if getattr(prev, '_r4_arena', False):
        return True

    def _arena_call(self, *args, **kwargs):
        ar = _S.get('arena')
        if ar is not None and ar['dirty']:
            ids = kwargs.get('input_ids', args[0] if args else None)
            emb = kwargs.get('inputs_embeds')
            n = int(ids.shape[0]) if ids is not None else (int(emb.shape[0]) if emb is not None else 0)
            if n <= 64:
                _arena_refresh()
        if _tailfix_on() and _S.get('stage') is not None and not torch.cuda.is_current_stream_capturing():
            ids = kwargs.get('input_ids', args[0] if args else None)
            emb = kwargs.get('inputs_embeds')
            n = int(ids.shape[0]) if ids is not None else (int(emb.shape[0]) if emb is not None else 0)
            if n > 64:
                # R9 缺陷 1 的同类：prefill 步开头给两块暂存都记一次释放栅栏。暂存块（共用区）里此刻可能还有上一步
                # （解码步读 bf16 缓存 / 刷新缓存）在 GPU 上没跑完的读写；不记的话 copy 流等的是上一次 prefill 留下的旧事件。
                _rel_record(0)
                _rel_record(1)
        return prev(self, *args, **kwargs)

    _arena_call._r4_arena = True
    Model.__call__ = _arena_call
    _log('R6-33：主干前向前的缓存检查已挂上')
    return True


try:
    install_arena_guard()
except Exception as _e:                              # noqa: BLE001
    print('[r4ov] !!! arena guard 安装异常：%r' % (_e,), flush=True)
    raise


# ---------------------------------------------------------------- R6-37：prompt_logprobs 分小块算（别把显存顶到上限）
def install_plp_chunk():
    """PAITON_FN_R4_PLP_CHUNK=N（默认 0 = 不改）：vLLM 给 prompt_logprobs 一次算 1024 行的全词表 logits 再做 log_softmax，
    889 行就是 2 × 889 × 词表 × 4 B ≈ 1.8 GB 的瞬时显存，把 torch 顶到进程上限（r642：重试 1 次、设备空闲只剩 0.5 GiB）。
    之后解码每步固定慢 ~20 ms 且不再恢复（r638–r642）；判断是显存顶满时驱动把某个每步都要读的缓冲区挪到了系统内存（GTT）。
    改成每次 N 行，瞬时显存降到 N/1024。数学不变（逐行独立）。"""
    n = int(_env('R4_PLP_CHUNK', '0') or 0)
    if n <= 0:
        return False
    from vllm.v1.worker.gpu.sample import prompt_logprob as PL
    if getattr(PL.compute_prompt_logprobs_with_chunking, '_r4', False):
        return True
    from vllm.v1.worker.gpu.sample.logprob import compute_topk_scores

    def _chunked(prompt_token_ids, prompt_hidden_states, logits_fn, num_prompt_logprobs, logprobs_mode='raw_logprobs'):
        token_ids, scores, ranks = [], [], []
        logits_mode = logprobs_mode in ('raw_logits', 'processed_logits')
        prompt_token_ids = prompt_token_ids.to(torch.int64)
        for a in range(0, prompt_token_ids.shape[0], n):
            b = a + n
            lg = logits_fn(prompt_hidden_states[a:b])
            req = lg.shape[-1] if num_prompt_logprobs == -1 else num_prompt_logprobs
            r = compute_topk_scores(lg, req, prompt_token_ids[a:b], logits_mode=logits_mode)
            token_ids.append(r.logprob_token_ids)
            scores.append(r.logprobs)
            ranks.append(r.selected_token_ranks)
            del lg, r
        cat = lambda v: torch.cat(v, dim=0) if len(v) > 1 else v[0]
        return cat(token_ids), cat(scores), cat(ranks)

    _chunked._r4 = True
    PL.compute_prompt_logprobs_with_chunking = _chunked
    _log('R6-37：prompt_logprobs 改成每次 %d 行（原 1024）' % n)
    return True


try:
    install_plp_chunk()
except Exception as _e:                              # noqa: BLE001
    print('[r4ov] !!! plp chunk 安装异常：%r' % (_e,), flush=True)


# ---------------------------------------------------------------- R6-39：卡住时可以要一份 Python 栈（docker exec ... kill -USR1 <pid>）
try:
    import faulthandler as _fh
    import signal as _sig
    _fh.register(_sig.SIGUSR1, all_threads=True, chain=False)
except Exception as _e:                              # noqa: BLE001
    print('[r4ov] faulthandler 注册失败：%r' % (_e,), flush=True)


# ---------------------------------------------------------------- R6-43：测前缀缓存用 —— 让带 prompt_logprobs 的请求也能"读"缓存
# vLLM 默认：带 prompt_logprobs 的请求 skip_reading_prefix_cache=True，而 OpenAI 接口没有这个字段（多余字段被静默忽略）。
# PAITON_FN_R4_XARGS_PC=1 时，请求的 vllm_xargs 里 r4_read_prefix_cache=1 → 读缓存，=0 → 不读；没给就是 vLLM 原行为。
def install_xargs_pc():
    if _env('R4_XARGS_PC', '0') != '1':
        return False
    from vllm.v1 import request as RQ
    orig = RQ.Request.get_skip_reading_prefix_cache
    if getattr(orig, '_r4_xpc', False):
        return True

    def get_skip_reading_prefix_cache(self):
        sp = getattr(self, 'sampling_params', None)
        ea = getattr(sp, 'extra_args', None) if sp is not None else None
        if ea and 'r4_read_prefix_cache' in ea:
            return not bool(int(ea['r4_read_prefix_cache']))
        return orig(self)

    get_skip_reading_prefix_cache._r4_xpc = True
    RQ.Request.get_skip_reading_prefix_cache = get_skip_reading_prefix_cache
    _log('R6-43：vllm_xargs.r4_read_prefix_cache 控制是否读前缀缓存（测试用）')
    return True


try:
    install_xargs_pc()
except Exception as _e:                              # noqa: BLE001
    print('[r4ov] !!! xargs 前缀缓存开关安装异常：%r' % (_e,), flush=True)
