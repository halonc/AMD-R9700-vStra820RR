#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""vstra_plan —— R15 一本账（docs/R15-内存预算重设计_Fable_20261204.md §3）。

容器入口处、任何引擎进程启动之前运行一次：
  探测（主机内存 / NUMA / 核 / R9700 显存 / mlock / NVMe）→ 计算 → 写 /dev/shm/vstra_plan.json
  → 设进程默认内存策略（MPOL_PREFERRED 服务节点，多节点时）→ exec vLLM（替换 --max-model-len、
  --kv-cache-memory-bytes 等参数，导出 PAITON_FN_* 环境变量）。

显卡只支持 AMD Radeon AI PRO R9700（vendor 0x1002 / device 0x7551，32 GiB）：不是就拒绝启动；
显存常数全部是 R9700 实测（§2.2）。主机侧（单路/双路、节点数、内存大小、核数）全部自动探测。

纯标准库。计划是"探测结果 + 环境变量"的纯函数（make_plan），探测可用
PAITON_FN_BUDGET_PROBE_JSON 注入假值（测试用）。

用法
  vstra_plan.py --probe-only                       # 打印探测 JSON
  vstra_plan.py --plan [--probe-json F]            # 打印计划 JSON + 日志行
  vstra_plan.py --write /dev/shm/vstra_plan.json --exec -- python3 -m vllm... # 入口
退出码：0 成功；3 拒绝启动（打 !!! VSTRA REFUSE）；2 用法错误。
"""

import hashlib
import json
import math
import os
import sys
import time

VERSION = 'v1'
GiB = 2 ** 30
MiB = 2 ** 20

# ---------------------------------------------------------------- R9700 + 模型常数（实测）
R9700_VENDOR = 0x1002
R9700_DEVICE = 0x7551
R9700_VRAM_TOTAL_MIN = 31.5 * GiB          # 实测 34208743424 B = 31.86 GiB
R9700_VRAM_FREE_MIN = 30.5 * GiB           # 实测空闲 31.79；低于此值说明有别的进程占显存 → 拒绝（实施计划 §0）
VRAM_FRAC = 0.96                           # PYTORCH_ALLOC_CONF per_process_memory_fraction
V_BASE = 9.45 * GiB                        # 主干与非专家权重（推算：21.34 − 热 9.98 − 暂存 1.91）
V_STAGE = 1960 * MiB                       # 暂存块 + W8A16 bf16 缓存共用（实测 1960 MiB）
V_SCRATCH = 470 * MiB                      # prefill scratch a20 + x2 50 + y400（实测）
V_GRAPH = 0.45 * GiB                       # CUDA graph（实测）
V_TRANS = 2.5 * GiB                        # 瞬时峰值余量（推算，不许占）
KV_REF_BYTES = 6174015488                  # --kv-cache-memory-bytes @ 204800（实测 214,552 词元）
KV_REF_CTX = 204800
# 引擎页几何（任务 O 查账，逐字节；来源 = vLLM 启动行 + C3 淘汰逐字节行）：
#   "Setting attention block size to 1696 tokens ..."（一个 attn 页 = 1696 token）
#   6 个 KV 组 = 1 attn + 5 state（4×Mamba + 1×QSA 环形缓冲）
#   淘汰行 b2:5562 `25 块 1056355520 字节`（20 attn + 5 state）与 b2:5989 `20 块 715749760`
#   （10 attn + 10 state）联立解得：
#     attn 页 46,565,376 B = 1696 token × 27,456 B/token
#     state 页 25,009,600 B（一个 state 组一个块；一个检查点 = 5 个 state 组）
KV_BLK_TOK = 1696                          # 一个 KV 页的 token 数（引擎启动行）
KV_PAGE_BYTES = 46565376                   # 一个 attn KV 页（= 1696 × 27,456）
STATE_PAGE_BYTES = 25009600                # 一个 state 组一个页
STATE_GROUPS = 5                           # 4 Mamba + 1 环形缓冲
# 真窗各 state 组页字节（r15d2 X/Xd/Xb c3geom 行）：41,591,808×3、245,760、环形 26,816，和 125,048,000；
# 开识图时环形组页 29,120（r15d2 V-container.log:517），和多 2,304 B。r8 c3geom 按"和"逐字节比对。
STATE_SUM_VISION_EXTRA = 29120 - 26816
# 每次停车新拍的私有检查点上限（r8 代码常量）：ckpt_positions 只产生 auto + turn +
# uturn|tail|grid 三个私有位置（r8:1057-1170；n>1 只打开 turn/third，不增加个数），
# MULTI=1 时再与 shared@/msg@ 一起截到 6（r8:4093），msg@ 登记进共享表（r8:_register_shared）。
# 因此请求级 r8_ckpts 覆盖（1..8，r8:4080-4087）也抬不高私有数：新拍上限 = 3。
NEW_CKPT_CAP = 3
N_LAYERS = 48
N_EXPERTS = 512
HOT_EXPERT_BYTES = 1925122                 # fnx_experts.py：int(HOT_GIB×2^30/48/1925122)
COLD_EXPERT_BYTES = 1920008                # pf.V4_EXP
XCODE_EXPERT_BYTES = 1925122               # R6-41 转码缓冲每冷专家（2 × 727 MiB @ 396）
CTX_LADDER = (204800, 131072, 65536, 32768)

# ---------------------------------------------------------------- 主机常数（默认，可校准/覆盖）
ENGINE_OTHER = 7.08 * GiB                  # 引擎其它（8.5 − 转码 1.42；三组实测均值）
UNACCOUNTED = 1.0 * GiB                    # 计算节点未记账余量 U
VISION_HOST = 0.84 * GiB + 0.5 * GiB       # 塔 + 处理器运行占用（mm 缓存另算 2×）
MM_CACHE = 0.25 * GiB                      # 每进程 mm 处理缓存
C3_EXTRA = 0.5 * GiB                       # C3 平板外占用（目标值）
LADDER_CKPT = STATE_GROUPS * STATE_PAGE_BYTES   # 一个检查点 = 5 state 页 = 125,048,000 B（119.25 MiB）
LADDER_FULL, LADDER_MIN = 6, 3             # 几何退避开 6、关 3（与 r8 GEOBACK=1/0 的梯形深度对应）
SEG_CTX = 32768                            # 单段会话的上下文（seg32k 的 "32K"）
SLAB_BLOCK = 512 * MiB                     # 平板独立注册块
COLD_MAX = 18


# ---------------------------------------------------------------- 小工具
def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def floor_half_gib(b):
    """向下取到 0.5 GiB 的整数倍（字节）。"""
    if b <= 0:
        return 0
    return int(math.floor(b / (0.5 * GiB) + 1e-9)) * int(0.5 * GiB)


def g(b):
    return '%.2f' % (b / GiB)


def parse_list(text):
    """'0-3,8' -> [0,1,2,3,8]；非法 -> []。"""
    out = []
    try:
        for part in str(text or '').replace('\n', '').split(','):
            part = part.strip()
            if not part:
                continue
            a, sep, b = part.partition('-')
            if sep:
                lo, hi = int(a), int(b)
                if hi < lo or hi - lo > 65536:
                    return []
                out.extend(range(lo, hi + 1))
            else:
                out.append(int(part))
    except (TypeError, ValueError):
        return []
    return sorted(set(out))


def fmt_list(xs):
    """[0,1,2,5] -> '0-2,5'。"""
    xs = sorted(set(int(x) for x in xs))
    if not xs:
        return ''
    parts = []
    a = b = xs[0]
    for x in xs[1:]:
        if x == b + 1:
            b = x
            continue
        parts.append('%d-%d' % (a, b) if b > a else '%d' % a)
        a = b = x
    parts.append('%d-%d' % (a, b) if b > a else '%d' % a)
    return ','.join(parts)


def _envf(env, name, default):
    raw = env.get(name)
    if raw is None or str(raw).strip() == '':
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _envi(env, name, default):
    v = _envf(env, name, None)
    return default if v is None else int(v)


# ---------------------------------------------------------------- 探测（真实系统）
def _read(path, default=None):
    try:
        with open(path, 'r', errors='replace') as f:
            return f.read()
    except OSError:
        return default


def _kib_field(text, key):
    if not text:
        return None
    for line in text.splitlines():
        p = line.split()
        if len(p) >= 4 and p[0] == 'Node' and p[2].rstrip(':') == key:
            return int(p[3]) * 1024
        if len(p) >= 2 and p[0].rstrip(':') == key:
            try:
                return int(p[1]) * 1024
            except ValueError:
                return None
    return None


def _int_file(path):
    t = _read(path)
    if t is None:
        return None
    t = t.strip()
    if not t or t == 'max':
        return None
    try:
        return int(t, 0)
    except ValueError:
        return None


def _probe_gpu(root, env):
    """找 R9700：AMD 卡里按 ROCR_VISIBLE_DEVICES 的 GPU-<unique_id> 匹配；只有一块 AMD 卡就用它。"""
    import glob
    cards = []
    for d in sorted(glob.glob(os.path.join(root, 'sys/class/drm/card[0-9]*'))):
        dev = os.path.join(d, 'device')
        vendor = _int_file(os.path.join(dev, 'vendor'))
        if vendor != R9700_VENDOR:
            continue
        vt = _int_file(os.path.join(dev, 'mem_info_vram_total'))
        if vt is None:
            continue
        try:
            pci = os.path.basename(os.path.realpath(dev))
        except OSError:
            pci = ''
        numa = _int_file(os.path.join(dev, 'numa_node'))
        cards.append({
            'card': os.path.basename(d),
            'vendor': vendor,
            'device': _int_file(os.path.join(dev, 'device')),
            'vram_total': vt,
            'vram_used': _int_file(os.path.join(dev, 'mem_info_vram_used')) or 0,
            'numa_node': -1 if numa is None else numa,
            'pci': pci,
            'unique_id': (_read(os.path.join(dev, 'unique_id'), '') or '').strip(),
        })
    if not cards:
        return None, '没有找到带 mem_info_vram_total 的 AMD 显卡 / no AMD GPU with mem_info_vram_total found'
    want = (env.get('ROCR_VISIBLE_DEVICES') or '').strip()
    if want.startswith('GPU-'):
        uid = want[4:].split(',')[0].lower()
        hit = [c for c in cards if c['unique_id'].lower() == uid]
        if len(hit) == 1:
            return hit[0], None
        return None, 'ROCR_VISIBLE_DEVICES=%s 对不上任何 AMD 卡的 unique_id / matches no AMD card unique_id' % want
    if len(cards) == 1:
        return cards[0], None
    return None, '有 %d 块 AMD 卡，且 ROCR_VISIBLE_DEVICES 没给 GPU-<uuid> / %d AMD cards and ROCR_VISIBLE_DEVICES does not name GPU-<uuid>' % (len(cards), len(cards))


def _probe_odirect(path):
    """O_TMPFILE|O_DIRECT 写一页：成功 = 支持直读直写。不留文件。"""
    if not path or not os.path.isdir(path):
        return False
    import mmap
    flags = os.O_RDWR | getattr(os, 'O_DIRECT', 0) | getattr(os, 'O_TMPFILE', 0)
    if not getattr(os, 'O_DIRECT', 0) or not getattr(os, 'O_TMPFILE', 0):
        return False
    fd = None
    try:
        fd = os.open(path, flags, 0o600)
        buf = mmap.mmap(-1, 4096)
        buf.write(b'v' * 4096)
        n = os.write(fd, buf)
        buf.close()
        return n == 4096
    except OSError:
        return False
    finally:
        if fd is not None:
            os.close(fd)


def probe_system(root='/', env=None):
    env = os.environ if env is None else env
    notes = []
    mi = _read(os.path.join(root, 'proc/meminfo'), '')
    p = {
        'mem_total': _kib_field(mi, 'MemTotal'),
        'mem_available': _kib_field(mi, 'MemAvailable'),
        'swap_total': _kib_field(mi, 'SwapTotal') or 0,
    }
    # cgroup v2：本进程所在 cgroup 起逐级往上，memory.max / swap.max 取最小（容器里 cgroupns 根就是自己）
    rel = ''
    for line in (_read(os.path.join(root, 'proc/self/cgroup'), '') or '').splitlines():
        if line.startswith('0::'):
            rel = line[3:].strip().lstrip('/')
    base = os.path.join(root, 'sys/fs/cgroup')
    cg_max = cg_cur = swap_max = None
    swap_seen = False
    parts = [x for x in rel.split('/') if x]
    for k in range(len(parts), -1, -1):
        d = os.path.join(base, *parts[:k]) if k else base
        m = _int_file(os.path.join(d, 'memory.max'))
        if m is not None and (cg_max is None or m < cg_max):
            cg_max = m
            cg_cur = _int_file(os.path.join(d, 'memory.current'))
        if _read(os.path.join(d, 'memory.swap.max')) is not None:
            swap_seen = True
            sm = _int_file(os.path.join(d, 'memory.swap.max'))
            if sm is not None and (swap_max is None or sm < swap_max):
                swap_max = sm
    p['cg_max'], p['cg_current'] = cg_max, cg_cur
    p['cg_swap_max'] = swap_max if swap_max is not None else (None if swap_seen else -1)
    p['cg_path'] = '/' + rel
    st = _read(os.path.join(root, 'proc/self/status'), '')
    mems = None
    cap_eff = 0
    for line in st.splitlines():
        if line.startswith('Mems_allowed_list:'):
            mems = parse_list(line.split(':', 1)[1])
        elif line.startswith('CapEff:'):
            try:
                cap_eff = int(line.split(':', 1)[1].strip(), 16)
            except ValueError:
                cap_eff = 0
    p['mems_allowed'] = mems
    p['cap_ipc_lock'] = bool(cap_eff & (1 << 14))
    try:
        p['cpus_allowed'] = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        p['cpus_allowed'] = list(range(os.cpu_count() or 1))
    try:
        import resource
        soft, _hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
        p['memlock_unlimited'] = soft == resource.RLIM_INFINITY
        p['memlock_soft'] = None if soft == resource.RLIM_INFINITY else int(soft)
    except Exception:                          # noqa: BLE001
        p['memlock_unlimited'] = False
        p['memlock_soft'] = None
    import glob
    nodes = {}
    for d in sorted(glob.glob(os.path.join(root, 'sys/devices/system/node/node[0-9]*'))):
        try:
            nid = int(os.path.basename(d)[4:])
        except ValueError:
            continue
        nm = _read(os.path.join(d, 'meminfo'))
        tot = _kib_field(nm, 'MemTotal')
        if not tot:
            continue
        free = _kib_field(nm, 'MemFree') or 0
        filep = _kib_field(nm, 'FilePages') or 0
        shm = _kib_field(nm, 'Shmem') or 0
        srec = _kib_field(nm, 'SReclaimable') or 0
        nodes[str(nid)] = {
            'total': tot,
            'avail0': max(0, free + filep - shm + srec),
            'cpus': parse_list(_read(os.path.join(d, 'cpulist'), '')),
        }
    if not nodes:
        notes.append('没有 node*/meminfo → 按单节点')
    p['nodes'] = nodes
    p['psi'] = _read(os.path.join(root, 'proc/pressure/memory')) is not None
    gpu, err = _probe_gpu(root, env)
    p['gpu'] = gpu
    p['gpu_error'] = err
    ddir = (env.get('PAITON_FN_R8_DISK_DIR') or '').strip()
    if ddir and os.path.isdir(ddir):
        try:
            sv = os.statvfs(ddir)
            free_b = sv.f_bavail * sv.f_frsize
        except OSError:
            free_b = 0
        p['nvme'] = {'dir': ddir, 'free': free_b, 'o_direct': _probe_odirect(ddir)}
    else:
        p['nvme'] = None if not ddir else {'dir': ddir, 'free': 0, 'o_direct': False}
    try:                                       # 0.8.7 通用化 P1/P4：CPU 型号与指令集（选冷内核库、自检）
        import vstra_preflight as _PF
        p['cpu'] = _PF.cpu_info(root)
    except Exception:                          # noqa: BLE001
        p['cpu'] = {'flags': [], 'model': ''}
    p['boot_id'] = (_read(os.path.join(root, 'proc/sys/kernel/random/boot_id'), '') or '').strip()
    s1 = _read(os.path.join(root, 'proc/1/stat'), '') or ''
    try:
        p['pid1_start'] = s1.rsplit(')', 1)[1].split()[19]
    except IndexError:
        p['pid1_start'] = ''
    p['notes'] = notes
    return p


def load_probe(env=None):
    env = os.environ if env is None else env
    path = (env.get('PAITON_FN_BUDGET_PROBE_JSON') or '').strip()
    if path:
        with open(path) as f:
            p = json.load(f)
        p.setdefault('notes', []).append('假探测 %s' % path)
        return p
    return probe_system('/', env)


def calibration_missing(path):
    return not os.path.exists(path)


def load_calib(env):
    """校准文件（预热后 VSTRA MEASURE 写的）；指纹与 PAITON_FN_BUDGET_FPRINT 一致才用。"""
    path = (env.get('PAITON_FN_BUDGET_CALIB') or '').strip()
    if not path:
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _calib_ok(cal, env):
    """校准值单位 GiB：engine / vram_base / trans_peak / seg32k。指纹不一致 → 不用。"""
    if not isinstance(cal, dict):
        return None
    fp = (env.get('PAITON_FN_BUDGET_FPRINT') or '').strip()
    if not fp or cal.get('fingerprint') != fp:
        return None
    out = {'fingerprint': fp}
    for k in ('engine', 'vram_base', 'trans_peak', 'seg32k'):
        v = cal.get(k)
        if isinstance(v, (int, float)) and 0 < v < 64:
            out[k] = float(v) * GiB
    return out


# ---------------------------------------------------------------- 计划（纯函数）
class Refuse(Exception):
    pass


def _kv_bytes(ctx):
    """KV 预算（--kv-cache-memory-bytes / vram['kv']）：KV_REF 线性比例，保持不动。"""
    b = int(KV_REF_BYTES * ctx / KV_REF_CTX)
    return b - b % MiB


def _kv_page_bytes(ctx):
    """单段 KV 实占 = ceil(ctx / 1696) × 46,565,376（块边界是硬约束；任务 O 逐字节核对）。

    只用于平板单段字节，不再拿 KV_REF 线性比例估单段（会把 32K 的 KV 高估 6%）。
    """
    return -(-int(ctx) // KV_BLK_TOK) * KV_PAGE_BYTES


def _features(env):
    raw = (env.get('PAITON_FN_BUDGET_FEATURES') or '').replace(' ', '')
    fs = [x for x in raw.split(',') if x]
    bad = [x for x in fs if x not in ('vision', 'nvme', 'c3', 'ladder')]
    if bad:
        raise Refuse('PAITON_FN_BUDGET_FEATURES 有不认识的项 %s / unknown feature(s) %s' % (bad, bad))
    return set(fs)


def _geoback(env, feats):
    """几何退避开关（0/1）：与 r8 同一个 env `PAITON_FN_R8_GEOBACK`；
    `PAITON_FN_BUDGET_FEATURES` 里显式写 `ladder` 也当开（规划/单测入口 = GEOBACK=1）。"""
    if 'ladder' in (feats or ()):
        return 1
    return 1 if str(env.get('PAITON_FN_R8_GEOBACK', '0')).strip() == '1' else 0


def _ladder_depth(env, feats):
    """梯形深度（沿用旧字段）：GEOBACK 开 = 6，关 = 3（与 r8 `_r15_ladder_actual` 同口径）。"""
    return LADDER_FULL if _geoback(env, feats) else LADDER_MIN


def _ckpt_cap(env, geoback):
    """每会话私有检查点上限（r8 同一组 env，默认值与 r8 一致）。

    GEOBACK=1：`_ladder_merge` 把私有+本次新拍（含 shared@/msg@）裁到总数 ≤ GEOM_MAX
              （r8:207、2916-2953），且不得小于新拍上限。
    GEOBACK=0：新拍 ≤3 + `_keep_pick` 继承 ≤ RESEND_KEEP_MAX（默认 3；RESEND_KEEP=0 时不继承）
              （r8:191、2846-2874）。
    """
    if geoback:
        return max(NEW_CKPT_CAP, _envi(env, 'PAITON_FN_R8_GEOM_MAX', 8))
    keep_max = max(1, _envi(env, 'PAITON_FN_R8_RESEND_KEEP_MAX', 3)) \
        if _envi(env, 'PAITON_FN_R8_RESEND_KEEP', 1) else 0
    return NEW_CKPT_CAP + max(0, keep_max)


def _seg_bytes(ctx, ckpt_cap):
    """单段字节 = KV 页实占 + ckpt_cap × 检查点实占（占平板才计入；共享锚点另算，另占平板）。"""
    return int(_kv_page_bytes(ctx) + ckpt_cap * LADDER_CKPT)


def _order(env):
    raw = (env.get('PAITON_FN_BUDGET_ORDER') or 'vision,nvme,c3').replace(' ', '')
    o = [x for x in raw.split(',') if x in ('vision', 'nvme', 'c3')]
    for x in ('vision', 'nvme', 'c3'):
        if x not in o:
            o.append(x)
    return o


def _lock_level(probe, env):
    mode = (env.get('PAITON_FN_BUDGET_LOCK') or 'auto').strip()
    can_lock = bool(probe.get('memlock_unlimited')) or bool(probe.get('cap_ipc_lock'))
    swap_off = probe.get('cg_swap_max') == 0
    if mode == 'off':
        return 'H1' if swap_off else 'H0'
    if can_lock:
        return 'H2'
    return 'H1' if swap_off else 'H0'


def _nodes_view(probe, T):
    """允许的、有内存的节点 → {nid: {total, avail0, cpus(允许的)}}；cgroup 上限小于节点总和时按比例缩。"""
    nodes = probe.get('nodes') or {}
    mems = probe.get('mems_allowed')
    allowed_cpus = set(int(c) for c in (probe.get('cpus_allowed') or []))
    out = {}
    for k, d in nodes.items():
        nid = int(k)
        if mems is not None and nid not in mems:
            continue
        if not d.get('total'):
            continue
        out[nid] = {'total': int(d['total']), 'avail0': int(d.get('avail0') or 0),
                    'cpus': [c for c in d.get('cpus') or [] if c in allowed_cpus]}
    s = sum(d['total'] for d in out.values())
    if out and T and s > T * 1.02:
        f = float(T) / s
        for d in out.values():
            d['total'] = int(d['total'] * f)
            d['avail0'] = int(d['avail0'] * f)
    return out


def _pick_cores(nv, comp, cpus_allowed, env, single):
    """other = clamp(round(25%×允许核数),2,6)；other 优先非计算节点的核，不够用计算节点尾部；
    cold = 计算节点其余核（≤ COLD_MAX）。显式 env 覆盖。"""
    src = 'auto'
    ec = parse_list(env.get('PAITON_FN_R4_COLD_CPUS', ''))
    eo = parse_list(env.get('PAITON_FN_R4_OTHER_CPUS', ''))
    allc = sorted(set(int(c) for c in cpus_allowed))
    if single or comp is None:
        comp_cpus, rest = allc, []
    else:
        comp_cpus = sorted(nv[comp]['cpus'])
        rest = [c for c in allc if c not in set(comp_cpus)]
    n_other = int(clamp(int(round(0.25 * len(allc))), 2, 6)) if len(allc) >= 4 else max(0, len(allc) - 2)
    other = rest[:n_other]
    need = n_other - len(other)
    cold_pool = list(comp_cpus)
    if need > 0:
        other = other + cold_pool[len(cold_pool) - need:]
        cold_pool = cold_pool[:len(cold_pool) - need]
    cold = cold_pool[:COLD_MAX]
    if not cold:                               # 极端：只有 1–2 核
        cold = allc[:1]
    if ec:
        cold, src = ec, 'env'
    if eo:
        other, src = eo, 'env'
    nth = _envi(env, 'PAITON_FN_R4_COLD_THREADS', len(cold))
    return {'cold': cold, 'other': other, 'threads': nth, 'src': src}


def _pick_compute(nv, probe, env):
    ov = _envi(env, 'PAITON_FN_BUDGET_COMPUTE_NODE', None)
    if ov is not None and ov in nv:
        return ov, 'env'
    gpu = probe.get('gpu') or {}
    gnode = _envi(env, 'PAITON_FN_BUDGET_GPU_NODE', gpu.get('numa_node', -1))
    cand = [n for n in nv if nv[n]['cpus']] or list(nv)
    best = max(cand, key=lambda n: (len(nv[n]['cpus']), 1 if n == gnode else 0,
                                    nv[n]['total'], -n))
    return best, 'most-cores'


def _place(nv, comp, layer, X, E, margin, svc_override):
    """每节点记账。返回 dict 或 None（必须项放不下）。所有量是字节。"""
    free = {n: nv[n]['avail0'] - margin[n] for n in nv}
    used = {n: {} for n in nv}

    def put(n, item, b):
        used[n][item] = used[n].get(item, 0) + b
        free[n] -= b

    others = [n for n in nv if n != comp]
    # 1) 转码缓冲：计算节点 → 其它节点（余量大者）
    xnode = comp if free[comp] - UNACCOUNTED >= X else None
    if xnode is None:
        for n in sorted(others, key=lambda n: -free[n]):
            if free[n] >= X:
                xnode = n
                break
    if xnode is None:
        return None
    put(xnode, 'xcode', X)
    if free[comp] < UNACCOUNTED:               # 冷线程自己的缓冲必在计算节点
        return None
    put(comp, 'unaccounted', UNACCOUNTED)
    # 2) 引擎其它（进程默认策略所在节点 = 服务节点）
    if svc_override is not None and svc_override in nv and svc_override != comp:
        svc = svc_override
    else:
        svc = None
        for n in sorted(others, key=lambda n: (-free[n], n)):
            if free[n] >= E:
                svc = n
                break
    if svc is None:                            # 没有别的节点装得下引擎 → 引擎也在计算节点
        if free[comp] < E:
            return None
        svc = comp
    put(svc, 'engine', E)
    # 3) 冷池：计算节点放满整层，其余整层按余量从大到小溢出
    k = int(clamp(math.floor(max(0, free[comp]) / layer), 0, N_LAYERS))
    layers = {n: 0 for n in nv}
    layers[comp] = k
    put(comp, 'pool', k * layer)
    left = N_LAYERS - k
    order = ([svc] if svc != comp else []) + sorted([n for n in others if n != svc],
                                                    key=lambda n: (-free[n], n))
    for n in order:
        if left <= 0:
            break
        m = int(clamp(math.floor(max(0, free[n]) / layer), 0, left))
        layers[n] += m
        put(n, 'pool', m * layer)
        left -= m
    if left > 0:
        return None
    return {'compute': comp, 'service': svc, 'xcode_node': xnode, 'layers': layers,
            'used': used, 'free': free, 'margin': margin}


def plan(probe, env, calib=None):
    """纯函数：同一份探测 + env（+ 校准）→ 同一份计划。拒绝时抛 Refuse。"""
    log = []
    degrade = []
    if env.get('PAITON_FN_BUDGET_DISABLE', '0') == '1':
        return {'version': VERSION, 'disabled': True, 'mode': 'disabled',
                'log': ['VSTRA PLAN %s disabled（PAITON_FN_BUDGET_DISABLE=1，各模块原行为）' % VERSION]}

    # ---- 显卡：只认 R9700
    gpu = probe.get('gpu')
    if not gpu:
        raise Refuse('gpu=none 不是 R9700 或找不到显卡 / no R9700 found：%s' % (probe.get('gpu_error') or '无 / none'))
    if int(gpu.get('vendor', 0)) != R9700_VENDOR or int(gpu.get('device', 0)) != R9700_DEVICE:
        raise Refuse('gpu=0x%04x:0x%04x 不是 R9700（0x1002/0x7551） / not an R9700'
                     % (int(gpu.get('vendor', 0)), int(gpu.get('device', 0))))
    vtot = int(gpu.get('vram_total', 0))
    vfree = vtot - int(gpu.get('vram_used', 0))
    if vtot < R9700_VRAM_TOTAL_MIN:
        raise Refuse('gpu=vram_total 显存总量 %s GiB < %s（不是 32 GB 的 R9700） / VRAM total below %s GiB (not a 32 GB R9700)' % (g(vtot), g(R9700_VRAM_TOTAL_MIN), g(R9700_VRAM_TOTAL_MIN)))
    if vfree < R9700_VRAM_FREE_MIN:
        raise Refuse('gpu=vram_free 启动空闲显存 %s GiB < %s（别的进程占着显卡） / free VRAM %s GiB below %s (another process is using the GPU)' % (g(vfree), g(R9700_VRAM_FREE_MIN), g(vfree), g(R9700_VRAM_FREE_MIN)))

    # ---- 主机总量
    T = int(probe.get('mem_total') or 0)
    A0 = int(probe.get('mem_available') or 0)
    if T <= 0 or A0 <= 0:
        raise Refuse('读不到 MemTotal/MemAvailable / cannot read MemTotal/MemAvailable')
    cgm = probe.get('cg_max')
    if cgm:
        T = min(T, int(cgm))
        A0 = min(A0, max(0, int(cgm) - int(probe.get('cg_current') or 0)))
    nv = _nodes_view(probe, T)
    if nv:                                     # 允许节点之和封顶（cpuset 只给部分节点时）
        T = min(T, sum(d['total'] for d in nv.values()))
        A0 = min(A0, sum(d['avail0'] for d in nv.values()))
    if T < 60 * GiB:                           # 框架最低要求系统内存 64 GB
        raise Refuse('mem<64G T=%.2f GiB < 60（框架最低要求 64 GB 内存） / at least 64 GB of system RAM required' % (T / GiB))
    Fj = _envf(env, 'PAITON_FN_BUDGET_FLOOR_GB', None)
    Fj = clamp(0.125 * T, 4 * GiB, 16 * GiB) if Fj is None else Fj * GiB
    Fp = Fj + max(1 * GiB, 0.015 * T)
    Fh = max(2 * GiB, 0.03 * T)
    cal = _calib_ok(calib, env)
    E = _envf(env, 'PAITON_FN_BUDGET_ENGINE_GB', None)
    E_src = 'env'
    if E is None:
        # 0.8.7 通用化 P3：校准系数默认 1.0（原设计 1.05）。实测值已是预热且跑过请求之后的空闲稳态，安全余量由 F（judge/plan/hard）
        # 单独留；W3 实测（扣掉识图 arena 外部分后）6.94 GiB ≈ 默认 7.08，×1.05 会让 C3 主机层少 0.5 GiB/1 段。要更保守可设 1.05。
        cf = _envf(env, 'PAITON_FN_BUDGET_CALIB_FACTOR', 1.0)
        E, E_src = (cal['engine'] * cf, 'calib') if cal and cal.get('engine') else (ENGINE_OTHER, 'default')
    else:
        E = E * GiB
    lock = _lock_level(probe, env)
    feats = _features(env)

    # ---- 节点
    single = len(nv) < 2 or env.get('PAITON_FN_BUDGET_SINGLE', '0') == '1'
    comp = svc_ov = None
    comp_why = 'single'
    if not single:
        comp, comp_why = _pick_compute(nv, probe, env)
        svc_ov = _envi(env, 'PAITON_FN_BUDGET_SERVICE_NODE', None)
    frac_ov = _envf(env, 'PAITON_FN_BUDGET_NODE_MARGIN_FRAC', None)

    def margins(Fglob, floor_b):
        m = {}
        for n in nv:
            t = nv[n]['total']
            x = max(floor_b, Fglob * t / T)
            if lock == 'H0':
                x = max(x, 0.15 * t)
            if frac_ov is not None:
                x = max(x, frac_ov * t)
            m[n] = x
        return m

    # ---- 显存 + 必须项，按上下文阶梯
    vcap = VRAM_FRAC * vfree
    v_base = cal['vram_base'] * 1.05 if cal and cal.get('vram_base') else V_BASE
    v_trans = max(V_TRANS, cal['trans_peak'] * 1.05) if cal and cal.get('trans_peak') else V_TRANS
    vfixed = v_base + V_STAGE + V_SCRATCH + V_GRAPH
    hot_cap = _envf(env, 'PAITON_FN_FNX_HOT_GIB', None)
    ctx_max = _envi(env, 'PAITON_FN_BUDGET_CTX_MAX', CTX_LADDER[0])
    ctx_min = _envi(env, 'PAITON_FN_BUDGET_CTX_MIN', 32768)
    ladder = [c for c in CTX_LADDER if ctx_min <= c <= ctx_max]
    if ctx_max not in ladder:
        ladder = [ctx_max] + ladder
    if env.get('PAITON_FN_BUDGET_CTX_LOCK', '0') == '1':
        ladder = ladder[:1]

    def must_at(ctx):
        kv = _kv_bytes(ctx)
        hot = vcap - vfixed - v_trans - kv
        if hot <= 0:
            return None
        hb = hot if hot_cap is None else min(hot, hot_cap * GiB)
        hl = int(min(N_EXPERTS, math.floor(hb / N_LAYERS / HOT_EXPERT_BYTES)))
        nc = N_EXPERTS - hl
        layer = nc * COLD_EXPERT_BYTES
        P = N_LAYERS * layer
        X = 2 * nc * XCODE_EXPERT_BYTES
        return {'ctx': ctx, 'kv': kv, 'hot_bytes': hot, 'hl': hl, 'nc': nc,
                'layer': layer, 'P': P, 'X': X, 'must': P + X + E}

    chosen = None
    tried = []
    for ctx in ladder:
        m = must_at(ctx)
        if m is None:
            tried.append('%d:显存不够' % ctx)
            continue
        ok_glob = A0 - Fp - m['must'] >= 0
        pl = None
        if ok_glob and not single:
            pl = _place(nv, comp, m['layer'], m['X'], E, margins(Fp, 2 * GiB), svc_ov)
        if ok_glob and (single or pl is not None):
            chosen = ('full', m, pl)
            break
        tried.append('%d:缺 %s' % (ctx, g(m['must'] + Fp - A0) if not ok_glob else '节点放不下'))
    if chosen is None:
        # 只跑基础引擎：硬下限，最小上下文
        for ctx in reversed(ladder):
            m = must_at(ctx)
            if m is None:
                continue
            if A0 - Fh - m['must'] < 0:
                continue
            pl = None
            if not single:
                pl = _place(nv, comp, m['layer'], m['X'], E, margins(Fh, 1 * GiB), svc_ov)
                if pl is None:
                    continue
            chosen = ('base-only', m, pl)
            break
    if chosen is None:
        m = must_at(ladder[-1])
        short = (m['must'] + Fh - A0) if m else float('nan')
        raise Refuse('mem 必须项放不下：上下文 %d 时 冷池 %s + 转码 %s + 引擎 %s + 硬下限 %s > 可用 %s（缺 %s）；试过 %s / required items do not fit in available memory (short %s; tried %s)'
                     % (ladder[-1], g(m['P']) if m else '?', g(m['X']) if m else '?', g(E), g(Fh),
                        g(A0), g(short) if m else '?', ' '.join(tried), g(short) if m else '?', ' '.join(tried)))
    mode, m, pl = chosen
    if m['ctx'] != ladder[0]:
        degrade.append({'feature': 'ctx', 'from': ladder[0], 'to': m['ctx'],
                        'short': None, 'why': '必须项放不下（%s）' % ' '.join(tried)})

    # ---- 可选功能（边选边落位：多节点时不能拆的块要单个节点放得下，平板按 0.5 GiB 块跨节点）
    Fuse = Fp if mode == 'full' else Fh
    O = max(0, A0 - Fuse - m['must'])
    O_glob = O
    if pl is not None:
        if pl['service'] != pl['compute']:
            gnodes = [pl['service']] + sorted([n for n in nv if n not in (pl['compute'], pl['service'])],
                                              key=lambda n: (-pl['free'][n], n))
        else:
            gnodes = [pl['compute']]
        gfree = {n: max(0, pl['free'][n]) for n in gnodes}
        O = min(O, sum(gfree.values()))
    else:
        gnodes, gfree = [], {}
    gplace = {}

    def fits_one(b):
        """不能拆的块：单节点时只看全局；多节点时返回第一个放得下的节点（服务节点优先）。"""
        if pl is None:
            return 'single'
        for n in gnodes:
            if gfree[n] >= b:
                return n
        return None

    def take_one(name, n, b):
        if pl is not None and b > 0:
            gfree[n] -= b
            gplace[name] = {str(n): int(b)}

    items = {'vision': {'mode': 'off', 'bytes': 0},
             'nvme': {'mode': 'off', 'bytes': 0, 'disk': 0, 'dir': None},
             'c3': {'mode': 'off', 'bytes': 0, 'segs32k': 0}}
    rem = O
    if mode == 'base-only':
        for f in sorted(feats):
            degrade.append({'feature': f, 'from': 'on', 'to': 'off', 'short': None,
                            'why': '只跑基础引擎'})
        feats_eff = set()
    else:
        feats_eff = set(feats)
    S_cap = clamp(0.125 * T, 2 * GiB, 16 * GiB)
    pin_cap = _envf(env, 'PAITON_FN_R8_HOST_PIN_GB', None)
    # 单段字节 = ceil(ctx/1696)×KV 页 + ckpt_cap×检查点（任务 O 逐字节公式，§4.5）。
    # GEOBACK / ckpt_cap 与 r8 读同一组 env（GEOBACK、GEOM_MAX、RESEND_KEEP[_MAX]）；
    # r8 只读计划值（启动行同时打计划值与 env 值，不一致且不是降级结果 → !!!）。
    # 显式 SEG32K_GB 仅作测试/应急覆盖。
    geoback = _geoback(env, feats)
    ckpt_cap = _ckpt_cap(env, geoback)
    ladder_n = LADDER_FULL if geoback else LADDER_MIN
    seg32k = _seg_bytes(SEG_CTX, ckpt_cap)
    _seg_ov = _envf(env, 'PAITON_FN_BUDGET_SEG32K_GB', None)
    if _seg_ov is not None:
        seg32k = _seg_ov * GiB
    mm_cache = _envf(env, 'PAITON_FN_BUDGET_MM_CACHE_GB', None)
    mm_cache = MM_CACHE if mm_cache is None else mm_cache * GiB
    for f in _order(env):
        if f not in feats_eff:
            continue
        if f == 'vision':
            need = int(VISION_HOST + 2 * mm_cache)
            n = fits_one(need)
            if rem >= need and n is not None:
                items['vision'] = {'mode': 'host', 'bytes': need, 'mm_cache': int(mm_cache)}
                rem -= need
                take_one('vision', n, need)
            else:
                degrade.append({'feature': 'vision', 'from': 'host', 'to': 'off',
                                'short': max(0, need - rem) if rem < need else None,
                                'why': '可选余量不够' if rem < need else '没有单个节点放得下'})
        elif f == 'nvme':
            nv_p = probe.get('nvme') or {}
            disk_cap = _envf(env, 'PAITON_FN_R8_DISK_GB', 32.0) * GiB
            disk = min(disk_cap, 0.5 * int(nv_p.get('free') or 0))
            if not nv_p.get('dir') or disk < 4 * GiB:
                degrade.append({'feature': 'nvme', 'from': 'direct', 'to': 'off', 'short': None,
                                'why': '目录不可用或空间 < 8 GiB'})
                continue
            need = 0 if nv_p.get('o_direct') else int(2 * seg32k)   # 过路缓冲 = 2 × 本次计划的单段
            n = fits_one(need) if need else 'none-needed'
            if rem >= need and n is not None:
                items['nvme'] = {'mode': 'direct' if need == 0 else 'buffered', 'bytes': need,
                                 'disk': int(disk), 'dir': nv_p.get('dir')}
                rem -= need
                if need:
                    take_one('nvme_transit', n, need)
                    degrade.append({'feature': 'nvme', 'from': 'direct', 'to': 'buffered',
                                    'short': None, 'why': '目录不支持 O_DIRECT'})
            else:
                degrade.append({'feature': 'nvme', 'from': 'direct', 'to': 'off',
                                'short': max(0, need - rem), 'why': '过路缓冲放不下'})
        elif f == 'c3':
            want = S_cap if pin_cap is None else min(S_cap, pin_cap * GiB)
            room = rem - C3_EXTRA
            xn = None
            if pl is not None:                          # 平板外占用在进程默认策略节点（服务节点）
                xn = pl['service'] if gfree.get(pl['service'], 0) >= C3_EXTRA else fits_one(C3_EXTRA)
                if xn is not None:
                    blocks = sum(int((gfree[n] - (C3_EXTRA if n == xn else 0)) // SLAB_BLOCK) for n in gnodes)
                    room = min(room, blocks * SLAB_BLOCK)
                else:
                    room = 0
            S = floor_half_gib(min(want, room))
            if S >= 2 * GiB:
                segs = int(S // seg32k)
                if segs < 3 and geoback:
                    # 设计 §4.5 退路：段数 < 3 → 关几何退避（GEOBACK 1→0，ckpt_cap 8→6，段变短）
                    old_cap = ckpt_cap
                    geoback = 0
                    ladder_n = LADDER_MIN
                    ckpt_cap = _ckpt_cap(env, 0)
                    seg32k = _seg_bytes(SEG_CTX, ckpt_cap)
                    segs = int(S // seg32k)
                    degrade.append({'feature': 'ladder', 'from': 1, 'to': 0,
                                    'ckpt_cap_from': old_cap, 'ckpt_cap_to': ckpt_cap,
                                    'seg32k': int(seg32k), 'short': None,
                                    'why': '可停车段数 < 3（S=%s）' % g(S)})
                items['c3'] = {'mode': 'host', 'bytes': int(S), 'want': int(want),
                               'segs32k': segs, 'extra': int(C3_EXTRA),
                               'blocks': int(S // SLAB_BLOCK)}
                rem -= S + C3_EXTRA
                if pl is not None:
                    take_one('c3_extra', xn, int(C3_EXTRA))
                    left, out = int(S), {}
                    for n in gnodes:
                        k = min(left, int(gfree[n] // SLAB_BLOCK) * SLAB_BLOCK)
                        if k > 0:
                            out[str(n)] = k
                            gfree[n] -= k
                            left -= k
                    gplace['c3_slab'] = out
                if S < want:
                    degrade.append({'feature': 'c3', 'from': g(want), 'to': g(S),
                                    'short': want - S, 'why': '可选余量'})
            else:
                degrade.append({'feature': 'c3', 'from': 'host', 'to': 'off',
                                'short': max(0, 2 * GiB + C3_EXTRA - rem), 'why': '平板 < 2 GiB'})
    if items['nvme']['mode'] != 'off' and items['c3']['mode'] == 'off':
        rem += items['nvme']['bytes']
        if 'nvme_transit' in gplace:
            for n, b in gplace.pop('nvme_transit').items():
                gfree[int(n)] += b
        items['nvme'] = {'mode': 'off', 'bytes': 0, 'disk': 0, 'dir': None}
        degrade.append({'feature': 'nvme', 'from': 'on', 'to': 'off', 'short': None,
                        'why': 'NVMe 层要主机热层中转，C3 主机层关了'})

    cores = _pick_cores(nv, comp, probe.get('cpus_allowed') or [], env, single)
    # 热专家预算写成 fnx_experts 取整后恰好 = hl 的值
    hot_gib_env = (m['hl'] + 0.5) * N_LAYERS * HOT_EXPERT_BYTES / GiB

    plan = {
        'version': VERSION,
        'mode': mode,
        'single': bool(single),
        'lock': lock,
        'T': int(T), 'A0': int(A0),
        'F': {'judge': int(Fj), 'plan': int(Fp), 'hard': int(Fh)},
        'vram': {'total': vtot, 'free': vfree, 'cap': int(vcap), 'fixed': int(vfixed),
                 'trans': int(v_trans), 'kv': int(m['kv']), 'hot': int(m['hl'] * N_LAYERS * HOT_EXPERT_BYTES),
                 'pci': gpu.get('pci'), 'gpu_node': gpu.get('numa_node', -1)},
        'ctx': int(m['ctx']), 'kv_bytes': int(m['kv']),
        'hot_per_layer': int(m['hl']), 'cold_per_layer': int(m['nc']),
        'hot_gib_env': round(hot_gib_env, 4),
        'pool': {'layer_bytes': int(m['layer']), 'total': int(m['P']),
                 'layers': ({str(n): int(c) for n, c in pl['layers'].items()} if pl else None)},
        'xcode': {'bytes': int(m['X']), 'node': (pl['xcode_node'] if pl else None), 'bufs': 2},
        'engine': {'bytes': int(E), 'src': E_src},
        'must': int(m['must']),
        'optional_total': int(O), 'optional_global': int(O_glob), 'optional_left': int(rem),
        'items': items,
        'place': (None if pl is None else {
            'compute': pl['compute'], 'compute_why': comp_why, 'service': pl['service'],
            'default_policy': ('preferred', pl['service']),
            'margin': {str(n): int(v) for n, v in pl['margin'].items()},
            'free_after_must': {str(n): int(v) for n, v in pl['free'].items()},
            'used': {str(n): {k: int(v) for k, v in d.items()} for n, d in pl['used'].items()},
            'g': gplace,
            'bind_touch': env.get('PAITON_FN_BUDGET_BIND_TOUCH', '1') == '1',
        }),
        'nodes': {str(n): {'total': d['total'], 'avail0': d['avail0'], 'cores': len(d['cpus'])}
                  for n, d in nv.items()},
        'cores': {'cold': fmt_list(cores['cold']), 'other': fmt_list(cores['other']),
                  'threads': cores['threads'], 'src': cores['src']},
        'guard': (env.get('PAITON_FN_GUARD') or '1').strip(),
        'degrade': degrade,
        'features': sorted(feats),
        'calib': (cal or {}).get('fingerprint'),
        'seg32k': int(seg32k),
        'ladder': int(ladder_n),
        'geoback': int(geoback),
        'ckpt_cap': int(ckpt_cap),
        # 引擎页几何（任务 O 逐字节核对；r8 起服务时从 kv_cache spec 读实际值逐字节比对）
        'c3geom': {'kv_page': KV_PAGE_BYTES, 'state_page': STATE_PAGE_BYTES,
                   'block': KV_BLK_TOK, 'state_groups': STATE_GROUPS,
                   'state_sum': int(STATE_GROUPS * STATE_PAGE_BYTES
                                    + (STATE_SUM_VISION_EXTRA
                                       if (items.get('vision') or {}).get('mode') == 'host' else 0))},
    }
    plan['digest'] = digest(plan)
    plan['log'] = log_lines(plan)
    return plan


def digest(plan):
    """计划内容摘要（不含 log/digest/时间戳）：三个消费者打印同一个摘要 = 一本账。"""
    d = {k: v for k, v in plan.items() if k not in ('log', 'digest', 'stamp')}
    return hashlib.sha1(json.dumps(d, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:12]


_WHY_EN = (('必须项放不下', 'required items do not fit'), ('只跑基础引擎', 'base engine only'),
           ('可选余量不够', 'not enough optional memory'), ('没有单个节点放得下', 'no single NUMA node can hold it'),
           ('目录不可用或空间 < 8 GiB', 'directory unusable or < 8 GiB free'), ('目录不支持 O_DIRECT', 'directory lacks O_DIRECT'),
           ('过路缓冲放不下', 'transit buffer does not fit'), ('可停车段数 < 3', 'fewer than 3 parkable segments'),
           ('可选余量', 'optional memory budget'), ('平板 < 2 GiB', 'slab below 2 GiB'),
           ('NVMe 层要主机热层中转', 'NVMe tier needs the C3 host tier, which is off'))


def why2(w):
    """降级原因 → 中文 / English（0.8.7 通用化：给别人用的提示一律双语；机器解析的 key=value 不变）。"""
    w = str(w)
    for zh, en in _WHY_EN:
        if w.startswith(zh):
            return '%s / %s' % (w, en)
    return w


def log_lines(p):
    if p.get('disabled'):
        return p['log']
    out = []
    pl = p.get('place')
    out.append('VSTRA PLAN %s T=%s A0=%s F=%s/%s/%s nodes=%d compute=%s service=%s gpu_node=%s '
               'lock=%s single=%d mode=%s digest=%s'
               % (p['version'], g(p['T']), g(p['A0']), g(p['F']['judge']), g(p['F']['plan']),
                  g(p['F']['hard']), len(p['nodes']),
                  ('node%s' % pl['compute']) if pl else '-', ('node%s' % pl['service']) if pl else '-',
                  p['vram']['gpu_node'] if p['vram']['gpu_node'] >= 0 else '未知',
                  p['lock'], int(p['single']), p['mode'], p['digest']))
    v = p['vram']
    out.append('VSTRA VRAM R9700 free=%s cap=%s fixed=%s trans=%s kv=%s(ctx=%d) hot=%s(%d/层)'
               % (g(v['free']), g(v['cap']), g(v['fixed']), g(v['trans']), g(v['kv']), p['ctx'],
                  g(v['hot']), p['hot_per_layer']))
    po = p['pool']
    if po['layers']:
        lay = ' '.join('node%s=%d层/%s' % (n, c, g(c * po['layer_bytes']))
                       for n, c in sorted(po['layers'].items()) if c)
    else:
        lay = 'single'
    out.append('VSTRA ITEM pool want=%s give=%s %s lock=%s'
               % (g(po['total']), g(po['total']), lay, '是' if p['lock'] == 'H2' else '否'))
    out.append('VSTRA ITEM xcode want=%s give=%s node=%s bufs=%d'
               % (g(p['xcode']['bytes']), g(p['xcode']['bytes']),
                  p['xcode']['node'] if p['xcode']['node'] is not None else 'single', p['xcode']['bufs']))
    out.append('VSTRA ITEM engine nominal=%s src=%s' % (g(p['engine']['bytes']), p['engine']['src']))
    it = p['items']
    gp = (pl or {}).get('g', {})

    def where(name):
        d = gp.get(name)
        if not d:
            return 'single' if not pl else '-'
        return ','.join('node%s:%s' % (n, g(b)) for n, b in sorted(d.items()))
    out.append('VSTRA ITEM vision mode=%s give=%s node=%s'
               % ({'host': '主机塔', 'off': 'off'}[it['vision']['mode']], g(it['vision']['bytes']),
                  where('vision')))
    c3 = it['c3']
    out.append('VSTRA ITEM c3 mode=%s want=%s give=%s segs32k=%d node=%s'
               % (c3['mode'], g(c3.get('want', 0)), g(c3['bytes']), c3.get('segs32k', 0), where('c3_slab')))
    out.append('VSTRA ITEM ladder geoback=%d ckpt_cap=%d seg32k=%s n=%d'
               % (int(p.get('geoback') or 0), int(p.get('ckpt_cap') or 0),
                  g(int(p.get('seg32k') or 0)), int(p.get('ladder') or 0)))
    nvm = it['nvme']
    out.append('VSTRA ITEM nvme mode=%s transit=%s disk=%s dir=%s'
               % (nvm['mode'], g(nvm['bytes']), g(nvm.get('disk', 0)), nvm.get('dir') or '-'))
    out.append('VSTRA ITEM cores cold=%s other=%s threads=%d src=%s'
               % (p['cores']['cold'], p['cores']['other'], p['cores']['threads'], p['cores']['src']))
    out.append('VSTRA ITEM optional total=%s left=%s' % (g(p['optional_total']), g(p['optional_left'])))
    for d in p['degrade']:
        bang = '!!! ' if d['feature'] in ('ctx',) or p['mode'] != 'full' else ''
        if d['feature'] == 'ladder':
            # 设计 §4.5 的固定行：GEOBACK 1→0（ckpt_cap 8→6，单段字节随之变短）
            out.append('%sVSTRA DEGRADE feature=ladder from=%s to=%s ckpt_cap_from=%s ckpt_cap_to=%s seg32k=%s why=%s'
                       % (bang, d['from'], d['to'], d.get('ckpt_cap_from', '?'), d.get('ckpt_cap_to', '?'),
                          g(d['seg32k']) if isinstance(d.get('seg32k'), (int, float)) else '?', why2(d['why'])))
            continue
        out.append('%sVSTRA DEGRADE feature=%s from=%s to=%s short=%s why=%s'
                   % (bang, d['feature'], d['from'], d['to'],
                      g(d['short']) if isinstance(d.get('short'), (int, float)) else '-', why2(d['why'])))
    if p['mode'] == 'base-only':
        out.append('!!! VSTRA BASE-ONLY 只跑基础引擎（余量低于规划下限，可选功能全关） / base engine only (memory below planning floor, all optional features off)')
    if p['lock'] == 'H0':
        out.append('!!! VSTRA LOCK H0 无硬保证（没有 memlock 权限，也没关 swap）')
    if pl is None:
        out.append('VSTRA PLACE single-node：不设内存策略')
    return out


# ---------------------------------------------------------------- 入口：写文件、设策略、exec
def write_plan(plan, path, probe):
    plan = dict(plan)
    plan['stamp'] = {'boot_id': probe.get('boot_id', ''), 'pid1_start': probe.get('pid1_start', ''),
                     'time': time.time(), 'probe_notes': probe.get('notes', [])}
    tmp = path + '.tmp.%d' % os.getpid()
    with open(tmp, 'w') as f:
        json.dump(plan, f, ensure_ascii=False, indent=1, sort_keys=True)
    os.replace(tmp, path)
    return plan


def set_default_policy(node):
    """MPOL_PREFERRED(node) 给本进程；execve 后 vLLM 的 API 进程和 EngineCore 都继承。"""
    import ctypes
    libc = ctypes.CDLL(None, use_errno=True)
    SYS_set_mempolicy = 238                     # x86_64
    mask = ctypes.c_ulong(1 << int(node))
    rc = libc.syscall(SYS_set_mempolicy, 1, ctypes.byref(mask), 64)   # 1 = MPOL_PREFERRED
    return rc == 0, ctypes.get_errno()


def _set_arg(argv, flag, value):
    out = list(argv)
    for i, a in enumerate(out):
        if a == flag and i + 1 < len(out):
            out[i + 1] = str(value)
            return out
        if a.startswith(flag + '='):
            out[i] = '%s=%s' % (flag, value)
            return out
    return out + [flag, str(value)]


def exec_argv(plan, argv):
    """vLLM 命令行：替换上下文/KV/mm 缓存；识图关 → 加 --language-model-only。"""
    a = list(argv)
    a = _set_arg(a, '--max-model-len', plan['ctx'])
    a = _set_arg(a, '--kv-cache-memory-bytes', plan['kv_bytes'])
    vis = plan['items']['vision']
    if vis['mode'] == 'host':
        a = _set_arg(a, '--mm-processor-cache-gb', '%.2f' % (vis['mm_cache'] / GiB))
        a = [x for x in a if x != '--language-model-only']
    elif '--language-model-only' not in a:
        a.append('--language-model-only')
    if (plan.get('guard') or '').strip() == '1' and 'vstra_mw.limit32k' not in a:
        a += ['--middleware', 'vstra_mw.limit32k']           # 守护 G3 ⑨（log 模式不挂）
    return a


def exec_env(plan, env):
    e = dict(env)
    e['PAITON_FN_FNX_HOT_GIB'] = '%.4f' % plan['hot_gib_env']
    e['PAITON_FN_R4_COLD_CPUS'] = plan['cores']['cold']
    e['PAITON_FN_R4_OTHER_CPUS'] = plan['cores']['other']
    e['PAITON_FN_R4_COLD_THREADS'] = str(plan['cores']['threads'])
    c3 = plan['items']['c3']
    e['PAITON_FN_R8_HOST_PIN_GB'] = '%.1f' % (c3['bytes'] / GiB) if c3['mode'] == 'host' else '0'
    e['PAITON_FN_VSTRA_PLAN'] = e.get('PAITON_FN_VSTRA_PLAN', '/dev/shm/vstra_plan.json')
    e['PAITON_FN_VSTRA_DIGEST'] = plan['digest']
    return e


def main(argv):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--probe-only', action='store_true')
    ap.add_argument('--plan', action='store_true')
    ap.add_argument('--write', default=None)
    ap.add_argument('--exec', dest='do_exec', action='store_true')
    ap.add_argument('cmd', nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    env = dict(os.environ)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import vstra_preflight as PF
    # 0.8.7 通用化 P3：先等可用内存稳定（上一个容器刚退出时内存还没还完 → A0 偏低 → 可选功能少给）
    if not a.probe_only and not (env.get('PAITON_FN_BUDGET_PROBE_JSON') or '').strip() \
            and env.get('PAITON_FN_BUDGET_DISABLE', '0') != '1':
        PF.settle_mem(env, log=lambda s: print(s, flush=True))
    probe = load_probe(env)
    if a.probe_only:
        print(json.dumps(probe, ensure_ascii=False, indent=1, sort_keys=True))
        return 0
    # P3：校准指纹（没设就自动生成；exec 后引擎里的 VSTRA MEASURE 用同一个值写校准）
    if not (env.get('PAITON_FN_BUDGET_FPRINT') or '').strip():
        env['PAITON_FN_BUDGET_FPRINT'] = PF.auto_fingerprint(probe, env)
        fp_src = 'auto'
    else:
        fp_src = 'env'
    # P1/P4：启动前自检 + 按 CPUID 选冷内核库；任何一项 FAIL → 在引擎起来之前拒绝
    pf = PF.preflight(probe, env, a.cmd)
    for line in pf['lines']:
        print(line, flush=True)
    if pf['refuse']:
        print('!!! VSTRA REFUSE %s' % pf['refuse'], flush=True)
        return 3
    env.update(pf['env'])
    calib = load_calib(env)
    cal_ok = _calib_ok(calib, env)
    rejected = False
    if cal_ok and cal_ok.get('engine') and not (0.6 * ENGINE_OTHER <= cal_ok['engine'] <= 1.6 * ENGINE_OTHER):
        print('VSTRA CALIB use=0 fprint=%s 校准里的引擎内存 %.2f GiB 与默认 %.2f 相差太大（超过 ±40%%），不用，按默认规划 / '
              'calibrated engine memory %.2f GiB is too far from the default %.2f (more than ±40%%), ignored'
              % (env['PAITON_FN_BUDGET_FPRINT'], cal_ok['engine'] / GiB, ENGINE_OTHER / GiB, cal_ok['engine'] / GiB, ENGINE_OTHER / GiB),
              flush=True)
        cal_ok, calib, rejected = None, None, True
    calp = env.get('PAITON_FN_BUDGET_CALIB') or ''
    if cal_ok:
        print('VSTRA CALIB use=1 fprint=%s src=%s engine=%.2f file=%s 读到本机校准，引擎内存按实测值规划 / '
              'using this machine\'s calibration, engine memory planned from the measured value'
              % (env['PAITON_FN_BUDGET_FPRINT'], fp_src, cal_ok.get('engine', 0) / GiB, calp), flush=True)
    elif not rejected:
        why = ('没设校准文件路径 / no calibration path' if not calp else
               '校准文件不存在 / no calibration file yet' if calibration_missing(calp) else
               '指纹不同（代码、配置或硬件变了）/ fingerprint differs (code, config or hardware changed)')
        print('VSTRA CALIB use=0 fprint=%s src=%s file=%s 这次用默认值规划，预热后写校准、下次启动读 / '
              'planning with defaults this time; calibration is written after warm-up and used next start（%s）'
              % (env['PAITON_FN_BUDGET_FPRINT'], fp_src, calp or '-', why), flush=True)
    try:
        plan_ = plan(probe, env, calib)
    except Refuse as e:
        print('!!! VSTRA REFUSE %s' % e, flush=True)
        return 3
    for line in plan_['log']:
        print(line, flush=True)
    a0c = (calib or {}).get('A0') if cal_ok else None
    if isinstance(a0c, (int, float)) and plan_.get('A0') and plan_['A0'] / GiB < a0c - 2.0:
        print('VSTRA DEGRADE feature=mem_a0 from=%.2f to=%.2f short=%.2f why=启动时可用内存比校准时少，可选功能（C3 主机层等）会少分 / '
              'less memory available than at calibration time, optional features (C3 host tier etc.) get less'
              % (a0c, plan_['A0'] / GiB, a0c - plan_['A0'] / GiB), flush=True)
    if a.write:
        env['PAITON_FN_VSTRA_PLAN'] = a.write
        plan_ = write_plan(plan_, a.write, probe)
    if a.plan and not a.do_exec:
        print(json.dumps(plan_, ensure_ascii=False, indent=1, sort_keys=True))
    if a.do_exec:
        cmd = [x for x in a.cmd if x != '--'] if a.cmd and a.cmd[0] == '--' else list(a.cmd)
        if not cmd:
            print('--exec 需要 -- 后面的命令', file=sys.stderr)
            return 2
        if plan_.get('disabled'):
            os.execvpe(cmd[0], cmd, env)
        pl = plan_.get('place')
        if pl:
            ok, err = set_default_policy(pl['service'])
            print('VSTRA PLACE default-policy preferred node%s %s'
                  % (pl['service'], 'OK' if ok else '!!! 失败 errno=%d' % err), flush=True)
        if cmd[:3] == ['python3', '-m', 'vllm.entrypoints.openai.api_server'] or \
                'vllm.entrypoints.openai.api_server' in cmd:
            cmd = exec_argv(plan_, cmd)
        print('VSTRA EXEC %s' % ' '.join(cmd[:4]), flush=True)
        os.execvpe(cmd[0], cmd, exec_env(plan_, env))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))


make_plan = plan        # 旧名
