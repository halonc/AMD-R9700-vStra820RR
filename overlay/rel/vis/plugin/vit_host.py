"""R14-B2 目标形态 c（VC 修复）：视觉塔权重主机化 + 借用 prefill 暂存区。

判据：`docs/R14-判据_第二批_20261203.md` §2 / §19 第 4 条；
依据：`docs/R14-Fable咨询2_内存预算与识图_20261204.md` §2 / §5（塔 0.84 GiB 放余量最大节点、
精确分配不要 torch 2 的幂取整、编码后 empty_cache）。
设计：`docs/R13-图片输入_目标形态可行性_20261202.md` §4.5。

默认关（`PAITON_FN_VIT_HOST=0`）。关闭时不替换任何函数，视觉塔保持常驻，生产逐位不变。
打开时（`PAITON_FN_VIT_HOST=1`）：

  c1 装载后（`load_weights` 末尾）把 `visual.*` 参数一次 D2H 到一条**精确大小**的
     pinned 主机缓冲，参数 `.data` 指向 R4 共用区（`fnx_experts._S['arena']['t']`）里的
     等长视图，`empty_cache()`；热池回到 10.0 GiB 的 856 MiB 由此还给系统。
  c2 包 `Qwen3_VisionTransformer.forward`：编码前排空上一轮预取（`_cputc_wait` +
     `wait_stream(cs)`），把 pinned 856 MiB H2D 进 arena，清 stage.owner；编码后
     `arena.dirty=True`、`_rel_record(0/1)`、`empty_cache()`。包 `Qwen4ExpModel.__call__`：
     LM 入口复位"权重有效"标志（同一步两张图只拷一次）。
  c3 安装点：由 `vision.install_vit()` 调用（`PAITON_FN_VIT_HOST=1`）；arena 不存在/
     太小则打日志并 no-op（退回常驻，不省显存）。
  c4 断言：流捕获中直接报错；要求 `cudagraph_mm_encoder` 关闭（否则 no-op）。
  c5 兼容：`_ensure_stage` 重建 arena 时按 `t` 身份检查并重指参数。

VC 修复（不再用 torch 的 pinned 分配）：
  * `torch.empty(pin_memory=True)` 按 2 的幂取整（856 MiB 实占 1 GiB），本模块改为
    `mmap + mbind(MPOL_PREFERRED) + hipHostRegister`，**字节数精确**。
  * 节点放置用 `vstra_budget.node_plan` 的余量最大节点（模块路径由
    `PAITON_FN_VSTRA_BUDGET` 指定，默认 `/opt/vstra/vstra_budget.py`、
    `/var/lib/vstra/r14/budget/vstra_budget.py`）；没有该模块 → 不 mbind（仍精确分配）。
  * H2D 用 `hipMemcpyAsync`（真 pinned DMA）；hip 不可用时退回 tensor `copy_`。

风险（文档 §4.5）：依赖 R4_ARENA=1；不能在捕获中调用视觉塔；不能对 ViT 做
torch.compile / `--cudagraph-mm-encoder`。第一版仍建议 `PAITON_FN_VISION_MAX_PIXELS=1048576`。
"""
import ctypes
import glob
import json
import os
import struct
import sys
import threading

import torch

_H = {
    'installed': False,
    'host': None,          # dict(ptr, n, node, hip)：精确 pinned 主机缓冲
    'host_t': None,        # torch pinned 回退（只在 mmap/注册失败时用）
    'items': [],           # [(param, off, nbytes)]
    'names': [],           # 与 items 对齐的参数名（G2 现读映射用）
    'total': 0,            # 实际参数字节数
    'alloc': 0,            # 对齐后的分配字节数
    'arena_t': None,       # 当前参数视图所在的 arena 张量（身份比较，c5）
    'ready': False,        # arena 当前是否放着有效视觉权重
    'model': None,
    'logged': set(),
    'node': None,
    'r15': False,          # 计划/统一分配器存在 → 只用 vision 块，禁止 torch pinned
    'off': False,          # R15 守护 G3：识图已关闭
    'reload': None,        # G2 现读：[(file, begin, nbytes)] 与 items 对齐
    'reload_why': '',
    'reload_on_demand': False,
    'model_dir': None,
}

_HIP = {'lib': None, 'tried': False}
_BUDGET = {'mod': None, 'tried': False}
_LOCK = threading.RLock()
GiB = 2 ** 30


def _log(msg):
    print('[PAITON_FN_VIT_HOST] ' + msg, file=sys.stderr, flush=True)


def _once(key, msg):
    if key in _H['logged']:
        return
    _H['logged'].add(key)
    _log(msg)


def enabled():
    v = os.environ.get('PAITON_FN_VIT_HOST', '0').strip().lower()
    return v in ('1', 'true', 'yes', 'on')


def plan_offsets(sizes, align=256):
    """纯函数：把每个张量的字节数按 align 对齐排进一条缓冲；返回 [(off, nbytes)], total。"""
    offs = []
    off = 0
    for nb in sizes:
        off = (off + align - 1) // align * align
        offs.append((off, int(nb)))
        off += int(nb)
    return offs, ((off + align - 1) // align * align)


def _visual_params(model):
    out = []
    for name, p in model.named_parameters():
        if not (name == 'visual' or name.startswith('visual.') or '.visual.' in name):
            continue
        if getattr(p, 'is_cuda', False) and p.numel() > 0:
            out.append((name, p))
    return out


def _arena():
    from . import fnx_experts as FX
    ar = FX._S.get('arena')
    return FX, ar


def _drain_prefetch(FX):
    """编码前把上一层的预取/转码排空（文档 §4.3 ①）。"""
    st = FX._S.get('stage')
    if st is not None:
        wait = getattr(FX, '_cputc_wait', None)
        if wait is not None:
            for b in range(len(getattr(st, 'owner', ()))):
                wait(b)
    cs = FX._S.get('cs')
    if cs is not None:
        torch.cuda.current_stream().wait_stream(cs)


# ---------------------------------------------------------------- 精确主机分配
def _hip_lib():
    if _HIP['tried']:
        return _HIP['lib']
    _HIP['tried'] = True
    try:
        hip = ctypes.CDLL('libamdhip64.so', use_errno=True)
        hip.hipHostRegister.restype = ctypes.c_int
        hip.hipHostRegister.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
        hip.hipHostUnregister.restype = ctypes.c_int
        hip.hipHostUnregister.argtypes = [ctypes.c_void_p]
        hip.hipMemcpyAsync.restype = ctypes.c_int
        hip.hipMemcpyAsync.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                       ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p]
        hip.hipMemcpy.restype = ctypes.c_int
        hip.hipMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                  ctypes.c_size_t, ctypes.c_int]
        _HIP['lib'] = hip
    except Exception as e:                          # noqa: BLE001
        _HIP['lib'] = None
        _once('no-hip', '!!! 加载 libamdhip64 失败（%r）→ H2D 退回 tensor 拷贝' % (e,))
    return _HIP['lib']


def _budget_module():
    if _BUDGET['tried']:
        return _BUDGET['mod']
    _BUDGET['tried'] = True
    cands = [os.environ.get('PAITON_FN_VSTRA_BUDGET', ''),
             '/opt/vstra/vstra_budget.py',
             '/var/lib/vstra/r14/budget/vstra_budget.py']
    for path in cands:
        if not path or not os.path.isfile(path):
            continue
        try:
            import importlib.util
            spec = importlib.util.spec_from_file_location('vstra_budget', path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _BUDGET['mod'] = mod
            return mod
        except Exception as e:                      # noqa: BLE001
            _once('budget-load-' + path, '!!! 载入 vstra_budget 失败（%s：%r）' % (path, e))
    try:
        import vstra_budget as mod                    # PYTHONPATH 里已有时
        _BUDGET['mod'] = mod
    except Exception:                               # noqa: BLE001
        _once('no-budget', 'vstra_budget 不存在 → 视觉塔不按 node_plan 绑节点（仍精确分配）')
    return _BUDGET['mod']


def _pick_node(nbytes):
    """余量最大节点：vstra_budget.node_plan(0 层, 本块 GiB, 0 元数据) 的 remain 最大者。"""
    mod = _budget_module()
    if mod is None:
        return None, 'no-budget'
    fn = getattr(mod, 'node_plan', None)
    if not callable(fn):
        return None, 'no-node_plan'
    try:
        p = fn(0, float(nbytes) / GiB, 0.0)
    except Exception as e:                          # noqa: BLE001
        return None, 'node_plan-error:%r' % (e,)
    if not isinstance(p, dict) or p.get('single'):
        return None, str((p or {}).get('reason', 'single'))
    nodes = p.get('nodes') or {}
    if not nodes:
        return None, 'no-nodes'
    node = max(nodes, key=lambda k: float(nodes[k].get('remain_gib', 0.0)))
    remain = float(nodes[node].get('remain_gib', 0.0))
    if remain + 1e-9 < float(nbytes) / GiB:
        return None, 'no-room（余量 %.2f GiB < 需要 %.2f GiB）' % (remain, float(nbytes) / GiB)
    return int(node), 'ok（node%s remain %.2f GiB，%s）' % (
        node, remain, p.get('target_reason', '?'))


def _libnuma():
    try:
        ln = ctypes.CDLL('libnuma.so.1', use_errno=True)
        ln.numa_available.restype = ctypes.c_int
        if ln.numa_available() < 0:
            return None
        return ln
    except Exception:                               # noqa: BLE001
        return None


def _r15_take(n, hip):
    """R15（实施计划 I4）：引擎进程里有计划时，读计划打 PLAN-READ，并取分配器的 'vision' 块。
    返回 dict / None（计划里识图主机塔是 off 或块不可用 → 调用方 no-op，**不再退回 torch pinned**）；
    返回 False = 不是 R15 模式（R14 的精确 mmap 原行为）。"""
    if os.environ.get('PAITON_FN_BUDGET_DISABLE', '0') == '1':
        return False
    try:
        import vstra_boot
    except Exception:                               # noqa: BLE001
        return False
    if vstra_boot.role() != 'engine':
        return False
    try:
        plan = vstra_boot.plan()
    except Exception:                               # noqa: BLE001
        plan = None
    arena = vstra_boot.arena()
    if plan is None and arena is None:
        return False                                # 没有计划：R14 原行为
    _H['r15'] = True                                # 已确认 R15：失败也只能 no-op
    if arena is None:
        _once('r15-noarena', '!!! VSTRA VIS 有计划但统一分配器不可用 → 不用主机塔（不退回 torch pinned）')
        return None
    if '_r15_plan' not in _H:
        _H['_r15_plan'] = vstra_boot.plan_read('vision', log=_log)
    blk = arena.take('vision', 0)
    if blk is None or blk.nbytes < n:
        _once('r15-miss', '!!! VSTRA VIS 计划里没有可用的识图主机塔块（或 %s < %d 字节）→ 不用主机塔'
              % ('None' if blk is None else blk.nbytes, n))
        return None
    if not blk.registered and not blk.register(
            lambda p, k: hip.hipHostRegister(ctypes.c_void_p(p), ctypes.c_size_t(k), 1) == 0,
            lambda p: hip.hipHostUnregister(ctypes.c_void_p(p))):
        _once('r15-reg', '!!! VSTRA VIS 识图塔块注册失败 → 不用主机塔')
        return None
    _H['node'] = blk.node
    _once('r15-ok', 'VSTRA VIS 识图塔主机副本 %.1f MiB 用统一分配器的块（node=%s）' % (n / 2 ** 20, blk.node))
    return {'ptr': int(blk.ptr), 'n': n, 'node': blk.node, 'r15': blk}


def _host_alloc(nbytes):
    """精确字节的 pinned 主机缓冲：mmap + mbind(MPOL_PREFERRED) + hipHostRegister。

    返回 dict(ptr, n, node) 或 None（调用方退回 torch pinned）。绝不按 2 的幂取整。
    """
    hip = _hip_lib()
    if hip is None:
        return None
    n = int(nbytes)
    if n <= 0:
        return None
    r15 = _r15_take(n, hip)                         # R15：只用统一分配器预留的块，不自己算预算
    if r15 is not False:
        return r15
    try:
        libc = ctypes.CDLL('libc.so.6', use_errno=True)
        libc.mmap.restype = ctypes.c_void_p
        libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
                              ctypes.c_int, ctypes.c_int, ctypes.c_long]
        libc.munmap.restype = ctypes.c_int
        libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        ptr = libc.mmap(None, n, 0x3, 0x22, -1, 0)      # PROT_READ|WRITE, MAP_PRIVATE|ANON
        if not ptr or ptr == ctypes.c_void_p(-1).value:
            raise RuntimeError('mmap 失败')
    except Exception as e:                          # noqa: BLE001
        _once('mmap-fail', '!!! 精确分配 mmap 失败（%r）→ 退回 torch pinned（会按 2 的幂取整）' % (e,))
        return None

    node, why = _pick_node(n)
    try:
        if node is not None:
            ln = _libnuma()
            if ln is not None:
                ln.mbind.restype = ctypes.c_int
                ln.mbind.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_int,
                                     ctypes.POINTER(ctypes.c_ulong), ctypes.c_ulong, ctypes.c_uint]
                mask = ctypes.c_ulong(1 << node)
                if ln.mbind(ctypes.c_void_p(ptr), ctypes.c_size_t(n), 1,
                            ctypes.byref(mask), ctypes.c_ulong(64), ctypes.c_uint(0)) != 0:
                    raise OSError(ctypes.get_errno(), 'mbind(MPOL_PREFERRED) node %s' % node)
            # 触碰每页，让页真的落在首选节点（不触碰则首次 H2D 时才落）
            buf = (ctypes.c_uint8 * n).from_address(ptr)
            npages = len(range(0, n, 4096))
            memoryview(buf)[::4096] = b'\x01' * npages
        if hip.hipHostRegister(ctypes.c_void_p(ptr), ctypes.c_size_t(n), 1) != 0:
            raise RuntimeError('hipHostRegister 失败（errno=%d）' % ctypes.get_errno())
    except Exception as e:                          # noqa: BLE001
        try:
            libc.munmap(ctypes.c_void_p(ptr), ctypes.c_size_t(n))
        except Exception:                           # noqa: BLE001
            pass
        _once('pin-fail', '!!! 精确分配/注册失败（%r）→ 退回 torch pinned' % (e,))
        return None
    _H['node'] = node
    _once('alloc-' + str(node), '精确分配 %.1f MiB（mmap + %s；不取整）' % (
        n / 2 ** 20, ('mbind node%s' % node) if node is not None else ('不绑：' + why)))
    return {'ptr': int(ptr), 'n': n, 'node': node}


def _host_free(mem):
    if not mem:
        return
    if mem.get('r15') is not None:                  # R15：块归分配器管（注销注册 + munlock + munmap）
        mem['r15'].free()
        return
    hip = _hip_lib()
    if hip is not None:
        try:
            hip.hipHostUnregister(ctypes.c_void_p(mem['ptr']))
        except Exception:                           # noqa: BLE001
            pass
    try:
        libc = ctypes.CDLL('libc.so.6', use_errno=True)
        libc.munmap.restype = ctypes.c_int
        libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        libc.munmap(ctypes.c_void_p(mem['ptr']), ctypes.c_size_t(mem['n']))
    except Exception:                               # noqa: BLE001
        pass


def _d2h(mem, off, p):
    """设备张量 p.data → 主机精确缓冲的 off 处（同步）。"""
    hip = _hip_lib()
    nb = int(p.numel()) * int(p.element_size())
    if hip is None:
        return False
    rc = hip.hipMemcpy(ctypes.c_void_p(mem['ptr'] + off), ctypes.c_void_p(int(p.data_ptr())),
                       ctypes.c_size_t(nb), 2)      # hipMemcpyDeviceToHost
    return rc == 0


def _h2d(ar_t, mem, nbytes, blocking):
    """主机精确缓冲 → arena。hip 可用时走 hipMemcpy(Async)（真 pinned DMA）。"""
    hip = _hip_lib()
    if hip is None:
        return False
    stream = 0
    if not blocking:
        try:
            stream = int(torch.cuda.current_stream().cuda_stream)
        except Exception:                           # noqa: BLE001
            stream = 0
    if stream:
        rc = hip.hipMemcpyAsync(ctypes.c_void_p(int(ar_t.data_ptr())),
                                ctypes.c_void_p(mem['ptr']), ctypes.c_size_t(int(nbytes)),
                                1, ctypes.c_void_p(stream))   # HostToDevice
    else:
        rc = hip.hipMemcpy(ctypes.c_void_p(int(ar_t.data_ptr())),
                           ctypes.c_void_p(mem['ptr']), ctypes.c_size_t(int(nbytes)), 1)
    return rc == 0


def _tower_loaded():
    return (_H['host'] is not None or _H['host_t'] is not None
            or bool(_H['reload_on_demand']))


def _release_host(collect=True):
    """释放塔的主机副本（pinned 块 / torch 回退）。参数视图仍留在 arena，由现读路径重填。"""
    mem = _H.get('host')
    n = int(mem['n']) if mem else 0
    if mem is not None:
        _host_free(mem)
    elif _H.get('host_t') is not None:
        try:
            n = int(_H['host_t'].numel())
        except Exception:                           # noqa: BLE001
            n = 0
    _H['host'] = None
    _H['host_t'] = None
    _H['ready'] = False
    if collect:
        try:
            import gc as _gc
            _gc.collect()
        except Exception:                           # noqa: BLE001
            pass
    return n


# ---------------------------------------------------------------- G2：从权重文件现读
def _st_header(path):
    """读 safetensors 头：返回 (header dict, 数据区起始字节)；失败 (None, None)。"""
    try:
        with open(path, 'rb') as f:
            raw = f.read(8)
            if len(raw) != 8:
                return None, None
            n = struct.unpack('<Q', raw)[0]
            if n <= 0 or n > (256 << 20):
                return None, None
            head = json.loads(f.read(n))
        return head, 8 + n
    except (OSError, ValueError, struct.error):
        return None, None


def _plan_reload():
    """建立参数名 → (权重文件, 数据偏移, 字节数) 映射；全部命中才返回 True。

    只读原模型目录里的 *.safetensors（跟随符号链接），逐张量按名重读，不需要
    再留一份 856 MiB 的主机副本。名字对不上（融合/改名）就放弃，G2 保留主机副本。
    """
    if _H['reload'] is not None:
        return True
    if _H['reload_why']:
        return False
    md = _H.get('model_dir')
    if not md or not os.path.isdir(md):
        _H['reload_why'] = '没有 model_dir'
        _once('reload-nodir', '!!! VSTRA VIS 现读：没有模型目录（%r）→ G2 不释放主机副本' % (md,))
        return False
    files = sorted(glob.glob(os.path.join(md, '*.safetensors')))
    files.sort(key=lambda p: (0 if 'vision' in os.path.basename(p).lower() else 1, p))
    idx = {}
    for path in files:
        head, base = _st_header(path)
        if not head:
            continue
        for k, v in head.items():
            if k == '__metadata__' or not isinstance(v, dict):
                continue
            off = v.get('data_offsets')
            if not off or len(off) != 2:
                continue
            idx.setdefault(k, (path, base + int(off[0]), int(off[1]) - int(off[0]),
                               v.get('shape')))
    out = []
    for name, (p, off, nb) in zip(_H['names'], _H['items']):
        cands = [name]
        if name.startswith('model.'):
            cands.append(name[6:])
        else:
            cands.append('model.' + name)
        hit = None
        for c in cands:
            e = idx.get(c)
            if e is not None and e[2] == nb and (e[3] is None or list(e[3]) == list(p.shape)):
                hit = e
                break
        if hit is None:
            for k, e in idx.items():
                if (k.endswith('.' + name) or k.endswith('.' + name.split('.', 1)[-1])) \
                        and e[2] == nb:
                    hit = e
                    break
        if hit is None:
            _H['reload_why'] = '找不到 %s（%d B）' % (name, nb)
            _once('reload-miss', '!!! VSTRA VIS 现读：%s → G2 不释放主机副本' % _H['reload_why'])
            return False
        out.append((hit[0], hit[1], hit[2]))
    _H['reload'] = out
    _log('VSTRA VIS 现读映射就绪：%d 个张量 / %d 个权重文件（G2 后按需重读）'
         % (len(out), len(set(x[0] for x in out))))
    return True


def _reload_from_disk():
    """G2 之后：把视觉权重从权重文件按块读回 arena（主机侧峰值 ≤ 8 MiB）。"""
    FX, ar = _arena()
    if ar is None:
        return False
    ar_t = ar['t']
    if int(ar['size']) < _H['alloc']:
        _once('reload-small', '!!! VSTRA VIS 现读：arena %.0f MiB < 需要 %.0f MiB'
              % (int(ar['size']) / 2 ** 20, _H['alloc'] / 2 ** 20))
        return False
    if ar_t is not _H['arena_t']:
        for p, off, nb in _H['items']:
            p.data = ar_t[off:off + nb].view(p.dtype).view(p.shape)
        _H['arena_t'] = ar_t
    chunk = 8 << 20
    try:
        for (_p, off, _nb), (path, begin, ln) in zip(_H['items'], _H['reload']):
            with open(path, 'rb') as f:
                f.seek(begin)
                pos, left = off, ln
                while left > 0:
                    k = min(left, chunk)
                    b = f.read(k)
                    if len(b) != k:
                        raise RuntimeError('短读 %s @%d（要 %d 得 %d）' % (path, pos, k, len(b)))
                    ar_t[pos:pos + k].copy_(torch.frombuffer(bytearray(b), dtype=torch.uint8))
                    pos += k
                    left -= k
    except Exception as e:                          # noqa: BLE001
        _once('reload-fail', '!!! VSTRA VIS 现读失败（%r）' % (e,))
        return False
    st = FX._S.get('stage')
    if st is not None:
        for b in range(len(getattr(st, 'owner', ()))):
            st.owner[b] = None
    ar['dirty'] = True
    _H['ready'] = True
    _H['arena_t'] = ar_t
    _once('reload-ok', 'VSTRA VIS 从权重文件现读 %.0f MiB → arena（G2 后每图一次）'
          % (_H['alloc'] / 2 ** 20))
    return True


# ---------------------------------------------------------------- G2 / G3 守护回调
def guard_vision_free(_level=2):
    """R15 守护 G2：释放塔的主机副本，之后带图请求从权重文件现读。"""
    if _H['off'] or _H['reload_on_demand']:
        return ''
    if _H['host'] is None and _H['host_t'] is None:
        return ''
    if not _plan_reload():
        return ''
    with _LOCK:
        if _H['reload_on_demand']:
            return ''
        n = _release_host()
        _H['reload_on_demand'] = True
    _log('VSTRA GUARD vision_free 释放塔主机副本 %.0f MiB（之后带图请求从权重文件现读）'
         % (n / 2 ** 20))
    return 'tower-host -%.0f MiB' % (n / 2 ** 20)


def guard_vision_on(_level=0):
    """G-fix：守护压力消失后恢复识图（G3 vision_off / G2 vision_free 之后）。

    主机副本已释放 → 改为每图编码前从权重文件现读（与 G2 之后相同）；删 API 侧标志；mm_ids 放行带图步。
    没关过、也没释放过 → 返回空（守护记为没东西可做）。"""
    was_off = _H['off']
    freed = _H['host'] is None and _H['host_t'] is None and bool(_H['items'])
    if not was_off and not (freed and not _H['reload_on_demand']):
        return ''
    with _LOCK:
        if freed and not _H['reload_on_demand']:
            if not _plan_reload():
                _log('!!! VSTRA GUARD vision_on：现读映射建不起来 → 识图保持关')
                return ''
            _H['reload_on_demand'] = True
        _H['off'] = False
    try:
        os.unlink(os.environ.get('PAITON_FN_VIT_OFF_FLAG', '/dev/shm/vstra_vision_off'))
    except OSError:
        pass
    try:
        from . import mm_ids as _mm
        _mm.vision_on()
    except Exception as e:                          # noqa: BLE001
        _log('!!! VSTRA GUARD vision_on：通知 mm_ids 失败 %r' % (e,))
    msg = 'vision=on（塔：%s）' % ('每图从权重文件现读' if _H['reload_on_demand'] else '主机副本')
    _log('VSTRA GUARD vision_on 恢复识图（%s）' % msg)
    return msg


def guard_vision_off(_level=3):
    """R15 守护 G3：关识图。释放主机副本、置标志（API 中间件回 4xx），引擎侧拒绝带图步。"""
    _H['off'] = True
    _H['reload_on_demand'] = False
    n = 0
    with _LOCK:
        if _H['host'] is not None or _H['host_t'] is not None:
            n = _release_host()
    try:
        from . import mm_ids as _mm
        _mm.vision_off()
    except Exception:                               # noqa: BLE001
        pass
    try:
        with open(os.environ.get('PAITON_FN_VIT_OFF_FLAG', '/dev/shm/vstra_vision_off'), 'w') as f:
            f.write('1\n')
    except OSError as e:
        _once('off-flag', '!!! 写识图关闭标志失败（%r）' % (e,))
    _log('!!! VSTRA GUARD vision_off 关闭识图（引擎拒绝带图步；释放主机塔 %.0f MiB）'
         % (n / 2 ** 20))
    return 'vision=off tower-host -%.0f MiB' % (n / 2 ** 20) if n else 'vision=off'



# ---------------------------------------------------------------- 会话 7 D1：视觉塔权重校验（只记录）
# PAITON_FN_VIS_DIAG=1 才启用；=0 时下面的函数在第一行 return，不算、不挂线程（与 0.8.6 逐位相同）。
# 装载时记每个视觉张量的校验和（int16/int32 视图求和，int64 累加；主机 pinned 与 arena 各一份）；
# 每次编码前（H2D/现读之后）与编码后在 GPU 上复核；主机副本由后台线程每 PAITON_FN_VIS_DIAG_HOST_S 秒复核。
# 只在不一致时打日志（前 20 次全打，之后每 100 次一次），指出最先不一致的张量名。
_D1 = {'on': None, 'ref': None, 'ref_gpu': None, 'bad': 0, 'chk': 0, 'thread': None, 'host_bad': 0}


def diag_on():
    if _D1['on'] is None:
        _D1['on'] = os.environ.get('PAITON_FN_VIS_DIAG', '0').strip() == '1'
    return _D1['on']


def _sum_view(t):
    es = int(t.element_size())
    if es == 2:
        return t.view(torch.int16)
    if es == 4:
        return t.view(torch.int32)
    return t.view(torch.uint8)


def _gpu_sums():
    return torch.stack([_sum_view(p.data.reshape(-1)).sum(dtype=torch.int64) for p, _o, _n in _H['items']])


def _host_sums():
    import numpy as np
    mem = _H.get('host')
    if mem is not None:
        base = (ctypes.c_uint8 * mem['n']).from_address(mem['ptr'])
        buf = np.frombuffer(base, dtype=np.uint8)
    elif _H.get('host_t') is not None:
        buf = _H['host_t'].numpy()
    else:
        return None
    out = []
    for p, off, nb in _H['items']:
        es = int(p.element_size())
        dt = np.int16 if es == 2 else (np.int32 if es == 4 else np.uint8)
        out.append(int(buf[off:off + nb].view(dt).sum(dtype=np.int64)))
    return out


def _d1_names(idx, k=8):
    names = _H.get('names') or []
    return [names[i] if i < len(names) else '#%d' % i for i in idx[:k]]


def d1_init():
    """offload_after_load 末尾调用：记基准（主机 + arena），二者应相同。"""
    if not diag_on() or not _H['items']:
        return
    try:
        ref_h = _host_sums()
        ref_g = _gpu_sums()
        g = ref_g.tolist()
        _D1['ref'] = g
        _D1['ref_gpu'] = ref_g
        diff = [i for i, (a, b) in enumerate(zip(ref_h or g, g)) if a != b]
        _log('VSTRA VISDIAG D1 on：基准 %d 个张量（主机 %s，arena 与主机%s）'
             % (len(g), '有' if ref_h is not None else '无', '一致' if not diff else '不一致 %r' % _d1_names(diff)))
        if _D1['thread'] is None:
            iv = float(os.environ.get('PAITON_FN_VIS_DIAG_HOST_S', '600') or 600)
            th = threading.Thread(target=_d1_host_loop, args=(iv,), name='visdiag-d1', daemon=True)
            _D1['thread'] = th
            th.start()
    except Exception as e:                          # noqa: BLE001
        _log('!!! VSTRA VISDIAG D1 基准失败（%r）→ D1 关' % (e,))
        _D1['on'] = False


def d1_check(when):
    """编码前（when='pre'）/ 编码后（'post'）复核 arena 里的视觉权重。"""
    if not diag_on() or _D1['ref_gpu'] is None:
        return
    try:
        cur = _gpu_sums()
        _D1['chk'] += 1
        bad = (cur != _D1['ref_gpu']).nonzero().flatten().tolist()
        if bad:
            _D1['bad'] += 1
            n = _D1['bad']
            if n <= 20 or n % 100 == 0:
                _log('!!! VSTRA VISDIAG D1 arena 视觉权重不一致 when=%s 张量 %d/%d 个 前几个=%r（第 %d 次 / 共查 %d 次）'
                     % (when, len(bad), len(_H['items']), _d1_names(bad), n, _D1['chk']))
    except Exception as e:                          # noqa: BLE001
        _once('d1-check-fail', '!!! VSTRA VISDIAG D1 复核失败（%r）' % (e,))


def _d1_host_once():
    """主机 pinned 副本复核一次；返回不一致的张量下标列表（None = 没查）。"""
    if _H.get('host') is None and _H.get('host_t') is None:
        return None                                 # G2 已释放主机副本 / 现读模式
    with _LOCK:                                     # 与 G2/G3 释放主机缓冲互斥
        cur = _host_sums()
    if cur is None or _D1['ref'] is None:
        return None
    bad = [i for i, (a, b) in enumerate(zip(cur, _D1['ref'])) if a != b]
    if bad:
        _D1['host_bad'] += 1
        n = _D1['host_bad']
        if n <= 20 or n % 100 == 0:
            _log('!!! VSTRA VISDIAG D1 主机 pinned 视觉权重不一致 张量 %d/%d 个 前几个=%r（第 %d 次）'
                 % (len(bad), len(cur), _d1_names(bad), n))
    return bad


def _d1_host_loop(iv):
    import time as _t
    while True:
        _t.sleep(max(30.0, iv))
        try:
            _d1_host_once()
        except Exception as e:                      # noqa: BLE001
            _once('d1-host-fail', '!!! VSTRA VISDIAG D1 主机复核失败（%r）' % (e,))


def _copy_weights():
    """pinned -> arena（当前流），并清 owner / 置 dirty。"""
    FX, ar = _arena()
    if ar is None or (_H['host'] is None and _H['host_t'] is None):
        return False
    ar_t = ar['t']
    if ar_t is not _H['arena_t']:
        # c5：arena 被重建，按相同 offset 重指参数
        if int(ar['size']) < _H['alloc']:
            _once('arena-small', '!!! arena 重建后只有 %.0f MiB < 需要 %.0f MiB → 保持旧视图，本次不 H2D'
                  % (int(ar['size']) / 2 ** 20, _H['alloc'] / 2 ** 20))
            return False
        for p, off, nb in _H['items']:
            p.data = ar_t[off:off + nb].view(p.dtype).view(p.shape)
        _H['arena_t'] = ar_t
        _H['ready'] = False
        _once('arena-rebuild', 'arena 重建：已把 %d 个视觉张量重指到新共用区' % len(_H['items']))
    n = _H['alloc']
    if _H['host'] is not None:
        ok = _h2d(ar_t, _H['host'], n, blocking=False)
        if not ok:
            _once('h2d-fail', '!!! hipMemcpyAsync 失败 → 退回 tensor 拷贝（同步）')
            mem = _H['host']
            buf = (ctypes.c_uint8 * mem['n']).from_address(mem['ptr'])
            t = torch.frombuffer(memoryview(buf), dtype=torch.uint8)[:n]
            ar_t[:n].copy_(t, non_blocking=False)
    else:
        ar_t[:n].copy_(_H['host_t'][:n], non_blocking=True)
    st = FX._S.get('stage')
    if st is not None:
        for b in range(len(getattr(st, 'owner', ()))):
            st.owner[b] = None
    ar['dirty'] = True
    _H['ready'] = True
    return True


def _before_encode():
    if not _tower_loaded():
        return
    if _H['off']:
        raise RuntimeError('[PAITON_FN_VIT_HOST] 识图已在守护 G3 关闭：拒绝带图请求')
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError('[PAITON_FN_VIT_HOST] 视觉塔在 CUDA graph 捕获中被调用（禁止）')
    FX, ar = _arena()
    if ar is None:
        return
    with _LOCK:
        if _H['ready'] and ar['t'] is _H['arena_t']:
            return
        _drain_prefetch(FX)
        if _H['reload_on_demand']:
            if _reload_from_disk():
                _once('h2d-reload', '每图编码前从权重文件现读 %.0f MiB → arena（G2 后）'
                      % (_H['alloc'] / 2 ** 20))
            return
        if _copy_weights():
            _once('h2d', '每图编码前 H2D %.0f MiB（pinned → arena；首次记录）' % (_H['alloc'] / 2 ** 20))


def _serving_after_capture():
    """empty_cache 只在捕获完成后做：profile/捕获阶段的 free 会喂给 KV 预算，
    提前释放缓存可能让 KV 多占到视觉塔那 0.84 GiB。"""
    try:
        from . import mm_ids as _m
        if _m.enabled():
            return bool(_m._STATE.get('post_capture'))
    except Exception:                               # noqa: BLE001
        pass
    return True


def _after_encode():
    if not _tower_loaded():
        return
    FX, ar = _arena()
    if ar is not None:
        ar['dirty'] = True
    st = FX._S.get('stage')
    if st is not None:
        rec = getattr(FX, '_rel_record', None)
        if rec is not None:
            for b in range(len(getattr(st, 'owner', ()))):
                rec(b)
    if os.environ.get('PAITON_FN_VIT_EMPTY_CACHE', '1') != '0' and _serving_after_capture():
        try:
            torch.cuda.empty_cache()
        except Exception:                           # noqa: BLE001
            pass


def _vision_forward(self, *args, **kwargs):
    if _H['off']:
        raise RuntimeError('[PAITON_FN_VIT_HOST] 识图已在守护 G3 关闭：拒绝带图请求')
    if not _tower_loaded():
        return _H['orig_forward'](self, *args, **kwargs)
    _before_encode()
    d1_check('pre')
    try:
        return _H['orig_forward'](self, *args, **kwargs)
    finally:
        d1_check('post')
        _after_encode()


def _lm_entry(self, *args, **kwargs):
    if _tower_loaded():
        # LM 一进来就说明本步的专家搬运马上要覆盖 arena；同一步两张图在塔 forward 里只拷一次。
        _H['ready'] = False
    return _H['orig_lm_call'](self, *args, **kwargs)


def offload_after_load(model):
    """c1：装载后把视觉塔权重搬到精确 pinned host，参数指向 arena。返回 True/False。"""
    if not enabled():
        return False
    if _H['host'] is not None or _H['host_t'] is not None:
        return True
    if not torch.cuda.is_available():
        _once('no-cuda', '无 CUDA 设备 → no-op')
        return False
    try:
        FX, ar = _arena()
    except Exception as e:                          # noqa: BLE001
        _once('no-fx', '!!! 读 fnx_experts._S 失败（%r）→ no-op' % (e,))
        return False
    if ar is None:
        _once('no-arena', 'R4_ARENA 未开或 arena 不存在 → no-op（视觉塔保持常驻）')
        return False
    params = _visual_params(model)
    if not params:
        _once('no-visual', '模型里没有 visual.* 参数（视觉塔未建）→ no-op')
        return False

    sizes = [int(p.numel()) * int(p.element_size()) for _, p in params]
    offs, alloc = plan_offsets(sizes)
    ar_size = int(ar['size'])
    if alloc > ar_size:
        _once('arena-too-small', '!!! arena %.0f MiB < 视觉塔 %.0f MiB → no-op（保持常驻）'
              % (ar_size / 2 ** 20, alloc / 2 ** 20))
        return False

    mem = _host_alloc(alloc)
    host_t = None
    if mem is None:
        if _H['r15']:
            _once('r15-nofallback', '!!! VSTRA VIS 没有可用的识图塔块 → 不用主机塔（不退回 torch pinned）')
            return False
        try:
            host_t = torch.empty(alloc, dtype=torch.uint8, pin_memory=True)
            _once('torch-fallback', '!!! 精确分配失败 → 用 torch pinned %.0f MiB（实占按 2 的幂取整）'
                  % (alloc / 2 ** 20))
        except Exception as e:                      # noqa: BLE001
            _once('pin-fail', '!!! pinned 分配失败（%r）→ no-op' % (e,))
            return False

    items = []
    for (name, p), (off, nb) in zip(params, offs):
        if mem is not None:
            if not _d2h(mem, off, p):
                _once('d2h-fail', '!!! hipMemcpy D2H 失败 → 整块放弃（视觉塔保持常驻）')
                _host_free(mem)
                return False
        else:
            dst = host_t[off:off + nb].view(p.dtype).view(p.shape)
            dst.copy_(p.data, non_blocking=False)
        items.append((p, off, nb))
    torch.cuda.synchronize()                        # 装载期一次，确保 pinned 里有完整权重

    ar_t = ar['t']
    for p, off, nb in items:
        p.data = ar_t[off:off + nb].view(p.dtype).view(p.shape)
    if mem is not None:
        if not _h2d(ar_t, mem, alloc, blocking=True):
            _once('h2d-init-fail', '!!! 初次 H2D 失败（参数视图已在 arena 上）')
    else:
        ar_t[:alloc].copy_(host_t[:alloc], non_blocking=False)
    ar['dirty'] = True
    _H.update({'host': mem, 'host_t': host_t, 'items': items, 'total': sum(sizes),
               'names': [name for name, _p in params],
               'alloc': alloc, 'arena_t': ar_t, 'ready': True, 'model': model,
               'reload': None, 'reload_why': '', 'reload_on_demand': False})
    try:
        torch.cuda.empty_cache()
    except Exception:                               # noqa: BLE001
        pass
    how = ('精确 mmap+hipHostRegister%s' % (('，node%s' % _H['node']) if _H['node'] is not None
                                            else '，不绑节点')) if mem is not None else 'torch pinned 回退'
    if mem is not None and mem.get('r15') is not None:
        how = '统一分配器 vision 块，node%s' % _H['node']
    _log('pinned 视觉塔 %.0f MiB（%s；%d 张量 / %d 参数 / %d B；arena %.0f MiB；已从显存常驻移除）'
         % (alloc / 2 ** 20, how, len(items), sum(int(p.numel()) for _, p in params),
            sum(sizes), ar_size / 2 ** 20))
    _log('参数视图 -> arena[0:%d]，每图编码前 H2D 一次；LM 入口复位有效标志' % alloc)
    d1_init()
    return True


def install(vllm_config=None):
    if not enabled():
        return False
    if _H['installed']:
        return True
    mc = getattr(vllm_config, 'model_config', None) if vllm_config is not None else None
    if mc is not None:
        _H['model_dir'] = getattr(mc, 'model', None) or getattr(mc, 'model_name_or_path', None)
    cc = getattr(vllm_config, 'compilation_config', None) if vllm_config is not None else None
    if cc is not None and getattr(cc, 'cudagraph_mm_encoder', False):
        _log('!!! cudagraph_mm_encoder=True（会把权重指针录进图）→ 不装 c')
        return False
    try:
        from . import model as _pm
        from vllm.models.qwen4_exp.amd import model as QM
        from vllm.model_executor.models import qwen3_vl as Q
    except Exception as e:                          # noqa: BLE001
        _log('!!! 导入失败（%r）→ 不装' % (e,))
        return False

    cls = getattr(_pm, 'PaitonFlashNextForConditionalGeneration', None)
    if cls is not None and not getattr(cls.load_weights, '_r14b2_vit_host', False):
        orig_lw = cls.load_weights

        def _load_weights(self, weights):
            ret = orig_lw(self, weights)
            try:
                offload_after_load(self)
            except Exception as e:                  # noqa: BLE001
                _log('!!! offload_after_load 失败（%r）→ 视觉塔保持常驻' % (e,))
            return ret
        _load_weights._r14b2_vit_host = True
        cls.load_weights = _load_weights

    if not getattr(QM.Qwen4ExpModel.__call__, '_r14b2_vit_host_lm', False):
        _H['orig_lm_call'] = QM.Qwen4ExpModel.__call__

        def _lm_call(self, *args, **kwargs):
            return _lm_entry(self, *args, **kwargs)
        _lm_call._r14b2_vit_host_lm = True
        QM.Qwen4ExpModel.__call__ = _lm_call

    if not getattr(Q.Qwen3_VisionTransformer.forward, '_r14b2_vit_host', False):
        _H['orig_forward'] = Q.Qwen3_VisionTransformer.forward

        def _fwd(self, *args, **kwargs):
            return _vision_forward(self, *args, **kwargs)
        _fwd._r14b2_vit_host = True
        Q.Qwen3_VisionTransformer.forward = _fwd

    _H['installed'] = True
    _log('installed（装载后精确 pinned 主机化；arena 不存在/太小则 no-op）')
    return True
