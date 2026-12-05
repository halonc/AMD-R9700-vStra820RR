"""R4-2 prefill 路径（可复用模块，供 R4-4 接服务）。

结构（与 docs/R4_计划书.md §2 的 prefill 一节对应）：
  * 热专家：显存里的 Paiton 槽（本模块用 R4-1 的 transcode 从 v4 生成，与服务里由 load_fnq 生成等价）。
  * 冷专家：主机 pinned 内存里的 **v4 expert-major 块**（每专家 [gw|gs|ge|dw|ds|de] 连续，1,920,008 B）。
  * 每层每步：routing → 用到的冷专家 → copy stream 上 H2D 到 v4 暂存（双缓冲）→ R4-1 转码到 Paiton 暂存槽
    → 本层 ExpertSrc 表把冷专家条目指到暂存槽、loc_map 全本地 → Paiton prefill 内核（行段 = 整步 m）。
  * 叠加：第 k 层的 H2D+转码（copy stream）与第 k-1 层的计算（compute stream）重叠。

用法见 mb_pf.py；本文件只依赖 `r4.so` 与 Paiton 的 `moe_native`（NativeExperts 只借用它的 partial 与 src 表布局）。
"""
import ctypes as C
import os
import numpy as np
import torch

H, I = 2560, 640
N_EXPERTS = 512
TOP_K = 10
# Paiton 目的段每专家字节（gu_codes, gu_scales, gu_exp2, dn_codes, dn_scales, dn_exp2）
SZ = (1228800, 51200, 1, 614400, 30720, 1)
# v4 源段每专家字节（ge/de 是 float32）
SZ_V4 = (1228800, 51200, 4, 614400, 25600, 4)
V4_EXP = sum(SZ_V4)               # 1,920,008
OFF_V4 = tuple(int(x) for x in np.concatenate([[0], np.cumsum(SZ_V4)[:-1]]))  # gw,gs,ge,dw,ds,de 起点
# 导出的真实码本（manifest.json tensor_index .*.experts.gu_codes "level_table"）：
# [-8,-5,-3,-1,1,3,5,8]（非均匀）；旧代码里用均匀 [-4..3] 是一个 bug（R4-3 §13）。
LEVELS = [-8, -5, -3, -1, 1, 3, 5, 8]
FMT = {'bits_gu': 3, 'bits_dn': 3, 'table_gu': [float(v) for v in LEVELS],
       'table_dn': [float(v) for v in LEVELS], 'group': 64, 'smode': 1, 'exp2': True,
       'amode': 1, 'hidden': H, 'inter': I}   # served_sites.expert_amode = 1


def _lib():
    import r4
    L = r4.lib()
    V = C.c_void_p
    L.r4_pin_alloc.restype = V
    L.r4_pin_alloc.argtypes = [C.c_long]
    L.r4_pin_free.argtypes = [V]
    L.r4_h2d.argtypes = [V, V, C.c_long, V]
    L.r4_h2d.restype = C.c_int
    for f in ('r4_stream_create', 'r4_event_create'):
        getattr(L, f).argtypes = [C.POINTER(V)]
    for f in ('r4_stream_destroy', 'r4_stream_sync', 'r4_event_destroy', 'r4_event_sync'):
        getattr(L, f).argtypes = [V]
    L.r4_event_record.argtypes = [V, V]
    L.r4_event_wait.argtypes = [V, V]
    L.r4_event_ms.argtypes = [V, V]
    L.r4_event_ms.restype = C.c_float
    return L


class Pinned:
    """主机 pinned 块（优先 libr4 的 hipHostMalloc portable；失败退回 torch pinned）。

    R5-1：`thp=True` 时走 2 MB 大页（mmap + MADV_HUGEPAGE + hipHostRegister），失败自动退回 hipHostMalloc。
    """

    def __init__(self, nbytes, thp=False, node_split=None):
        """R6-4：`node_split=(frac0, nodeA, nodeB)` 时把这块内存按比例 mbind 到两个 NUMA 节点。

        做法：先 mmap 一块匿名区（不走 hipHostMalloc，才能真正 mbind），把两段分别 `mbind(MPOL_BIND)`，
        再把整块 `hipHostRegister` 成 pinned（GPU 仍可直接 DMA 访问）。自测记录 `self.node_of_row`。
        """
        L = _lib()
        self.L = L
        self.n = int(nbytes)
        self.thp = False
        self.node_split = node_split
        p = None
        if node_split is not None:
            p = self._alloc_numa(node_split)
            if p:
                self.ptr = p
                self.t = None
                self.np = np.frombuffer((C.c_uint8 * self.n).from_address(p), dtype=np.uint8)
                return
        if thp:
            if self._thp_api(L):
                p = L.r4_pin_alloc_thp(self.n)
                self.thp = bool(p)
        if not p:
            p = L.r4_pin_alloc(self.n)
        if p:
            self.ptr = p
            self.t = None
            buf = (C.c_uint8 * self.n).from_address(p)
            self.np = np.frombuffer(buf, dtype=np.uint8)
        else:                                        # 最后退路：torch 的 pinned（语义相同，慢一点）
            self.t = torch.empty(self.n, dtype=torch.uint8, pin_memory=True)
            self.ptr = C.c_void_p(self.t.data_ptr())
            self.np = self.t.numpy()

    def _alloc_numa(self, node_split):
        """mmap + 两段 mbind + hipHostRegister；失败返回 None（调用方退回普通路径）。"""
        frac0, na, nb = node_split
        try:
            libc = C.CDLL('libc.so.6', use_errno=True)
            libnuma = C.CDLL('libnuma.so.1', use_errno=True)
            libnuma.numa_available.restype = C.c_int
            if libnuma.numa_available() < 0:
                return None
            # ctypes 默认把 Python int 当 C int（32 位）传 —— 指针会被截断，mbind 就 EINVAL。
            libnuma.mbind.restype = C.c_int
            libnuma.mbind.argtypes = [C.c_void_p, C.c_ulong, C.c_int, C.POINTER(C.c_ulong),
                                      C.c_ulong, C.c_uint]
            libnuma.numa_alloc_onnode.restype = C.c_void_p
            libnuma.numa_alloc_onnode.argtypes = [C.c_size_t, C.c_int]
            libc.mmap.restype = C.c_void_p
            libc.mmap.argtypes = [C.c_void_p, C.c_size_t, C.c_int, C.c_int, C.c_int, C.c_long]
            MAP_PRIVATE, MAP_ANONYMOUS, PROT = 0x02, 0x20, 0x3
            p = libc.mmap(None, self.n, PROT, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0)
            if not p or p == C.c_void_p(-1).value:
                return None
            split = (int(self.n * frac0) // 4096) * 4096      # mbind 的 addr 必须页对齐（否则 EINVAL）
            for (off, ln, nd) in ((0, split, na), (split, self.n - split, nb)):
                if ln <= 0:
                    continue
                mask = C.c_ulong(1 << nd)
                if libnuma.mbind(C.c_void_p(p + off), C.c_size_t(ln), C.c_int(2), C.byref(mask),
                                 C.c_ulong(64), C.c_uint(0)) != 0:
                    raise OSError(C.get_errno(), 'mbind node %d' % nd)
            # 触碰（让页真的落到指定节点），再注册成 pinned
            buf = np.frombuffer((C.c_uint8 * self.n).from_address(p), dtype=np.uint8)
            buf[::4096] = 1
            r = self.L.r4_pin_register(C.c_void_p(p), C.c_long(self.n))
            if not r:
                return None
            self.numa = (na, nb, split)
            return p
        except Exception as e:                       # noqa: BLE001  任何一步失败都退回普通池
            if os.environ.get('R4_PIN_DEBUG', '0') == '1':
                import traceback
                print('[pf] NUMA 分配失败：%r' % (e,), flush=True)
                traceback.print_exc()
            return None

    @staticmethod
    def _thp_api(L):
        try:
            L.r4_pin_alloc_thp.restype = C.c_void_p
            L.r4_pin_alloc_thp.argtypes = [C.c_long]
            L.r4_pin_free_thp.argtypes = [C.c_void_p, C.c_long]
            L.r4_thp_bytes.restype = C.c_long
            L.r4_thp_bytes.argtypes = [C.c_void_p, C.c_long]
            return True
        except AttributeError:                       # 旧 libr4：没有大页接口
            return False

    def thp_bytes(self):
        """落在透明大页上的字节数（诊断；-1 = 读不到）。"""
        if not self.thp:
            return 0
        try:
            return int(self.L.r4_thp_bytes(self.ptr, self.n))
        except Exception:                            # noqa: BLE001
            return -1

    def free(self):
        if self.t is None and self.ptr:
            if self.thp:
                self.L.r4_pin_free_thp(self.ptr, self.n)
            else:
                self.L.r4_pin_free(self.ptr)
            self.ptr = None


class Layer:
    """一层的热/冷划分与数据：主机 pinned v4 池（冷，按暂存槽顺序）+ 显存热池 + exp2。"""

    def __init__(self, v4file, hot_ids, cold_ids, hot_gu, hot_gs, hot_dn, hot_ds, exp2_gu, exp2_dn):
        self.v4file = v4file
        self.hot = list(map(int, hot_ids))
        self.cold = list(map(int, cold_ids))
        self.ncold = len(self.cold)
        self.hot_gu, self.hot_gs, self.hot_dn, self.hot_ds = hot_gu, hot_gs, hot_dn, hot_ds
        self.exp2_gu, self.exp2_dn = exp2_gu, exp2_dn       # int8 [512] 设备
        self.pin = Pinned(self.ncold * V4_EXP)
        self.eg = Pinned(self.ncold * 4)
        self.ed = Pinned(self.ncold * 4)
        self.fill_host()

    def fill_host(self):
        mm = np.memmap(self.v4file, dtype=np.uint8, mode='r')
        order = np.asarray(self.cold)
        dst = self.pin.np.reshape(self.ncold, V4_EXP)
        for i, sz in enumerate(SZ_V4):
            base = sum(SZ_V4[:i]) * N_EXPERTS
            src = np.asarray(mm[base:base + sz * N_EXPERTS]).reshape(N_EXPERTS, sz)
            dst[:, OFF_V4[i]:OFF_V4[i] + sz] = src[order]
            if i in (2, 5):   # ge / de 单独留一份连续小缓冲
                (self.eg if i == 2 else self.ed).np[:] = src[order].reshape(-1).view(np.uint8)
        del mm
        self.src_gw = self.pin.ptr + 0
        self.src_gs = self.pin.ptr + OFF_V4[1]
        self.src_dw = self.pin.ptr + OFF_V4[3]
        self.src_ds = self.pin.ptr + OFF_V4[4]

    def free_host(self):
        self.pin.free(); self.eg.free(); self.ed.free()


class Staging:
    """一块 Paiton 暂存槽（冷专家）：v4 设备暂存 + 四段码/尺度 + exp2。双缓冲就建两块。"""

    def __init__(self, ncold, dev):
        self.n = ncold
        self.v4 = torch.empty(ncold * V4_EXP, dtype=torch.uint8, device=dev)
        self.gu_codes = torch.empty(ncold, SZ[0], dtype=torch.uint8, device=dev)
        self.gu_scales = torch.empty(ncold, SZ[1], dtype=torch.uint8, device=dev)
        self.dn_codes = torch.empty(ncold, SZ[3], dtype=torch.uint8, device=dev)
        self.dn_scales = torch.empty(ncold, SZ[4], dtype=torch.uint8, device=dev)
        self.gu_exp2 = torch.empty(ncold, dtype=torch.int8, device=dev)
        self.dn_exp2 = torch.empty(ncold, dtype=torch.int8, device=dev)
        self.ge = torch.empty(ncold, dtype=torch.float32, device=dev)
        self.de = torch.empty(ncold, dtype=torch.float32, device=dev)

    def transcode(self, n, stream=None):
        import r4
        src = [self.v4.data_ptr() + OFF_V4[0], self.v4.data_ptr() + OFF_V4[1], self.ge.data_ptr(),
               self.v4.data_ptr() + OFF_V4[3], self.v4.data_ptr() + OFF_V4[4], self.de.data_ptr()]
        dst = [self.gu_codes, self.gu_scales, self.gu_exp2, self.dn_codes, self.dn_scales, self.dn_exp2]
        # 专家在 v4 暂存里是 expert-major（每专家 V4_EXP 字节连续）→ 六个段的专家步长都是 V4_EXP；
        # ge/de 走单独的小缓冲（exp2 内核顺序读 n 个 float，步长参数不参与）。
        st = [V4_EXP, V4_EXP, 4, V4_EXP, V4_EXP, 4]
        r4.transcode(src, dst, n, src_stride=st, dst_stride=list(SZ), stream=stream)


def build_expert_src(M, layer, stage, n_local=N_EXPERTS):
    """把本层 512 条 ExpertSrc 组装成 bytes：热 -> 热池行，冷 -> 暂存槽行；LUT/fmt/exp2 照 load_fnq。"""
    levels = [int(v) for v in FMT['table_gu']]
    lut = M.lut_dwords(levels)
    f = M.fmt(3, 1)
    tab = (M.ExpertSrc * n_local)()
    row_hot = {e: i for i, e in enumerate(layer.hot)}
    row_cold = {e: i for i, e in enumerate(layer.cold)}
    eg = layer.exp2_gu.cpu().numpy()
    ed = layer.exp2_dn.cpu().numpy()
    for e in range(n_local):
        if e in row_hot:
            i = row_hot[e]
            gu_c, gu_s = layer.hot_gu.data_ptr() + i * SZ[0], layer.hot_gs.data_ptr() + i * SZ[1]
            dn_c, dn_s = layer.hot_dn.data_ptr() + i * SZ[3], layer.hot_ds.data_ptr() + i * SZ[4]
        else:
            i = row_cold[e]
            gu_c, gu_s = stage.gu_codes.data_ptr() + i * SZ[0], stage.gu_scales.data_ptr() + i * SZ[1]
            dn_c, dn_s = stage.dn_codes.data_ptr() + i * SZ[3], stage.dn_scales.data_ptr() + i * SZ[4]
        for proj, cptr, sptr, e2 in (('gate_up', gu_c, gu_s, int(eg[e]) if e in row_hot else int(eg[e])),
                                     ('down', dn_c, dn_s, int(ed[e]))):
            p = getattr(tab[e], proj)
            p.codes, p.scales = cptr, sptr
            p.lut[:] = lut
            p.exp2 = e2
            p.fmt = f
    return bytes(tab)


def make_hot_pool(v4file, hot_ids, dev):
    """从 v4 文件把热专家转成 Paiton 槽（与 load_fnq 后的缓冲逐字节相同，R4-1 已证）。"""
    import r4
    n = len(hot_ids)
    if n == 0:
        z = [torch.zeros(0, pf_sz, dtype=torch.uint8, device=dev) for pf_sz in SZ[:1]] if False else None
        return (torch.zeros(0, SZ[0], dtype=torch.uint8, device=dev), torch.zeros(0, SZ[1], dtype=torch.uint8, device=dev),
                torch.zeros(0, SZ[3], dtype=torch.uint8, device=dev), torch.zeros(0, SZ[4], dtype=torch.uint8, device=dev))
    mm = np.memmap(v4file, dtype=np.uint8, mode='r')
    order = np.asarray(hot_ids, dtype=np.int64)
    host = Pinned(n * V4_EXP)
    dst = host.np.reshape(n, V4_EXP)
    for i, sz in enumerate(SZ_V4):
        base = sum(SZ_V4[:i]) * N_EXPERTS
        src = np.asarray(mm[base:base + sz * N_EXPERTS]).reshape(N_EXPERTS, sz)
        dst[:, OFF_V4[i]:OFF_V4[i] + sz] = src[order]
    del mm
    v4 = torch.from_numpy(host.np).to(dev)
    st = Staging(n, dev)
    st.v4 = v4
    st.ge = torch.from_numpy(host.np[OFF_V4[2]:OFF_V4[2] + 4 * n].view(np.float32)).to(dev).clone()
    st.de = torch.from_numpy(host.np[OFF_V4[5]:OFF_V4[5] + 4 * n].view(np.float32)).to(dev).clone()
    st.transcode(n)
    torch.cuda.synchronize()
    host.free()
    return st.gu_codes, st.gu_scales, st.dn_codes, st.dn_scales


def upload_layer(L, stage, stream=None):
    """把一层的冷专家 v4 池 H2D 到该暂存块（+ ge/de 小缓冲）。"""
    import r4 as _r4
    assert _r4.lib().r4_h2d(stage.v4.data_ptr(), L.pin.ptr, L.ncold * V4_EXP, stream) == 0
    assert _r4.lib().r4_h2d(stage.ge.data_ptr(), L.eg.ptr, L.ncold * 4, stream) == 0
    assert _r4.lib().r4_h2d(stage.de.data_ptr(), L.ed.ptr, L.ncold * 4, stream) == 0


def drop_buffers(ne):
    """把 NativeExperts 自己的 4 段码/尺度缓冲换成空张量（只借它的 partial 与 src 表）。"""
    for k in ('gu_codes', 'gu_scales', 'dn_codes', 'dn_scales'):
        setattr(ne, k, torch.empty(0, dtype=torch.uint8, device='cuda'))
    torch.cuda.empty_cache()


def make_routing(m, hot_ids, cold_ids, seed=0, top_k=TOP_K):
    """随机 top-k 路由，并保证覆盖全部冷专家（不够就重采样）。返回 ids, w。"""
    g = torch.Generator(device='cpu').manual_seed(seed)
    cold = set(int(x) for x in cold_ids)
    for attempt in range(50):
        ids = torch.argsort(torch.rand(m, N_EXPERTS, generator=g), dim=1)[:, :top_k].to(torch.int32)
        used = set(ids.reshape(-1).tolist())
        if cold <= used:
            break
    w = torch.full((m, top_k), 0.1, dtype=torch.float32)
    return ids, w, len(set(ids.reshape(-1).tolist())), (cold <= used)

def upload_range(layer, stage, i0, i1, stream=None):
    """H2D 冷专家区间 [i0,i1)（v4 expert-major 连续块 + ge/de 小缓冲）。"""
    import r4 as _r4
    n = i1 - i0
    assert _r4.lib().r4_h2d(stage.v4.data_ptr() + i0 * V4_EXP, layer.pin.ptr + i0 * V4_EXP, n * V4_EXP,
                            stream) == 0
    assert _r4.lib().r4_h2d(stage.ge.data_ptr() + i0 * 4, layer.eg.ptr + i0 * 4, n * 4, stream) == 0
    assert _r4.lib().r4_h2d(stage.de.data_ptr() + i0 * 4, layer.ed.ptr + i0 * 4, n * 4, stream) == 0


def transcode_range(stage, i0, i1, stream=None):
    """把 v4 暂存区间 [i0,i1) 转码进 Paiton 暂存槽同区间。"""
    import r4 as _r4
    n = i1 - i0
    b = stage.v4.data_ptr() + i0 * V4_EXP
    src = [b + OFF_V4[0], b + OFF_V4[1], stage.ge.data_ptr() + i0 * 4, b + OFF_V4[3],
           b + OFF_V4[4], stage.de.data_ptr() + i0 * 4]
    dst = [stage.gu_codes.data_ptr() + i0 * SZ[0], stage.gu_scales.data_ptr() + i0 * SZ[1],
           stage.gu_exp2.data_ptr() + i0, stage.dn_codes.data_ptr() + i0 * SZ[3],
           stage.dn_scales.data_ptr() + i0 * SZ[4], stage.dn_exp2.data_ptr() + i0]
    st = [V4_EXP, V4_EXP, 4, V4_EXP, V4_EXP, 4]
    _r4.transcode(src, dst, n, src_stride=st, dst_stride=list(SZ), stream=stream)


class Prefetch:
    """一层冷专家的流水：H2D（stream_h）分块，块内一转完就转码（stream_t），与 H2D 下一块重叠。

    R4-4 用法：p = Prefetch(); p.run(layer, stage, free_event, wait_stream, ready_event) 之后再等 ready_event。
    """

    def __init__(self, nchunks=4):
        self.n = nchunks
        self.sh = torch.cuda.Stream()
        self.st = torch.cuda.Stream()
        self.ev_h = [torch.cuda.Event() for _ in range(nchunks)]
        self.start = torch.cuda.Event(enable_timing=True)
        self.end = torch.cuda.Event(enable_timing=True)
        self.ready = torch.cuda.Event()

    def run(self, layer, stage, free_event=None):
        n = layer.ncold
        step = (n + self.n - 1) // self.n
        rng = [(i, min(n, i + step)) for i in range(0, n, step)]
        if free_event is not None:
            self.sh.wait_event(free_event)
        self.start.record(self.sh)
        with torch.cuda.stream(self.sh):
            for c, (i0, i1) in enumerate(rng):
                upload_range(layer, stage, i0, i1, stream=self.sh.cuda_stream)
                self.ev_h[c].record(self.sh)
        with torch.cuda.stream(self.st):
            for c, (i0, i1) in enumerate(rng):
                self.st.wait_event(self.ev_h[c])
                transcode_range(stage, i0, i1, stream=self.st.cuda_stream)
            self.end.record(self.st)
            self.ready.record(self.st)
        return self.ready

    def ms(self):
        return self.start.elapsed_time(self.end)
