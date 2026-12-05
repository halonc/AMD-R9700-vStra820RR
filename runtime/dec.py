"""R4-3 解码路径（可复用模块）：热专家 Paiton 槽 + Paiton 解码内核 + A2 邮箱 CPU 冷专家。

每层每步（T = 行数，≤ 24）：
    gcpu_post(l, x, ids, wts, T)        # GPU kernel：数冷分配、发布 ids/wts/x 到本层邮箱
    act_quant → plan → layer            # Paiton 解码内核：只算热专家（loc_map 冷 = -1），写 fp32 partial
    gcpu_wait_add(l, y, T)              # GPU kernel：自旋等 CPU 的 ycold、y += ycold（UVA，无 H2D）
三段都是 kernel-only，可整段被 CUDA graph 捕获。
"""
import ctypes as C
import os
import numpy as np
import torch

import pf
import r4

FMT = dict(pf.FMT, amode=1)      # 导出声明的服务口径：expert_amode = 1（fp8 每 token 一个尺度 + AROW）
from paiton_vllm_plugin.flashnext import moe_native as MN

H, I, NE, TOPK = 2560, 640, 512, 10
MAXT = 24
M, g = MN.grouped()
DEV = torch.device('cuda')


def _lib_gcpu(path=None):
    path = path or os.environ.get('GCPU_LIB', '/opt/vstra/r4/libgcpu.so')
    if not hasattr(_lib_gcpu, 'L'):
        L = C.CDLL(path)
        V, i32 = C.c_void_p, C.c_int
        L.exec_init.argtypes = [i32, i32, i32]
        L.exec_gcpu.argtypes = [i32]
        L.exec_set_layer.argtypes = [i32] + [V] * 6 + [V, C.POINTER(C.c_int)] + [V] * 6 + \
            [C.POINTER(C.c_int), i32]
        L.gcpu_post.argtypes = [i32, V, V, V, i32, V]
        L.gcpu_wait_add.argtypes = [i32, V, i32, V]
        L.gcpu_set_expert.argtypes = [i32, i32, i32]
        for f in ('exec_init', 'exec_gcpu', 'exec_set_layer', 'gcpu_post', 'gcpu_wait_add',
                  'gcpu_set_expert'):
            getattr(L, f).restype = i32
        _lib_gcpu.L = L
    return _lib_gcpu.L


class Pinned:
    """主机 pinned（libr4 的 hipHostMalloc portable；失败退 torch pinned）。"""
    def __init__(self, nbytes):
        L = r4.lib()
        L.r4_pin_alloc.restype = C.c_void_p
        L.r4_pin_alloc.argtypes = [C.c_long]
        self.n = int(nbytes)
        p = L.r4_pin_alloc(self.n)
        if p:
            self.ptr = C.c_void_p(p)
            self.t = None
            self.np = np.frombuffer((C.c_uint8 * self.n).from_address(p), dtype=np.uint8)
        else:
            self.t = torch.empty(self.n, dtype=torch.uint8, pin_memory=True)
            self.ptr = C.c_void_p(self.t.data_ptr())
            self.np = self.t.numpy()


class LayerDec:
    """一层：Paiton 热池 + ExpertSrc 表 + loc_map + 主机冷池（v4，A2 用六段） + 解码缓冲。"""

    def __init__(self, slot, v4file, hot, cold, spare=1, maxT=MAXT):
        self.l = slot
        self.v4file = v4file
        self.hot = list(map(int, hot))
        self.cold = list(map(int, cold))
        self.maxT = maxT
        self.nhot = len(self.hot)
        self.ncold = len(self.cold)
        self.nslots = self.nhot + spare
        self.fmt_gu = M.fmt(3, 1)
        self.G = _lib_gcpu()
        self.w_scaled = torch.empty(maxT * TOPK, dtype=torch.float32, device=DEV)
        # ---- 热池（Paiton 槽；末尾 spare 个空槽给换入）
        hg, hgs, hd, hds = pf.make_hot_pool(v4file, self.hot, DEV)
        def grow(t, n):
            if n <= 0:
                return t
            return torch.cat([t, torch.zeros(n, t.shape[1], dtype=t.dtype, device=t.device)], 0)
        self.gu_codes, self.gu_scales = grow(hg, spare), grow(hgs, spare)
        self.dn_codes, self.dn_scales = grow(hd, spare), grow(hds, spare)
        self.exp2_gu = torch.zeros(self.nslots, dtype=torch.int8, device=DEV)
        self.exp2_dn = torch.zeros(self.nslots, dtype=torch.int8, device=DEV)
        idx_hot = torch.tensor(self.hot, device=DEV, dtype=torch.long)
        self.exp2_gu[:self.nhot] = self._exp2('gu')[idx_hot]
        self.exp2_dn[:self.nhot] = self._exp2('dn')[idx_hot]
        # ---- 主机冷池：一块 packed pinned 内存（六段依次排开，A2 的 exec_set_layer 按"整块"注册）
        self.hp_block = Pinned(max(self.ncold * pf.V4_EXP, 1))
        self.hp = {}
        off = 0
        for k, sz in zip(('gw', 'gs', 'ge', 'dw', 'ds', 'de'), pf.SZ_V4):
            n = self.ncold * sz
            self.hp[k] = {'ptr': C.c_void_p(self.hp_block.ptr.value + off),
                          'np': self.hp_block.np[off:off + n].reshape(self.ncold, sz)}
            off += n
        self._fill_host()
        # ---- ExpertSrc 表：热 -> 热池行（按 hot 排名），冷 -> 行 0（loc_map=-1 时不会被用）
        self.src = torch.zeros(NE * 128, dtype=torch.uint8, device=DEV)
        self._rebuild_src()
        # ---- loc_map：热 = 自身 global id（保持与 512 全驻留相同的 slot 顺序 → hit=1 逐位一致）
        lm = np.full(NE, -1, dtype=np.int32)
        lm[np.asarray(self.hot, dtype=np.int64)] = np.asarray(self.hot, dtype=np.int32)
        self.loc_map_np = lm
        self.loc_map = torch.from_numpy(lm).to(DEV)
        # ---- A2 侧表
        self.slot_h = np.full(NE, -1, dtype=np.int32)
        self.slot_h[np.asarray(self.hot, dtype=np.int64)] = np.asarray(self.hot, dtype=np.int32)
        self.hidx = np.full(NE, -1, dtype=np.int32)
        self.hidx[np.asarray(self.cold, dtype=np.int64)] = np.arange(self.ncold, dtype=np.int32)
        self.slot_d = torch.from_numpy(self.slot_h).to(DEV)
        self._set_layer()
        # ---- 解码缓冲（全部预分配，便于图捕获）
        dev = DEV
        self.a = torch.empty(maxT * H, dtype=torch.uint8, device=dev)
        self.sa = torch.empty(maxT, dtype=torch.float32, device=dev)      # amode=1：每 token 一个尺度
        pw = int(g.plan_words(maxT, TOPK, NE))
        self.plan = torch.zeros(max(pw, 64), dtype=torch.int32, device=dev)
        self.x2 = torch.empty(maxT * TOPK * I, dtype=torch.uint8, device=dev)
        self.s2 = torch.empty(maxT * TOPK * (I // 128), dtype=torch.float32, device=dev)
        contract = g.manifest.get('contract', '')
        self.y_dtype = torch.float32 if contract.endswith('-v1') else torch.bfloat16
        self.y = torch.empty(maxT * TOPK * H, dtype=self.y_dtype, device=dev)
        self.cnt = torch.zeros(max(int(g.counter_bytes(64, H)), 4) // 4, dtype=torch.int32, device=dev)
        self.sync = torch.zeros(max(g.layer_sync_bytes(64, TOPK, NE), 4) // 4, dtype=torch.int32,
                                device=dev)

    # ---------------------------------------------------------------- 数据
    def _exp2(self, which):
        import json
        li = int(self.v4file.split('_L')[-1].split('.')[0])
        from safetensors import safe_open
        f = safe_open(f'/models/ck/layers/L{li:02d}.safetensors', 'pt')
        pre = f'model.language_model.layers.{li}.mlp.experts.'
        return f.get_tensor(pre + f'{which}_exp2').to(DEV).view(torch.int8)

    def _fill_host(self):
        mm = np.memmap(self.v4file, dtype=np.uint8, mode='r')
        if self.ncold == 0:
            del mm
            return
        order = np.asarray(self.cold, dtype=np.int64)
        for i, (k, sz) in enumerate(zip(('gw', 'gs', 'ge', 'dw', 'ds', 'de'), pf.SZ_V4)):
            base = sum(pf.SZ_V4[:i]) * NE
            src = np.asarray(mm[base:base + sz * NE]).reshape(NE, sz)[order]
            self.hp[k]['np'][:] = src
        del mm

    def _rebuild_src(self):
        lut = M.lut_dwords([int(v) for v in pf.FMT['table_gu']])
        f = self.fmt_gu
        tab = (M.ExpertSrc * NE)()
        row = {e: i for i, e in enumerate(self.hot)}
        gu0, gs0 = self.gu_codes.data_ptr(), self.gu_scales.data_ptr()
        dn0, ds0 = self.dn_codes.data_ptr(), self.dn_scales.data_ptr()
        ez = self.exp2_gu.cpu().numpy(), self.exp2_dn.cpu().numpy()
        for e in range(NE):
            i = row.get(e, 0)
            for proj, cptr, sptr, e2 in (('gate_up', gu0 + i * pf.SZ[0], gs0 + i * pf.SZ[1], int(ez[0][i])),
                                         ('down', dn0 + i * pf.SZ[3], ds0 + i * pf.SZ[4], int(ez[1][i]))):
                p = getattr(tab[e], proj)
                p.codes, p.scales = cptr, sptr
                p.lut[:] = lut
                p.exp2 = e2
                p.fmt = f
        self.src.copy_(torch.frombuffer(bytearray(bytes(tab)), dtype=torch.uint8).to(DEV))

    def _set_layer(self):
        L = self.G
        hp = self.hp
        r = L.exec_set_layer(self.l,
                             None, None, None, None, None, None,
                             C.c_void_p(self.slot_d.data_ptr()),
                             self.slot_h.ctypes.data_as(C.POINTER(C.c_int)),
                             hp['gw']['ptr'], hp['gs']['ptr'], hp['ge']['ptr'],
                             hp['dw']['ptr'], hp['ds']['ptr'], hp['de']['ptr'],
                             self.hidx.ctypes.data_as(C.POINTER(C.c_int)), self.ncold)
        if r:
            raise RuntimeError(f'exec_set_layer({self.l}) = {r}')

    def set_expert_hot(self, e, row):
        """换入后：ExpertSrc 第 e 条指向 row、loc_map[e]=e、A2 的 slot_h/hidx 同步。"""
        e = int(e)
        hotrow = {x: i for i, x in enumerate(self.hot)}
        hotrow[e] = row
        lut = M.lut_dwords([int(v) for v in pf.FMT['table_gu']])
        tab = (M.ExpertSrc * 1)()
        for proj, base, st in (('gate_up', self.gu_codes.data_ptr(), pf.SZ[0]),
                               ('down', self.dn_codes.data_ptr(), pf.SZ[3])):
            p = getattr(tab[0], proj)
            p.codes = base + row * st
            p.scales = (self.gu_scales.data_ptr() + row * pf.SZ[1]) if proj == 'gate_up' else \
                (self.dn_scales.data_ptr() + row * pf.SZ[4])
            p.lut[:] = lut
            p.exp2 = int(self.exp2_gu.cpu().numpy()[row] if proj == 'gate_up' else self.exp2_dn.cpu().numpy()[row])
            p.fmt = self.fmt_gu
        self.src[e * 128:(e + 1) * 128] = torch.frombuffer(bytearray(bytes(tab)), dtype=torch.uint8).to(DEV)
        self.loc_map[e] = e
        self.loc_map_np[e] = e
        self.slot_h[e] = e
        self.hidx[e] = -1
        r = self.G.gcpu_set_expert(self.l, e, 1)
        if r:
            raise RuntimeError(f'gcpu_set_expert({self.l},{e}) = {r}')

    # ---------------------------------------------------------------- 一步
    def paiton(self, x, ids, wts, T, out, stream):
        st = stream or 0
        g.act_quant_ex(x.data_ptr(), T, H, self.a.data_ptr(), self.sa.data_ptr(), 1, st)
        g.plan(ids.data_ptr(), self.loc_map.data_ptr(), NE, T, TOPK, NE, self.plan.data_ptr(),
               out.data_ptr(), H, st)
        g.layer(self.fmt_gu | M.AROW, self.plan.data_ptr(), self.src.data_ptr(), 0, NE, self.a.data_ptr(),
                self.sa.data_ptr(), self.x2.data_ptr(), self.s2.data_ptr(), wts.data_ptr(),
                self.y.data_ptr(), self.cnt.data_ptr(), out.data_ptr(), self.sync.data_ptr(),
                T, TOPK, NE, H, I, st)

    def step_cold_only(self, x, ids, wts, T, out, stream=0):
        """只走 A2 邮箱（post + wait_add），不跑 Paiton 热专家内核 —— 用于拆时间。"""
        out.zero_()
        r = self.G.gcpu_post(self.l, C.c_void_p(x.data_ptr()), C.c_void_p(ids.data_ptr()),
                             C.c_void_p(wts.data_ptr()), T, C.c_void_p(stream) if stream else None)
        if r:
            raise RuntimeError(f'gcpu_post = {r}')
        r = self.G.gcpu_wait_add(self.l, C.c_void_p(out.data_ptr()), T,
                                 C.c_void_p(stream) if stream else None)
        if r:
            raise RuntimeError(f'gcpu_wait_add = {r}')
        return out

    def step(self, x, ids, wts, T, out, stream=0, post=True, wait=True, cold_scale=None):
        out.zero_()          # 只让 Paiton 内核写它覆盖到的行；没热专家的行保持 0
        s = cold_scale if cold_scale is not None else float(os.environ.get('COLD_SCALE', '1'))
        if post:
            if s != 1.0:     # 冷侧权重口径修正（诊断用：COLD_SCALE）
                self.w_scaled[:T * TOPK] = (wts * s).reshape(-1)
                wp = self.w_scaled[:T * TOPK].view(T, TOPK)
            else:
                wp = wts
            r = self.G.gcpu_post(self.l, C.c_void_p(x.data_ptr()), C.c_void_p(ids.data_ptr()),
                                 C.c_void_p(wp.data_ptr()), T, C.c_void_p(stream) if stream else None)
            if r:
                raise RuntimeError(f'gcpu_post = {r}')
        self.paiton(x, ids, wts, T, out, stream)
        if wait:
            r = self.G.gcpu_wait_add(self.l, C.c_void_p(out.data_ptr()), T,
                                     C.c_void_p(stream) if stream else None)
            if r:
                raise RuntimeError(f'gcpu_wait_add = {r}')
        return out


def routing(T, hot, cold, hit, seed=0, topk=TOPK):
    """按命中率生成**每行互不相同**的随机路由（真实 top-k 也是不同的专家）。

    hit = 每行 10 个里来自热专家的个数 / 10（四舍五入），其余从冷专家里不重复地取。
    """
    rng = np.random.default_rng(seed)
    hot = np.asarray(hot)
    cold = np.asarray(cold)
    kh = int(round(hit * topk))
    kh = max(0, min(topk, kh))
    ids = np.empty((T, topk), dtype=np.int32)
    for t in range(T):
        if kh:
            ids[t, :kh] = rng.choice(hot, size=kh, replace=False)
        if kh < topk:
            ids[t, kh:] = rng.choice(cold, size=topk - kh, replace=False)
        rng.shuffle(ids[t])
    w = rng.random((T, topk)).astype(np.float32) + 0.1
    w /= w.sum(1, keepdims=True)
    return (torch.from_numpy(ids).to(DEV), torch.from_numpy(w).to(DEV))
