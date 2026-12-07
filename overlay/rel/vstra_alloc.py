#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""vstra_alloc —— R15 统一分配器（设计 §3.5–3.6，实施计划 I2）。

计划内的注册内存（冷池每层、转码缓冲、C3 平板块、视觉塔主机副本）全部经这里分配：
    mmap（精确字节）→ mbind(MPOL_BIND, 计划节点) → 触碰全部页 → mbind(MPOL_PREFERRED) → 核对落点
    →（偏差时 MPOL_MF_MOVE 纠正一次）→ [H2] mlock → 交给使用方，由使用方 register（hipHostRegister）。
单节点（plan.place 为空）：不调用任何 NUMA 系统调用（mbind / move_pages 计数恒 0），只 mmap + 触碰 + mlock。

只依赖标准库 + ctypes（x86_64 系统调用号）。注册函数由使用方注入，自测/仿真用空操作。
每个进程只允许一个 Arena 真正分配：用 /dev/shm/vstra_arena.lock 的 flock 抢占（防止 API 进程、
编译子进程各分一份冷池）。

日志行（判定器读）：
    VSTRA ALLOC <kind> blocks=N bytes=… node=… touch_ms=… lock=是/否
    VSTRA PLACE check <kind> node<n> 计划 X 实际 Y OK|!!!偏差
    VSTRA PLACE single-node：不设内存策略
"""

import ctypes
import fcntl
import json
import os
import sys
import threading
import time

GiB = 2 ** 30
MiB = 2 ** 20
PAGE = os.sysconf('SC_PAGE_SIZE') if hasattr(os, 'sysconf') else 4096
SLAB_BLOCK = 512 * MiB


def floor_half_gib(n):
    """向下取到 0.5 GiB 的整数倍。"""
    return max(0, int(n) // SLAB_BLOCK * SLAB_BLOCK)


def mem_available(path='/proc/meminfo'):
    try:
        with open(path) as f:
            for ln in f:
                if ln.startswith('MemAvailable:'):
                    return int(ln.split()[1]) * 1024
    except OSError:
        pass
    return 0


def node_reclaimable(node, root='/'):
    """节点可回收量 = MemFree + FilePages − Shmem + SReclaimable（与守护同口径）。"""
    if node is None:
        return None
    p = os.path.join(root, 'sys/devices/system/node/node%d/meminfo' % int(node))
    try:
        with open(p) as f:
            lines = f.read().splitlines()
    except OSError:
        return None
    k = {}
    for ln in lines:
        q = ln.split()
        if len(q) >= 4 and q[0] == 'Node':
            k[q[2].rstrip(':')] = int(q[3]) * 1024
    return max(0, k.get('MemFree', 0) + k.get('FilePages', 0) - k.get('Shmem', 0)
               + k.get('SReclaimable', 0))


def late_slab_target(plan, rec=None, avail=None):
    """服务健康后的平板目标 S'（字节）。

    S' = min(计划 S, floor_0.5GiB(服务节点可回收量 − 计划给服务节点的 margin − 平板外 0.5))
    且不超过全局 MemAvailable − F_plan。
    返回 (S', info)；info 供 VSTRA DEGRADE 行写 from/to/short。
    """
    c3 = (plan.get('items') or {}).get('c3') or {}
    S = int(c3.get('bytes') or 0)
    if c3.get('mode') != 'host' or S <= 0:
        return 0, {'why': 'plan-off', 'S': S}
    pl = plan.get('place') or {}
    extra = int(c3.get('extra') or 0)
    Fp = int((plan.get('F') or {}).get('plan') or 0)
    svc = pl.get('service')
    rec0 = rec
    if rec0 is None and svc is not None:
        rec0 = node_reclaimable(int(svc))
    av = mem_available() if avail is None else int(avail)
    margin = int((pl.get('margin') or {}).get(str(svc), 0)) if svc is not None else 0
    caps = [max(0, av - Fp)]
    if rec0 is not None:
        caps.append(max(0, rec0 - margin - extra))
    cap = min(caps)
    t = floor_half_gib(min(S, cap))
    return t, {'S': S, 'cap': cap, 'rec': rec0, 'avail': av, 'margin': margin,
               'extra': extra, 'F_plan': Fp, 'svc': svc}

# x86_64
SYS_mbind = 237
SYS_set_mempolicy = 238
SYS_move_pages = 279
MPOL_DEFAULT, MPOL_PREFERRED, MPOL_BIND, MPOL_LOCAL = 0, 1, 2, 4
MPOL_MF_MOVE = 1 << 1
PROT_NONE, PROT_RW = 0, 3
MAP_SHARED, MAP_PRIVATE, MAP_FIXED, MAP_ANON, MAP_NORESERVE = 0x01, 0x02, 0x10, 0x20, 0x4000
MADV_DONTFORK = 10

_libc = ctypes.CDLL(None, use_errno=True)
_libc.mmap.restype = ctypes.c_void_p
_libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
_libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
_libc.mlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_libc.munlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_libc.syscall.restype = ctypes.c_long
MAP_FAILED = ctypes.c_void_p(-1).value

CALLS = {'mbind': 0, 'move_pages': 0, 'set_mempolicy': 0}


def _log(msg):
    print('[vstra] %s' % msg, file=sys.stderr, flush=True)


def _mask(node):
    m = (ctypes.c_ulong * 16)()
    m[int(node) // 64] |= 1 << (int(node) % 64)
    return m


def mbind(addr, n, mode, node=None, flags=0):
    CALLS['mbind'] += 1
    if node is None:
        rc = _libc.syscall(SYS_mbind, ctypes.c_void_p(addr), ctypes.c_ulong(n), mode, None, ctypes.c_ulong(0), flags)
    else:
        m = _mask(node)
        rc = _libc.syscall(SYS_mbind, ctypes.c_void_p(addr), ctypes.c_ulong(n), mode, m,
                           ctypes.c_ulong(16 * 64), ctypes.c_uint(flags))
    return rc == 0, ctypes.get_errno()


def set_mempolicy(mode, node=None):
    CALLS['set_mempolicy'] += 1
    if node is None:
        rc = _libc.syscall(SYS_set_mempolicy, mode, None, ctypes.c_ulong(0))
    else:
        rc = _libc.syscall(SYS_set_mempolicy, mode, _mask(node), ctypes.c_ulong(16 * 64))
    return rc == 0, ctypes.get_errno()


def page_nodes(addr, n, stride_pages=None):
    """move_pages(查询模式) 抽样：返回 {node: 字节估计}（未分配页记 -1）。"""
    npages = max(1, n // PAGE)
    if stride_pages is None:
        stride_pages = max(1, npages // 8192)
    idx = list(range(0, npages, stride_pages))
    cnt = len(idx)
    pages = (ctypes.c_void_p * cnt)(*[addr + i * PAGE for i in idx])
    status = (ctypes.c_int * cnt)()
    CALLS['move_pages'] += 1
    rc = _libc.syscall(SYS_move_pages, 0, ctypes.c_ulong(cnt), pages, None, status, 0)
    out = {}
    if rc != 0:
        return {'err': ctypes.get_errno()}
    per = float(n) / cnt
    for s in status:
        k = int(s) if s >= 0 else -1
        out[k] = out.get(k, 0.0) + per
    return out


class Block(object):
    """一块计划内的主机内存。ptr/nbytes 精确；node = 计划节点（单节点为 None）。"""

    def __init__(self, kind, idx, ptr, nbytes, node, shared):
        self.kind, self.idx, self.ptr, self.nbytes = kind, idx, int(ptr), int(nbytes)
        self.node, self.shared = node, shared
        self.locked = False
        self.registered = False
        self.unregister = None
        self.actual = None          # {node: bytes}
        self.freed = False
        self.reserved = False       # G-fix：释放后虚拟地址仍保留（PROT_NONE），可原地补回

    def data_ptr(self):
        return self.ptr

    def register(self, fn, unfn=None):
        """fn(ptr, nbytes) -> bool。失败返回 False（调用方退回原分配并打 !!!）。"""
        ok = bool(fn(self.ptr, self.nbytes))
        self.registered = ok
        self.unregister = unfn if ok else None
        return ok

    def free(self, keep_va=False):
        """释放物理内存。keep_va=True（G-fix，平板用）：改映射成 PROT_NONE 占住虚拟地址，之后可在原地址补回；
        改映射失败就退回 munmap（不保留）。"""
        if self.freed:
            return 0
        if self.registered and self.unregister:
            try:
                self.unregister(self.ptr)
            except Exception as e:                       # noqa: BLE001
                _log('!!! VSTRA ALLOC unregister %s[%s] 异常 %r' % (self.kind, self.idx, e))
        self.registered = False
        if self.locked:
            _libc.munlock(ctypes.c_void_p(self.ptr), ctypes.c_size_t(self.nbytes))
            self.locked = False
        kept = False
        if keep_va:
            p = _libc.mmap(ctypes.c_void_p(self.ptr), ctypes.c_size_t(self.nbytes), PROT_NONE,
                           MAP_PRIVATE | MAP_ANON | MAP_NORESERVE | MAP_FIXED, -1, 0)
            kept = bool(p) and p != MAP_FAILED and int(p) == self.ptr
        if not kept:
            _libc.munmap(ctypes.c_void_p(self.ptr), ctypes.c_size_t(self.nbytes))
        self.reserved = kept
        self.freed = True
        return self.nbytes


class Arena(object):
    """按计划一次性分配全部注册内存。"""

    def __init__(self, plan, lock_path='/dev/shm/vstra_arena.lock', log=_log, threads=None):
        self.plan = plan
        self.log = log
        self.place = plan.get('place')
        self.single = self.place is None
        self.lockmode = plan.get('lock') == 'H2'
        self.bind_touch = bool((self.place or {}).get('bind_touch', True))
        self.blocks = {}            # kind -> [Block]
        self.taken = set()
        self.lock_path = lock_path
        self._lockfd = None
        self.threads = threads or min(8, max(1, (os.cpu_count() or 2) // 2))
        self.stats = {}
        self.mu = threading.Lock()

    # ------------------------------------------------------------ 抢占
    def claim(self):
        """同一容器里只让一个进程分配。返回 True = 本进程负责。"""
        if not self.lock_path:
            return True
        try:
            fd = os.open(self.lock_path, os.O_RDWR | os.O_CREAT, 0o600)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return False
        os.ftruncate(fd, 0)
        os.write(fd, str(os.getpid()).encode())
        self._lockfd = fd
        return True

    # ------------------------------------------------------------ 单块
    def _mmap(self, n, shared, at=None):
        flags = (MAP_SHARED if shared else MAP_PRIVATE) | MAP_ANON
        if at is not None:
            flags |= MAP_FIXED
        p = _libc.mmap(ctypes.c_void_p(at) if at else None, n, PROT_RW, flags, -1, 0)
        if not p or p == MAP_FAILED:
            raise OSError(ctypes.get_errno(), 'mmap %d' % n)
        if shared:
            _libc.madvise(ctypes.c_void_p(p), ctypes.c_size_t(n), MADV_DONTFORK)
        return p

    def _one(self, kind, idx, n, node, shared, at=None):
        n = ((int(n) + PAGE - 1) // PAGE) * PAGE
        p = self._mmap(n, shared, at)
        b = Block(kind, idx, p, n, None if self.single else node, shared)
        t0 = time.perf_counter()
        if not self.single and node is not None:
            ok, err = mbind(p, n, MPOL_BIND if self.bind_touch else MPOL_PREFERRED, node)
            if not ok:
                self.log('!!! VSTRA ALLOC mbind %s[%s] node%s errno=%d → 不绑' % (kind, idx, node, err))
        ctypes.memset(ctypes.c_void_p(p), 0, n)          # 触碰全部页（读权重前落地）
        if not self.single and node is not None and self.bind_touch:
            ok, err = mbind(p, n, MPOL_PREFERRED, node)  # 触碰完改回软绑定：换回时不被钉死
            if not ok:
                self.log('!!! VSTRA ALLOC mbind→PREFERRED %s[%s] errno=%d' % (kind, idx, err))
        if self.lockmode:
            if _libc.mlock(ctypes.c_void_p(p), ctypes.c_size_t(n)) == 0:
                b.locked = True
            else:
                with self.mu:
                    self.stats['mlock_fail'] = self.stats.get('mlock_fail', 0) + 1
                    first = self.stats['mlock_fail'] == 1
                if first:
                    self.log('!!! VSTRA ALLOC mlock 失败 errno=%d（计划是 H2）→ 这块不锁页' % ctypes.get_errno())
        b.touch_ms = (time.perf_counter() - t0) * 1000.0
        return b

    # ------------------------------------------------------------ 计划 → 块清单
    def manifest(self, include_slab=True):
        """[(kind, idx, nbytes, node, shared)]：冷池逐层（计算节点在前）、转码、平板块、识图塔。

        include_slab=False：起服务阶段的统一预留在**不含平板**（平板等服务健康后迟分配）；
        计划文件不变（仍记录计划 S）。"""
        p = self.plan
        out = []
        lb = int(p['pool']['layer_bytes'])
        lays = p['pool'].get('layers')
        if lays:
            comp = str(self.place['compute'])
            order = [comp] + sorted([n for n in lays if n != comp], key=lambda n: -lays[n])
            nodes = []
            for n in order:
                nodes += [int(n)] * int(lays[n])
        else:
            nodes = [None] * 48
        for i, nd in enumerate(nodes):
            out.append(('pool', i, lb, nd, False))
        xn = p['xcode'].get('node')
        bufs = int(p['xcode'].get('bufs', 2))          # 按计划字节分配：每块向上取整，不向下丢字节
        xb = (int(p['xcode']['bytes']) + bufs - 1) // bufs
        for i in range(bufs):
            out.append(('xcode', i, xb, xn, False))
        g = (self.place or {}).get('g', {})
        c3 = p['items']['c3']
        if include_slab and c3.get('mode') == 'host':
            per = g.get('c3_slab') or {None: c3['bytes']}
            i = 0
            for n, b in sorted(per.items(), key=lambda kv: (kv[0] is None, str(kv[0]))):
                for _ in range(int(b) // SLAB_BLOCK):
                    out.append(('slab', i, SLAB_BLOCK, None if n is None else int(n), True))
                    i += 1
        vis = p['items']['vision']
        if vis.get('mode') == 'host':
            per = g.get('vision') or {None: vis['bytes']}
            n = list(per.keys())[0]
            out.append(('vision', 0, int(0.84 * GiB), None if n is None else int(n), False))
        return out

    def reserve_all(self, scale=1.0, kinds=None, include_slab=True):
        """分配全部块（scale<1 只用于仿真缩小）。按 kind 打 ALLOC 行。

        include_slab=False：R15 起服务阶段不分配平板（迟分配），冷池/转码/识图塔照旧先占位。"""
        man = [m for m in self.manifest(include_slab=include_slab)
               if kinds is None or m[0] in kinds]
        t0 = time.perf_counter()
        # 平板：先占一段连续虚拟地址，块用 MAP_FIXED 放进去（r8 的平板视图要连续；每块独立注册/释放）
        slab = [m for m in man if m[0] == 'slab']
        base = None
        if slab:
            tot = sum(((int(m[2] * scale) + PAGE - 1) // PAGE) * PAGE for m in slab)
            base = _libc.mmap(None, tot, PROT_NONE, MAP_PRIVATE | MAP_ANON | MAP_NORESERVE, -1, 0)
            if not base or base == MAP_FAILED:
                raise OSError(ctypes.get_errno(), 'slab VA reserve')
            self.slab_base, self.slab_va = base, tot
        jobs = []
        off = 0
        for kind, idx, n, node, shared in man:
            nb = max(PAGE, ((int(n * scale) + PAGE - 1) // PAGE) * PAGE)   # 向上取整到页
            at = None
            if kind == 'slab':
                at = base + off
                off += nb
            jobs.append((kind, idx, nb, node, shared, at))
        res = [None] * len(jobs)
        err = []
        lock = threading.Lock()
        it = iter(range(len(jobs)))

        def work():
            while True:
                with lock:
                    try:
                        i = next(it)
                    except StopIteration:
                        return
                try:
                    res[i] = self._one(*jobs[i])
                except Exception as e:                   # noqa: BLE001
                    err.append((jobs[i][:2], repr(e)))
        ths = [threading.Thread(target=work, daemon=True) for _ in range(self.threads)]
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        if err:
            for b in res:
                if b is not None:
                    b.free()
            raise RuntimeError('VSTRA ALLOC 失败 %s' % err[:3])
        for b in res:
            self.blocks.setdefault(b.kind, []).append(b)
        dt = time.perf_counter() - t0
        for kind, bl in self.blocks.items():
            nodes = sorted(set('-' if b.node is None else str(b.node) for b in bl))
            self.log('VSTRA ALLOC %s blocks=%d bytes=%d (%.2f GiB) node=%s touch_ms=%.0f lock=%s'
                     % (kind, len(bl), sum(b.nbytes for b in bl), sum(b.nbytes for b in bl) / GiB,
                        ','.join(nodes), sum(b.touch_ms for b in bl), '是' if all(b.locked for b in bl) else '否'))
        self.stats['reserve_s'] = dt
        if self.single:
            self.log('VSTRA PLACE single-node：不设内存策略')
        return dt

    # ------------------------------------------------------------ 迟分配（服务健康后）
    def slab_alloc_late(self, nbytes, node=None):
        """服务健康后按 S' 分配平板：0.5 GiB 块、连续虚拟地址、BIND 触碰后改 PREFERRED、mlock。

        与开机预留的唯一区别是时机和大小（S' ≤ 计划 S），日志行带 late=1。返回实际字节。"""
        nblk = int(nbytes) // SLAB_BLOCK
        if nblk <= 0:
            return 0
        tot = nblk * SLAB_BLOCK
        base = _libc.mmap(None, tot, PROT_NONE, MAP_PRIVATE | MAP_ANON | MAP_NORESERVE, -1, 0)
        if not base or base == MAP_FAILED:
            raise OSError(ctypes.get_errno(), 'late slab VA reserve')
        made = []
        t0 = time.perf_counter()
        try:
            for i in range(nblk):
                made.append(self._one('slab', i, SLAB_BLOCK, node, True,
                                      at=base + i * SLAB_BLOCK))
        except Exception:
            for b in made:
                b.free()
            _libc.munmap(ctypes.c_void_p(base), ctypes.c_size_t(tot))
            raise
        with self.mu:
            self.blocks.setdefault('slab', []).extend(made)
        self.slab_base, self.slab_va = base, tot
        dt = time.perf_counter() - t0
        nodes = sorted(set('-' if b.node is None else str(b.node) for b in made))
        self.log('VSTRA ALLOC slab blocks=%d bytes=%d (%.2f GiB) node=%s touch_ms=%.0f lock=%s late=1'
                 % (len(made), sum(b.nbytes for b in made), sum(b.nbytes for b in made) / GiB,
                    ','.join(nodes), sum(b.touch_ms for b in made),
                    '是' if all(b.locked for b in made) else '否'))
        return tot

    def check_slab_late(self):
        """核对迟分配平板的落点，行带 late=1。返回 [(node, plan_b, actual_b, ok)]。"""
        bl = [b for b in self.blocks.get('slab', []) if not b.freed]
        if self.single:
            self.log('VSTRA PLACE single-node：不设内存策略 late=1')
            return []
        want, got = {}, {}
        for b in bl:
            if b.node is None:
                continue
            want[b.node] = want.get(b.node, 0) + b.nbytes
            a = page_nodes(b.ptr, b.nbytes)
            if 'err' in a:
                self.log('!!! VSTRA PLACE move_pages errno=%d' % a['err'])
                continue
            main = a.get(b.node, 0.0)
            if main < 0.9 * b.nbytes and not b.registered:
                mbind(b.ptr, b.nbytes, MPOL_BIND, b.node, MPOL_MF_MOVE)
                mbind(b.ptr, b.nbytes, MPOL_PREFERRED, b.node)
                a = page_nodes(b.ptr, b.nbytes)
            b.actual = a
            for n, v in a.items():
                got[n] = got.get(n, 0.0) + v
        out = []
        for n in sorted(want):
            ok = abs(got.get(n, 0.0) - want[n]) < 0.9 * SLAB_BLOCK
            out.append((n, want[n], got.get(n, 0.0), ok))
            self.log('VSTRA PLACE check slab node%d 计划 %.2f 实际 %.2f %s late=1'
                     % (n, want[n] / GiB, got.get(n, 0.0) / GiB, 'OK' if ok else '!!!偏差'))
        return out

    # ------------------------------------------------------------ 核对
    def check(self, fix=True, tol_layers=1.0):
        """核对每类块的落点（只在多节点时）。返回 [(kind, node, plan_b, actual_b, ok)]。"""
        if self.single:
            return []
        out = []
        lb = float(self.plan['pool']['layer_bytes'])
        for kind, bl in sorted(self.blocks.items()):
            want, got = {}, {}
            for b in bl:
                if b.freed or b.node is None:
                    continue
                want[b.node] = want.get(b.node, 0) + b.nbytes
                a = page_nodes(b.ptr, b.nbytes)
                if 'err' in a:
                    self.log('!!! VSTRA PLACE move_pages errno=%d' % a['err'])
                    continue
                main = a.get(b.node, 0.0)
                if fix and main < 0.9 * b.nbytes and not b.registered:
                    ok, _e = mbind(b.ptr, b.nbytes, MPOL_BIND, b.node, MPOL_MF_MOVE)
                    mbind(b.ptr, b.nbytes, MPOL_PREFERRED, b.node)
                    a2 = page_nodes(b.ptr, b.nbytes)
                    self.log('VSTRA PLACE fix %s[%s] node%s %.0f%%→%.0f%%' % (
                        kind, b.idx, b.node, 100.0 * main / b.nbytes, 100.0 * a2.get(b.node, 0.0) / b.nbytes))
                    a = a2
                b.actual = a
                for n, v in a.items():
                    got[n] = got.get(n, 0.0) + v
            for n in sorted(want):
                ok = abs(got.get(n, 0.0) - want[n]) < tol_layers * lb
                out.append((kind, n, want[n], got.get(n, 0.0), ok))
                self.log('VSTRA PLACE check %s node%d 计划 %.2f 实际 %.2f %s'
                         % (kind, n, want[n] / GiB, got.get(n, 0.0) / GiB, 'OK' if ok else '!!!偏差'))
        return out

    # ------------------------------------------------------------ 取用 / 收缩
    def take(self, kind, idx):
        with self.mu:
            for b in self.blocks.get(kind, []):
                if b.idx == idx and not b.freed:
                    self.taken.add((kind, idx))
                    return b
        return None

    def slab_live(self):
        return [b for b in self.blocks.get('slab', []) if not b.freed]

    def shrink_slab(self, nbytes, min_bytes=2 * GiB, before_free=None):
        """从尾部按块释放平板，直到释放 ≥ nbytes 或剩 min_bytes。before_free(block) 由 r8 先把块上的会话
        挪走/丢弃；返回 False 表示这块现在不能释放（停止）。返回实际释放字节。"""
        freed = 0
        with self.mu:
            live = self.slab_live()
            while live and freed < nbytes:
                b = live[-1]
                if sum(x.nbytes for x in live) - b.nbytes < min_bytes:
                    break
                if before_free is not None and before_free(b) is False:
                    break
                freed += b.free(keep_va=True)          # G-fix：保留虚拟地址，压力过去后可原地补回
                live.pop()
        if freed:
            self.log('VSTRA ALLOC slab shrink -%.2f GiB → %.2f GiB'
                     % (freed / GiB, sum(x.nbytes for x in self.slab_live()) / GiB))
        return freed

    def regrow_slab(self, nbytes, node=None):
        """G-fix：把收缩/关闭时释放（且保留了虚拟地址）的平板块按地址顺序原地补回，直到在用总量 ≥ nbytes。

        只补"紧接在在用块之后"的块，保证在用部分仍是一段连续地址；与迟分配同样触碰 + mbind + mlock。
        返回补回后的在用总字节；一块都补不了返回当前总量。失败的块保持保留状态，异常向上抛。"""
        with self.mu:
            bl = sorted(self.blocks.get('slab', []), key=lambda b: b.ptr)
            live = [b for b in bl if not b.freed]
            cur = sum(b.nbytes for b in live)
            end = (live[-1].ptr + live[-1].nbytes) if live else (bl[0].ptr if bl else None)
            todo = []
            for b in bl:
                if cur + sum(x.nbytes for x in todo) >= nbytes:
                    break
                if not b.freed:
                    continue
                if not b.reserved or b.ptr != end:
                    break                                  # 地址断了（没保留 / 不连续）：不补
                todo.append(b)
                end = b.ptr + b.nbytes
        made = []
        t0 = time.perf_counter()
        for b in todo:
            nb = self._one('slab', b.idx, b.nbytes, node if node is not None else b.node, True, at=b.ptr)
            made.append((b, nb))
        with self.mu:
            lst = self.blocks.setdefault('slab', [])
            for old, nb in made:
                lst[lst.index(old)] = nb
            tot = sum(b.nbytes for b in lst if not b.freed)
        if made:
            self.log('VSTRA ALLOC slab regrow +%.2f GiB → %.2f GiB（原地补回 %d 块，touch_ms=%.0f lock=%s）'
                     % (sum(b.nbytes for _o, b in made) / GiB, tot / GiB, len(made),
                        (time.perf_counter() - t0) * 1000.0,
                        '是' if all(b.locked for _o, b in made) else '否'))
        return tot

    def free_kind(self, kind):
        n = 0
        with self.mu:
            for b in self.blocks.get(kind, []):
                n += b.free()
        return n

    def summary(self):
        d = {}
        for kind, bl in self.blocks.items():
            d[kind] = {'blocks': len([b for b in bl if not b.freed]),
                       'bytes': sum(b.nbytes for b in bl if not b.freed)}
        return d


# ---------------------------------------------------------------- 进程内单例
_ARENA = {'a': None, 'tried': False, 'why': ''}


def load_plan(path=None):
    path = path or os.environ.get('PAITON_FN_VSTRA_PLAN', '/dev/shm/vstra_plan.json')
    with open(path) as f:
        p = json.load(f)
    st = p.get('stamp') or {}
    try:
        boot = open('/proc/sys/kernel/random/boot_id').read().strip()
    except OSError:
        boot = ''
    if st.get('boot_id') and boot and st['boot_id'] != boot:
        raise RuntimeError('计划文件 boot_id 不一致（旧文件）')
    return p


def arena():
    return _ARENA['a']


def boot_reserve(plan, log=_log, lock_path='/dev/shm/vstra_arena.lock'):
    """引擎进程启动时调用一次（vstra_boot）。"""
    if _ARENA['tried']:
        return _ARENA['a']
    _ARENA['tried'] = True
    a = Arena(plan, lock_path=lock_path, log=log)
    if not a.claim():
        _ARENA['why'] = 'not-owner'
        log('VSTRA ALLOC 本进程不是分配者（另一进程已持有 %s）' % lock_path)
        return None
    scale = float(os.environ.get('PAITON_FN_VSTRA_SIM_SCALE', '1') or 1)   # 只用于仿真（U3），生产不设
    a.reserve_all(scale=scale, include_slab=False)   # R15：平板迟分配；冷池/转码/识图塔照旧先占位
    a.check()
    _ARENA['a'] = a
    return a


# ---------------------------------------------------------------- 仿真入口（S1/S2/S5）
def _sim(argv):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--plan', required=True)
    ap.add_argument('--scale', type=float, default=1.0)
    ap.add_argument('--hold', type=float, default=0.0)
    ap.add_argument('--kinds', default='')
    ap.add_argument('--json-out', default='')
    a = ap.parse_args(argv)
    with open(a.plan) as f:
        plan = json.load(f)
    ar = Arena(plan, lock_path='')
    vm0 = _vmstat()
    ar.reserve_all(scale=a.scale, kinds=set(a.kinds.split(',')) if a.kinds else None)
    chk = ar.check()
    for kind, bl in ar.blocks.items():
        for b in bl:
            b.register(lambda p, n: True)
    vm1 = _vmstat()
    if a.hold:
        time.sleep(a.hold)
    res = {'calls': dict(CALLS), 'check': chk, 'summary': ar.summary(), 'stats': ar.stats,
           'pswpout_mib': (vm1.get('pswpout', 0) - vm0.get('pswpout', 0)) * PAGE / MiB,
           'pswpin_mib': (vm1.get('pswpin', 0) - vm0.get('pswpin', 0)) * PAGE / MiB,
           'single': ar.single}
    print('VSTRA SIM calls=%s pswpout=%.1fMiB pswpin=%.1fMiB reserve_s=%.1f'
          % (json.dumps(CALLS), res['pswpout_mib'], res['pswpin_mib'], ar.stats.get('reserve_s', 0)))
    if a.json_out:
        with open(a.json_out, 'w') as f:
            json.dump(res, f, ensure_ascii=False, indent=1, default=str)
    for bl in ar.blocks.values():
        for b in bl:
            b.free()
    return 0


def _vmstat():
    d = {}
    try:
        with open('/proc/vmstat') as f:
            for ln in f:
                k, v = ln.split()
                if k in ('pswpout', 'pswpin'):
                    d[k] = int(v)
    except OSError:
        pass
    return d


if __name__ == '__main__':
    sys.exit(_sim(sys.argv[1:]))
