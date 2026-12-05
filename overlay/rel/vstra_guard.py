#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""vstra_guard —— R15 运行期守护（设计 §3.7，实施计划 I5）。

每 interval 秒采样：MemAvailable、每节点可回收量（free + file − shmem + SReclaimable）、
/proc/pressure/memory、/proc/vmstat pswpout、本进程 VmSwap。

级别（任一条件触发）：
  G1：MemAvailable < F_plan；某节点 < 60% margin；PSI some avg10 ≥ 5
  G2：MemAvailable < F_judge；某节点 < 40% margin；10 s 内 pswpout ≥ 16 MiB；PSI full avg10 ≥ 1；VmSwap 增长
  G3：MemAvailable < F_hard；60 s 内 pswpout ≥ 256 MiB；PSI full avg10 ≥ 10
动作（固定顺序，每次评估只做一步，做完重新评估；只做减法，不回涨）：
  G1：① ple_fadvise ② mm_clear ③ c3_freeze
  G2：④ nvme_free ⑤ c3_shrink（可重复，每次 0.5 GiB，到 S_min）⑥ vision_free
  G3：⑦ c3_off ⑧ vision_off ⑨ limit_32k（超过 32K 的新请求返回 503）
触发原因**只有计算节点余量低**（没有全局触发、服务节点也没到阈值）时改走 COMPUTE_STEPS：
  ① ple_fadvise ② weights_fadvise（权重目录全部文件）③ 仍 <40% margin → limit_32k，
  打 `!!! VSTRA GUARD compute-node …`；不缩服务节点上的平板（缩了缓解不了计算节点）。
mode：'1' 动作；'log' 只打日志；'0' 不启动。
回调签名：fn(level) -> str|None（返回说明，如 "7.00→6.50"；返回 None/'' 表示没东西可做 → 该步记为完成）。

日志行：
  VSTRA GUARD level G0→G2 why=…
  VSTRA GUARD G1 <step> <说明>
  VSTRA GUARD G2 shrink <step> <说明>
  !!! VSTRA GUARD G3 <step> <说明>
  VSTRA GUARD (log) would G2 <step> why=…
"""

import collections
import os
import sys
import threading
import time

GiB = 2 ** 30
MiB = 2 ** 20
PAGE = 4096
STEPS = [
    (1, 'ple_fadvise', False), (1, 'mm_clear', False), (1, 'c3_freeze', False),
    (2, 'nvme_free', False), (2, 'c3_shrink', True), (2, 'vision_free', False),
    (3, 'c3_off', False), (3, 'vision_off', False), (3, 'limit_32k', False),
]
# 触发原因只有计算节点余量低时用这条序列：不缩服务节点上的平板（缩了也缓解不了计算节点），
# 最后一步直接借用 G3 ⑨ 的限流。
COMPUTE_STEPS = [
    (1, 'ple_fadvise', False), (1, 'weights_fadvise', False), (2, 'limit_32k', False),
]


def _node_num(x):
    """place 里的节点写法（0 / '0' / 'node0'）→ int；认不出返回 None。"""
    if x is None:
        return None
    if isinstance(x, str):
        if x.startswith('node'):
            x = x[4:]
        try:
            return int(x)
        except ValueError:
            return None
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def _log(msg):
    print('[vstra] %s' % msg, file=sys.stderr, flush=True)


def _kib(text, key):
    for ln in text.splitlines():
        p = ln.split()
        if len(p) >= 4 and p[0] == 'Node' and p[2].rstrip(':') == key:
            return int(p[3]) * 1024
        if len(p) >= 2 and p[0].rstrip(':') == key:
            return int(p[1]) * 1024
    return 0


class Sampler(object):
    def __init__(self, root='/', nodes=None):
        self.root = root
        self.nodes = nodes or []

    def _r(self, rel):
        try:
            with open(os.path.join(self.root, rel)) as f:
                return f.read()
        except OSError:
            return ''

    def sample(self):
        mi = self._r('proc/meminfo')
        s = {'t': time.time(), 'avail': _kib(mi, 'MemAvailable'), 'nodes': {}}
        for n in self.nodes:
            nm = self._r('sys/devices/system/node/node%d/meminfo' % int(n))
            if nm:
                s['nodes'][int(n)] = max(0, _kib(nm, 'MemFree') + _kib(nm, 'FilePages')
                                         - _kib(nm, 'Shmem') + _kib(nm, 'SReclaimable'))
        psi = self._r('proc/pressure/memory')
        s['psi_some10'] = s['psi_full10'] = None
        for ln in psi.splitlines():
            kv = dict(x.split('=') for x in ln.split()[1:] if '=' in x)
            if ln.startswith('some'):
                s['psi_some10'] = float(kv.get('avg10', 0))
            elif ln.startswith('full'):
                s['psi_full10'] = float(kv.get('avg10', 0))
        s['pswpout'] = 0
        for ln in self._r('proc/vmstat').splitlines():
            if ln.startswith('pswpout '):
                s['pswpout'] = int(ln.split()[1]) * PAGE
        s['vmswap'] = _kib(self._r('proc/self/status'), 'VmSwap')
        return s


class Guard(object):
    def __init__(self, plan, mode=None, interval=2.0, sampler=None, log=_log, clock=time.time, ready=None):
        self.plan = plan
        # r15f1 发现：起服务期间（KV 初始化试算）守护动作会让引擎启动失败（G3 vision_off → 试算的带图输入被拒）。
        # ready() 为 False（服务尚未健康）时只记录不动作；None = 一律视为就绪（旧行为）。
        self.ready = ready
        self.mode = (mode if mode is not None else os.environ.get('PAITON_FN_GUARD', plan.get('guard', 'log'))).strip()
        self.interval = float(interval)
        F = plan['F']
        self.Fj, self.Fp, self.Fh = F['judge'], F['plan'], F['hard']
        pl = plan.get('place') or {}
        self.margin = {int(n): float(v) for n, v in (pl.get('margin') or {}).items()}
        self.compute_node = _node_num(pl.get('compute'))
        self.service_node = _node_num(pl.get('service'))
        # 本次评估的触发原因是否"只有计算节点余量低"（tick 用）
        self.compute_only = False
        self.sampler = sampler or Sampler(nodes=sorted(self.margin))
        self.log = log
        self.clock = clock
        self.cb = {}
        self.done = set()
        self.level = 0
        self.hist = collections.deque()
        self.prev = None
        self.actions = []           # [(t, level, step, msg)]
        self.logged = set()
        self._stop = threading.Event()
        self.th = None

    def register(self, step, fn):
        self.cb[step] = fn
        self.done.discard(step)        # 迟到注册（C3 平板迟分配完成）可重新启用该步

    # ------------------------------------------------------------ 判级
    def evaluate(self, s):
        now = s['t']
        self.hist.append((now, s['pswpout']))
        while self.hist and now - self.hist[0][0] > 60.5:
            self.hist.popleft()

        def swp_within(sec):
            old = [p for t, p in self.hist if now - t <= sec + 0.5]
            return (s['pswpout'] - min(old)) if old else 0
        why = {3: [], 2: [], 1: []}
        glob = False                     # 有没有全局触发（不只是节点余量）
        node_hits = []                   # [(节点号, 级别)]
        av = s['avail']
        if av < self.Fh:
            why[3].append('avail %.2f<%.2f' % (av / GiB, self.Fh / GiB))
            glob = True
        elif av < self.Fj:
            why[2].append('avail %.2f<%.2f' % (av / GiB, self.Fj / GiB))
            glob = True
        elif av < self.Fp:
            why[1].append('avail %.2f<%.2f' % (av / GiB, self.Fp / GiB))
            glob = True
        for n, rv in s['nodes'].items():
            m = self.margin.get(n)
            if not m:
                continue
            if rv < 0.4 * m:
                why[2].append('node%d %.2f<40%%margin' % (n, rv / GiB))
                node_hits.append((n, 2))
            elif rv < 0.6 * m:
                why[1].append('node%d %.2f<60%%margin' % (n, rv / GiB))
                node_hits.append((n, 1))
        w60 = swp_within(60)
        w10 = swp_within(10)
        if w60 >= 256 * MiB:
            why[3].append('pswpout60s %.0fMiB' % (w60 / MiB))
            glob = True
        elif w10 >= 16 * MiB:
            why[2].append('pswpout10s %.0fMiB' % (w10 / MiB))
            glob = True
        pf, ps = s.get('psi_full10'), s.get('psi_some10')
        if pf is not None and pf >= 10:
            why[3].append('psi_full %.1f' % pf)
            glob = True
        elif pf is not None and pf >= 1:
            why[2].append('psi_full %.1f' % pf)
            glob = True
        if ps is not None and ps >= 5:
            why[1].append('psi_some %.1f' % ps)
            glob = True
        if self.prev is not None and s['vmswap'] > self.prev['vmswap']:
            why[2].append('VmSwap +%.0fMiB' % ((s['vmswap'] - self.prev['vmswap']) / MiB))
            glob = True
        self.prev = s
        # "只是计算节点余量低"：没有全局触发，节点触发全部落在计算节点，且计算/服务不是同一节点
        # （同一节点时缩平板能直接缓解，仍按原序列）。
        self.compute_only = bool(
            not glob and node_hits and self.compute_node is not None
            and self.compute_node != self.service_node
            and all(n == self.compute_node for n, _ in node_hits))
        for lv in (3, 2, 1):
            if why[lv]:
                return lv, why[lv]
        self.compute_only = False
        return 0, []

    # ------------------------------------------------------------ 一步
    def tick(self, s=None):
        s = s if s is not None else self.sampler.sample()
        lv, why = self.evaluate(s)
        if lv != self.level:
            self.log('%sVSTRA GUARD level G%d→G%d why=%s' % ('!!! ' if lv == 3 else '', self.level, lv,
                                                              ','.join(why) or '-'))
            prev, self.level = self.level, lv
            if lv == 0 and prev > 0:
                self._unfreeze(prev)
        if lv == 0 or self.mode == '0':
            return None
        mode = self.mode
        if self.ready is not None:
            try:
                if not self.ready():
                    mode = 'boot'
            except Exception:                              # noqa: BLE001
                mode = 'boot'
        steps = COMPUTE_STEPS if self.compute_only else STEPS
        for slv, step, repeat in steps:
            if slv > lv or step in self.done:
                continue
            fn = self.cb.get(step)
            if fn is None:
                self.done.add(step)
                continue
            if mode in ('log', 'boot'):
                key = (mode, slv, step)
                if key not in self.logged:
                    self.logged.add(key)
                    self.log('VSTRA GUARD (%s) would G%d %s why=%s' % (mode, slv, step, ','.join(why)))
                    self.actions.append((s['t'], slv, step, mode))
                    return step
                continue
            try:
                msg = fn(slv)
            except Exception as e:                        # noqa: BLE001
                msg = None
                self.log('!!! VSTRA GUARD %s 回调异常 %r' % (step, e))
            if not msg:
                self.done.add(step)
                continue
            if not repeat:
                self.done.add(step)
            if self.compute_only:
                last = (step == 'limit_32k')
                self.log('%sVSTRA GUARD compute-node %s %s why=%s'
                         % ('!!! ' if last else '', step, msg, ','.join(why)))
            elif slv == 1:
                self.log('VSTRA GUARD G1 %s %s why=%s' % (step, msg, ','.join(why)))
            elif slv == 2:
                self.log('VSTRA GUARD G2 shrink %s %s why=%s' % (step, msg, ','.join(why)))
            else:
                self.log('!!! VSTRA GUARD G3 %s %s why=%s' % (step, msg, ','.join(why)))
            self.actions.append((s['t'], slv, step, msg))
            return step                                    # 做完一步，下次重新评估
        return None

    def _unfreeze(self, prev):
        """回到 G0：解冻 C3 主机层（r15f1：冻结后永不解除），并允许以后再冻结。"""
        self.done.discard('c3_freeze')
        fn = self.cb.get('c3_unfreeze')
        if fn is None or self.mode in ('0', 'log'):
            return None
        try:
            msg = fn(0)
        except Exception as e:                            # noqa: BLE001
            self.log('!!! VSTRA GUARD c3_unfreeze 回调异常 %r' % (e,))
            return None
        if msg:
            self.log('VSTRA GUARD c3_unfreeze %s why=G%d→G0' % (msg, prev))
            self.actions.append((self.clock(), 0, 'c3_unfreeze', msg))
        return msg

    # ------------------------------------------------------------ 线程
    def start(self):
        if self.mode == '0':
            self.log('VSTRA GUARD off（PAITON_FN_GUARD=0）')
            return None
        self.log('VSTRA GUARD start mode=%s interval=%.1fs F=%.2f/%.2f/%.2f nodes=%s'
                 % (self.mode, self.interval, self.Fj / GiB, self.Fp / GiB, self.Fh / GiB,
                    ','.join('node%d:%.2f' % (n, m / GiB) for n, m in sorted(self.margin.items())) or 'single'))
        self.th = threading.Thread(target=self._run, name='vstra-guard', daemon=True)
        self.th.start()
        return self.th

    def _run(self):
        while not self._stop.wait(self.interval):
            try:
                self.tick()
            except Exception as e:                        # noqa: BLE001
                self.log('!!! VSTRA GUARD tick 异常 %r' % (e,))

    def stop(self):
        self._stop.set()


# ---------------------------------------------------------------- 限流标志（G3 ⑨，API 进程读）
LIMIT_FLAG = '/dev/shm/vstra_limit32k'


def set_limit(on=True, path=LIMIT_FLAG):
    if on:
        with open(path, 'w') as f:
            f.write('%d\n' % int(time.time()))
    return 'limit32k=on'


def limit_active(path=LIMIT_FLAG):
    return os.path.exists(path)
