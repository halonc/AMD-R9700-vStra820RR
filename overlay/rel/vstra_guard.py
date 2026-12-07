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
G-fix（12-06 会话 7，判据见 docs/R15-守护可逆与压力归因_判据_20261206.md）：
  · 可逆动作（ple/weights_fadvise、mm_clear、c3_freeze、c3_shrink、vision_free）照旧按级别做；
    不可逆/伤服务的动作（nvme_free、c3_off、vision_off、limit_32k）只在"8080 自身危险"时做：
      自身（本容器 anon+shmem）120 s 内增长 ≥ SELF_GROW 且 在换页 且（MemAvailable < F_judge 或某节点 < 40% margin）；
      或 OOM 临近（MemAvailable < F_hard 且在换页；PAITON_FN_GUARD_OOM_RULE=0 关）。
    否则判为外部压力：暂缓并打 `VSTRA GUARD 外部压力 …`（宿主机 RSS 前 3 的外部进程，需 /host/proc）。
  · 恢复：原始级别 ≤ G1 且 60 s 换出 < 16 MiB 持续 RECOVER_S（默认 300 s）→ 每次评估恢复一步
    （limit_off → vision_on → c3_regrow），每步一行 `VSTRA GUARD 恢复 …`；恢复后 REARM_S 内同组再被触发 →
    下次恢复窗口翻倍（≤ RECOVER_MAX_S），平静 1 h 复位。
  · 级别下降要连续 DOWN_HOLD_S（默认 10 s）才记日志/解冻（只影响 level 行与 G0 解冻，动作按原始级别）。
  · 总开关 PAITON_FN_GUARD_GFIX=0：回到旧规则（不判别、不恢复、不滞回）。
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
# G-fix：动作分类。不在 REVERSIBLE 里的动作只在"自身危险"时做；RECOVER 给出压力消失后的恢复步。
REVERSIBLE = {'ple_fadvise', 'weights_fadvise', 'mm_clear', 'c3_freeze', 'c3_shrink', 'vision_free'}
RECOVER = {'limit_32k': 'limit_off', 'vision_off': 'vision_on', 'vision_free': 'vision_on',
           'c3_off': 'c3_regrow', 'c3_shrink': 'c3_regrow'}
RECOVER_ORDER = ['limit_off', 'vision_on', 'c3_regrow']


def _envf(name, default):
    try:
        return float(os.environ.get(name, '') or default)
    except ValueError:
        return float(default)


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
        s['total'] = _kib(mi, 'MemTotal')
        s['cached'] = max(0, _kib(mi, 'Cached') - _kib(mi, 'Shmem'))
        s['self'] = self.self_bytes()
        return s

    def self_bytes(self):
        """本容器（8080 自身）的 anon + shmem 字节：优先 cgroup v2 memory.stat；退回本 PID 命名空间进程求和。
        读不到返回 None（守护按旧规则，不做自身/外部判别）。"""
        st = self._r('sys/fs/cgroup/memory.stat')
        if st:
            kv = {}
            for ln in st.splitlines():
                p = ln.split()
                if len(p) == 2 and p[1].isdigit():
                    kv[p[0]] = int(p[1])
            if 'anon' in kv:
                return kv['anon'] + kv.get('shmem', 0)
        tot, n = 0, 0
        try:
            pids = [d for d in os.listdir(os.path.join(self.root, 'proc')) if d.isdigit()]
        except OSError:
            return None
        for d in pids:
            t = self._r('proc/%s/status' % d)
            if t:
                tot += _kib(t, 'RssAnon') + _kib(t, 'RssShmem')
                n += 1
        return tot if n else None


def external_top(hostproc=None, k=3):
    """宿主机上不属于本 PID 命名空间的进程按 VmRSS 取前 k：[(rss, pid, name)]。看不到宿主机 /proc 返回 None。"""
    hp = hostproc or os.environ.get('PAITON_FN_GUARD_HOSTPROC', '/host/proc')
    if not os.path.isdir(hp):
        return None
    try:
        own = os.readlink('/proc/self/ns/pid')
    except OSError:
        own = None
    out = []
    try:
        pids = [d for d in os.listdir(hp) if d.isdigit()]
    except OSError:
        return None
    for d in pids:
        try:
            if own is not None and os.readlink(os.path.join(hp, d, 'ns', 'pid')) == own:
                continue
        except OSError:
            pass                                          # 读不了别人的 ns（权限）→ 当外部
        try:
            with open(os.path.join(hp, d, 'status')) as f:
                t = f.read()
        except OSError:
            continue
        rss = _kib(t, 'VmRSS')
        if rss <= 0:
            continue
        name = ''
        for ln in t.splitlines():
            if ln.startswith('Name:'):
                name = ln.split(None, 1)[1].strip() if len(ln.split(None, 1)) > 1 else ''
                break
        out.append((rss, int(d), name))
    out.sort(reverse=True)
    return out[:k]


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
        # G-fix
        self.raw = 0                                     # 本次评估的原始级别（动作按它做）
        self.selfhist = collections.deque()              # [(t, self_bytes)]
        self.swap10 = self.swap60 = 0
        self.low = False                                 # avail < F_judge 或某节点 < 40% margin
        self.danger = None                               # 最近一次自身危险判定（说明串）
        self.down_since = None
        self.calm_since = None
        self.pend_rec = {}                               # 恢复步 → 触发它的动作集合
        self.rec_try = {}                                # 恢复步 → (上次尝试 t, 次数)
        self.last_rec = {}                               # 恢复步 → 上次恢复 t
        self.rec_mult = 1.0
        self.bumped = False
        self.ext_logged = 0.0
        self.self_warned = False
        self.recover_s = _envf('PAITON_FN_GUARD_RECOVER_S', 300)
        self.recover_max = _envf('PAITON_FN_GUARD_RECOVER_MAX_S', 1800)
        self.rearm_s = _envf('PAITON_FN_GUARD_REARM_S', 600)
        self.down_hold = _envf('PAITON_FN_GUARD_DOWN_HOLD_S', 10)
        self.self_grow = _envf('PAITON_FN_GUARD_SELF_GROW_MIB', 512) * MiB
        self.self_win = _envf('PAITON_FN_GUARD_SELF_WIN_S', 120)
        self.oom_rule = os.environ.get('PAITON_FN_GUARD_OOM_RULE', '1') == '1'
        self.hostproc = os.environ.get('PAITON_FN_GUARD_HOSTPROC', '/host/proc')
        # 总开关：0 = 旧规则（不做自身/外部判别、不自动恢复、级别不滞回）
        self.gfix = os.environ.get('PAITON_FN_GUARD_GFIX', '1') != '0'
        if not self.gfix:
            self.down_hold = 0.0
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
        self.swap10, self.swap60 = w10, w60
        sb = s.get('self')
        if sb is not None:
            self.selfhist.append((now, int(sb)))
            while self.selfhist and now - self.selfhist[0][0] > self.self_win + 0.5:
                self.selfhist.popleft()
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
        self.low = bool(av < self.Fj or any(lv2 >= 2 for _n, lv2 in node_hits))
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
    def self_danger(self, s):
        """G-fix：8080 自身是否危险（不可逆动作的前提）。返回说明串；None = 不危险（外部压力）；
        读不到自身用量时返回 'self-unknown'（按旧规则放行）。"""
        swapping = self.swap10 >= 16 * MiB or self.swap60 >= 256 * MiB
        if self.oom_rule and s['avail'] < self.Fh and swapping:
            return 'OOM 临近（avail %.2f<%.2f 且换页）' % (s['avail'] / GiB, self.Fh / GiB)
        if not self.selfhist:
            if not self.self_warned:
                self.self_warned = True
                self.log('VSTRA GUARD 自身用量读不到 → 不做自身/外部判别（按旧规则）')
            return 'self-unknown'
        cur = self.selfhist[-1][1]
        grow = cur - min(v for _t, v in self.selfhist)
        if grow >= self.self_grow and swapping and self.low:
            return '自身 +%.0fMiB/%.0fs 且换页 且余量低' % (grow / MiB, self.self_win)
        return None

    def _ext_report(self, s, step, why):
        now = s['t']
        if now - self.ext_logged < 60:
            return
        self.ext_logged = now
        cur = self.selfhist[-1][1] if self.selfhist else None
        grow = (cur - min(v for _t, v in self.selfhist)) if self.selfhist else 0
        used = max(0, s.get('total', 0) - s['avail'])
        top = external_top(self.hostproc)
        if top is None:
            tops = '外部进程不可见（未挂 %s）' % self.hostproc
        else:
            tops = '外部 RSS 前 3：' + '，'.join('%s(pid %d) %.2fGiB' % (nm or '?', pid, rss / GiB)
                                                for rss, pid, nm in top)
        self.log('VSTRA GUARD 外部压力：暂缓 %s（不可逆，需自身危险）；本容器 %s（%.0fs 内 %+.0fMiB），'
                 '已用 %.2f GiB 其中容器外 %s，页缓存 %.2f GiB；换出 10s %.0fMiB / 60s %.0fMiB；%s why=%s'
                 % (step, '%.2fGiB' % (cur / GiB) if cur is not None else '?', self.self_win, grow / MiB,
                    used / GiB, '%.2fGiB' % (max(0, used - cur) / GiB) if cur is not None else '?',
                    s.get('cached', 0) / GiB, self.swap10 / MiB, self.swap60 / MiB, tops, ','.join(why)))

    def tick(self, s=None):
        s = s if s is not None else self.sampler.sample()
        raw, why = self.evaluate(s)
        self.raw = raw
        now = s['t']
        # 级别滞回：升级立即；降级要连续 down_hold 秒（只影响 level 行与 G0 解冻）
        if raw >= self.level:
            self.down_since = None
            lv = raw
        else:
            if self.down_since is None:
                self.down_since = now
            lv = raw if now - self.down_since >= self.down_hold else self.level
        if lv != self.level:
            self.log('%sVSTRA GUARD level G%d→G%d why=%s' % ('!!! ' if lv == 3 else '', self.level, lv,
                                                              ','.join(why) or '-'))
            prev, self.level = self.level, lv
            self.down_since = None
            if lv == 0 and prev > 0:
                self._unfreeze(prev)
        if self.mode == '0':
            return None
        mode = self.mode
        if self.ready is not None:
            try:
                if not self.ready():
                    mode = 'boot'
            except Exception:                              # noqa: BLE001
                mode = 'boot'
        # 恢复（平静计时）
        calm = raw <= 1 and self.swap60 < 16 * MiB
        if not calm:
            self.calm_since = None
        elif self.calm_since is None:
            self.calm_since = now
        if calm and self.calm_since is not None and now - self.calm_since >= 3600 and self.rec_mult > 1:
            self.rec_mult = 1.0
            self.log('VSTRA GUARD 恢复窗口复位为 %.0fs（平静 1 h）' % self.recover_s)
        if raw == 0 and lv == 0 and (not self.pend_rec or not self.gfix):
            return None
        if calm and self.pend_rec and self.gfix:
            return self._recover(s, mode)
        if raw == 0:
            return None
        steps = COMPUTE_STEPS if self.compute_only else STEPS
        for slv, step, repeat in steps:
            if slv > raw or step in self.done:
                continue
            fn = self.cb.get(step)
            if fn is None:
                self.done.add(step)
                continue
            if self.gfix and step not in REVERSIBLE and mode not in ('log', 'boot'):
                dz = self.self_danger(s)
                if dz is None:
                    self._ext_report(s, step, why)
                    continue                               # 外部压力：不可逆动作暂缓（不记完成）
                if dz != 'self-unknown':
                    why = list(why) + ['自身危险：' + dz]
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
            self._note_applied(step, now)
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

    def _note_applied(self, step, now):
        r = RECOVER.get(step)
        if r is None:
            return
        if (r not in self.pend_rec and not self.bumped
                and now - self.last_rec.get(r, -1e18) < self.rearm_s):
            self.bumped = True                             # 一次压力只翻倍一次（多个动作同时再触发不连乘）
            self.rec_mult = min(self.rec_mult * 2.0, self.recover_max / max(1.0, self.recover_s))
            self.log('VSTRA GUARD 恢复后 %.0fs 内 %s 又被触发 → 下次恢复窗口 %.0fs'
                     % (now - self.last_rec[r], step, self.recover_s * self.rec_mult))
        self.pend_rec.setdefault(r, set()).add(step)

    def _recover(self, s, mode):
        now = s['t']
        win = self.recover_s * self.rec_mult
        if now - self.calm_since < win:
            return None
        for r in RECOVER_ORDER:
            if r not in self.pend_rec:
                continue
            t0, n = self.rec_try.get(r, (-1e18, 0))
            if now - t0 < 30:
                continue                                   # 上次没成（例如 C3 还在收缩）：30 s 后再试
            if mode in ('log', 'boot'):
                self.log('VSTRA GUARD (%s) would 恢复 %s（平静 %.0fs）' % (mode, r, now - self.calm_since))
                self.pend_rec.pop(r, None)
                return r
            fn = self.cb.get(r)
            msg = None
            if fn is not None:
                try:
                    msg = fn(0)
                except Exception as e:                    # noqa: BLE001
                    self.log('!!! VSTRA GUARD 恢复 %s 回调异常 %r' % (r, e))
            if not msg and fn is not None and n + 1 < 10 and r == 'c3_regrow':
                self.rec_try[r] = (now, n + 1)             # C3：收缩/挂上在途时稍后再试（最多 10 次）
                continue
            trig = self.pend_rec.pop(r, set())
            self.rec_try.pop(r, None)
            for st in trig:
                self.done.discard(st)                      # 以后可以再触发
            if r == 'c3_regrow':
                self.done.discard('c3_freeze')
            self.last_rec[r] = now
            if not self.pend_rec:
                self.bumped = False                        # 全部恢复完：下一次压力可再翻倍
            if msg:
                self.log('VSTRA GUARD 恢复 %s %s（平静 %.0fs ≥ 窗口 %.0fs；撤销 %s）'
                         % (r, msg, now - self.calm_since, win, '/'.join(sorted(trig))))
                self.actions.append((now, 0, r, msg))
            else:
                self.log('VSTRA GUARD 恢复 %s：没有可恢复的（%s）' % (r, '回调未注册' if fn is None else '回调返回空'))
            return r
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


def clear_limit(path=LIMIT_FLAG):
    """G-fix：解除 limit32k（删标志）；本来没开返回空。"""
    try:
        os.unlink(path)
    except OSError:
        return ''
    return 'limit32k=off'


def limit_active(path=LIMIT_FLAG):
    return os.path.exists(path)
