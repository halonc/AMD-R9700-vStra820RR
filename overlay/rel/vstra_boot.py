#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""vstra_boot —— R15 引擎进程启动钩子（.pth 导入；实施计划 I2/I4/I5/I6/I7）。

zzzzzz_vstra.pth（排在 r8 的 zzzzzzz_paiton_r8.pth 之前）在每个 Python 进程启动时导入本模块，
bootstrap() 只在引擎进程（EngineCore，cmdline 含 spawn_main 等）里做事：
  1. 读计划文件（PAITON_FN_VSTRA_PLAN，默认 /dev/shm/vstra_plan.json），打 VSTRA PLAN-READ who=boot；
  2. 统一分配器按计划分配冷池、转码、识图塔（**不含 C3 平板**；平板属于 G 类，等服务健康后
     由 r8 第一次 step_begin 触发后台迟分配，分配完在下一个 step_begin 注册）；
  3. 起守护线程（PAITON_FN_GUARD，默认 log）；
  4. 起装载期页缓存清理线程（I7：对已经读完、本进程不再打开/映射的权重文件 posix_fadvise(DONTNEED)）；
  5. 预热后打一行 VSTRA MEASURE，并写校准文件（I6）。
覆盖层、r8、识图插件通过本模块拿计划/分配器/守护注册口：plan()、arena()、plan_read(who)、
register_guard(step, fn)、loaded()。找不到计划时这些都返回 None，各模块退回"不启用可选功能"。
"""

import json
import os
import sys
import threading
import time

GiB = 2 ** 30
MiB = 2 ** 20
_S = {'plan': None, 'arena': None, 'guard': None, 'role': None, 'err': None, 'booted': False,
      'loaded': threading.Event(), 'healthy': threading.Event(), 'fadv': None, 't0': time.time(),
      'slab': {'state': 'pending', 'bytes': 0, 'plan': 0, 'why': '', 'info': None},
      'slab_lock': threading.Lock(),
      'regrow': {'state': 'idle', 'bytes': 0, 'gen': 0, 'why': ''}}


def _log(msg):
    print('[vstra] %s' % msg, file=sys.stderr, flush=True)


def role():
    if _S['role'] is not None:
        return _S['role']
    if os.environ.get('PAITON_FN_VSTRA_ROLE'):
        _S['role'] = os.environ['PAITON_FN_VSTRA_ROLE']
        return _S['role']
    try:
        with open('/proc/self/cmdline', 'rb') as f:
            cmd = f.read().replace(b'\0', b' ').decode('utf-8', 'replace')
    except OSError:
        cmd = ''
    if any(k in cmd for k in ('spawn_main', 'EngineCore', 'engine_core', 'VLLM::')):
        r = 'engine'
    elif 'vllm.entrypoints' in cmd:
        r = 'api'
    else:
        r = 'other'
    _S['role'] = r
    return r


def _plan_path():
    return os.environ.get('PAITON_FN_VSTRA_PLAN', '/dev/shm/vstra_plan.json')


def load(path=None):
    """读计划（各模块各读一次文件，不共享对象，U3 才有意义）。读不到返回 None。"""
    path = path or _plan_path()
    try:
        with open(path) as f:
            p = json.load(f)
    except (OSError, ValueError) as e:
        _S['err'] = repr(e)
        return None
    st = p.get('stamp') or {}
    try:
        boot = open('/proc/sys/kernel/random/boot_id').read().strip()
    except OSError:
        boot = ''
    if st.get('boot_id') and boot and st['boot_id'] != boot:
        _S['err'] = 'boot_id 不一致'
        return None
    want = os.environ.get('PAITON_FN_VSTRA_DIGEST')
    if want and p.get('digest') and want != p['digest']:
        _S['err'] = 'digest 不一致 env=%s file=%s' % (want, p['digest'])
        return None
    return p


def plan():
    return _S['plan']


def arena():
    return _S['arena']


def guard():
    return _S['guard']


def plan_fields(p):
    """PLAN-READ 行的固定字段（U3 比较三个模块打印的这几项）。"""
    if not p:
        return 'none'
    if p.get('disabled'):
        return 'digest=disabled'
    it = p['items']
    lay = (p['pool'].get('layers') or {})
    return ('digest=%s ctx=%d kv=%d hot=%d layer=%d pool=%s xcode=%d@%s c3=%s:%d vision=%s:%d nvme=%s:%d '
            'compute=%s service=%s lock=%s mode=%s' % (
                p['digest'], p['ctx'], p['kv_bytes'], p['hot_per_layer'], p['pool']['layer_bytes'],
                ','.join('%s:%d' % (n, c) for n, c in sorted(lay.items())) or 'single',
                p['xcode']['bytes'], p['xcode'].get('node'),
                it['c3']['mode'], it['c3']['bytes'], it['vision']['mode'], it['vision']['bytes'],
                it['nvme']['mode'], it['nvme']['bytes'],
                (p.get('place') or {}).get('compute'), (p.get('place') or {}).get('service'),
                p['lock'], p['mode']))


def plan_read(who, p=None, log=_log):
    """模块各自读文件并打一行。返回读到的计划（或 None）。"""
    p = load() if p is None else p
    log('VSTRA PLAN-READ who=%s pid=%d %s%s' % (who, os.getpid(), plan_fields(p),
                                                 '' if p else ' err=%s' % _S['err']))
    return p


def register_guard(step, fn):
    g = _S['guard']
    if g is not None:
        g.register(step, fn)
        return True
    _S.setdefault('pending_cb', []).append((step, fn))
    return False


def loaded():
    """覆盖层在权重全部读完后调用：页缓存清理线程做最后一轮后退出。"""
    _S['loaded'].set()


# ---------------------------------------------------------------- 迟分配（服务健康以后）
def service_healthy():
    """r8 在第一次调度步（step_begin，持锁）调用：引擎已开始服务请求 = 起服务高峰已过。

    幂等；第一次调用启动后台分配线程（7 GiB 触碰+锁页约 7 s，绝不能卡在请求路径上）。"""
    if _S['healthy'].is_set():
        return True
    p = _S['plan']
    if p is None or (p.get('items') or {}).get('c3', {}).get('mode') != 'host':
        _S['healthy'].set()
        if p is not None:
            with _S['slab_lock']:
                _S['slab'].update({'state': 'off', 'bytes': 0, 'why': 'plan-off'})
        return False
    _S['healthy'].set()
    t = threading.Thread(target=_late_slab_alloc, args=(p,), name='vstra-late-slab', daemon=True)
    t.start()
    return True


def slab_late_state():
    """迟分配状态：{'state': pending|running|done|off, 'bytes': S', 'plan': S, ...}。"""
    with _S['slab_lock']:
        return dict(_S['slab'])


def _late_env_gib(name):
    v = os.environ.get(name, '')
    if not v:
        return None
    try:
        return int(round(float(v) * GiB))
    except ValueError:
        return None


def _late_slab_alloc(p):
    a = _S['arena']
    c3 = (p.get('items') or {}).get('c3') or {}
    S = int(c3.get('bytes') or 0)
    with _S['slab_lock']:
        _S['slab'].update({'state': 'running', 'plan': S})
    if a is None:
        _log('!!! VSTRA ALLOC slab 迟分配失败（统一分配器不可用）→ 主机层关')
        with _S['slab_lock']:
            _S['slab'].update({'state': 'off', 'bytes': 0, 'why': 'no-arena'})
        return
    import vstra_alloc
    rec = _late_env_gib('PAITON_FN_VSTRA_FAKE_NODE_AVAIL_GB')
    av = _late_env_gib('PAITON_FN_VSTRA_FAKE_AVAIL_GB')
    tgt, info = vstra_alloc.late_slab_target(p, rec=rec, avail=av)
    tgt = int(tgt)
    if 2 * GiB <= tgt < S:
        _log('VSTRA DEGRADE feature=c3 from=%.2f to=%.2f short=%.2f why=late-alloc 可用量不足'
             % (S / GiB, tgt / GiB, (S - tgt) / GiB))
    if tgt < 2 * GiB:
        _log('VSTRA DEGRADE feature=c3 from=%.2f to=off short=%.2f why=late-alloc 可用量不足'
             % (S / GiB, (S - tgt) / GiB))
        with _S['slab_lock']:
            _S['slab'].update({'state': 'off', 'bytes': 0, 'plan': S, 'why': 'avail<2GiB', 'info': info})
        return
    node = (p.get('place') or {}).get('service')
    try:
        got = a.slab_alloc_late(tgt, None if node is None else int(node))
        if got > 0:
            a.check_slab_late()
    except Exception as e:                                     # noqa: BLE001
        _log('!!! VSTRA ALLOC slab 迟分配失败 %r → 主机层关' % (e,))
        with _S['slab_lock']:
            _S['slab'].update({'state': 'off', 'bytes': 0, 'plan': S, 'why': repr(e), 'info': info})
        return
    with _S['slab_lock']:
        _S['slab'].update({'state': 'done', 'bytes': got, 'plan': S, 'why': '', 'info': info})
    if info.get('S') and tgt == int(info['S']):
        _log('VSTRA ALLOC slab 迟分配完成 给=%.2f GiB（= 计划；节点=%s）'
             % (tgt / GiB, node if node is not None else '不绑'))
    else:
        _log('VSTRA ALLOC slab 迟分配完成 给=%.2f GiB（计划 %.2f，已降级；节点=%s）'
             % (tgt / GiB, S / GiB, node if node is not None else '不绑'))


# ---------------------------------------------------------------- G-fix：C3 平板恢复（守护压力消失后）
REGROW_MIN = 2 * GiB                                  # 与迟分配同一门槛：目标 < 2 GiB 不补（单测可改小）


def slab_regrow():
    """守护恢复 c3（G2 收缩 / G3 关闭之后）：后台线程按当前可用量补回平板。幂等；返回说明。

    目标 = late_slab_target(计划)（与迟分配同一公式：≤ 计划 S、服务节点余量与 MemAvailable−F_plan 封顶）。
    先原地补回保留了虚拟地址的块（Arena.regrow_slab）；一块都没有在用且补不回时，退回一次全新的迟分配。
    目标 < 2 GiB 或 ≤ 当前在用 → 不补（state=off / done 不变量）。"""
    p = _S['plan']
    a = _S['arena']
    with _S['slab_lock']:
        if _S['regrow'].get('state') == 'running':
            return 'running'
        if p is None or a is None:
            _S['regrow'].update({'state': 'off', 'why': 'no-plan/arena'})
            return ''
        _S['regrow'].update({'state': 'running', 'gen': int(_S['regrow'].get('gen', 0)) + 1, 'why': ''})
        gen = _S['regrow']['gen']
    t = threading.Thread(target=_slab_regrow_run, args=(p, a, gen), name='vstra-slab-regrow', daemon=True)
    t.start()
    return 'started gen=%d' % gen


def slab_regrow_state():
    with _S['slab_lock']:
        return dict(_S['regrow'])


def _slab_regrow_run(p, a, gen):
    import vstra_alloc
    try:
        live0 = sum(b.nbytes for b in a.slab_live())
        svc = (p.get('place') or {}).get('service')
        rec = _late_env_gib('PAITON_FN_VSTRA_FAKE_NODE_AVAIL_GB')
        av = _late_env_gib('PAITON_FN_VSTRA_FAKE_AVAIL_GB')
        if rec is None and svc is not None:
            rec = vstra_alloc.node_reclaimable(int(svc))
        if av is None:
            av = vstra_alloc.mem_available()
        # 在用部分本身就占着内存：可用量加回去再算目标（否则在用越多越补不回）
        tgt, info = vstra_alloc.late_slab_target(p, rec=None if rec is None else rec + live0, avail=av + live0)
        tgt = int(tgt)
        node = (p.get('place') or {}).get('service')
        node = None if node is None else int(node)
        if tgt < REGROW_MIN or tgt <= live0:
            why = 'avail<2GiB' if tgt < REGROW_MIN else 'target<=live'
            _log('VSTRA GUARD c3 恢复：不补（目标 %.2f GiB，在用 %.2f GiB，%s）' % (tgt / GiB, live0 / GiB, why))
            with _S['slab_lock']:
                _S['regrow'].update({'state': 'off', 'bytes': live0, 'why': why, 'gen': gen})
            return
        got = a.regrow_slab(tgt, node)
        if got <= live0 and live0 == 0:
            got = a.slab_alloc_late(tgt, node)            # 地址没保留：退回一次全新的迟分配
            how = 'fresh'
        else:
            how = 'regrow'
        if got > 0:
            a.check_slab_late()
        with _S['slab_lock']:
            _S['regrow'].update({'state': 'done' if got > live0 else 'off', 'bytes': got, 'how': how,
                                 'from': live0, 'gen': gen, 'why': '' if got > live0 else 'no-grow'})
        _log('VSTRA GUARD c3 恢复：平板 %.2f→%.2f GiB（%s，目标 %.2f GiB）'
             % (live0 / GiB, got / GiB, how, tgt / GiB))
    except Exception as e:                                     # noqa: BLE001
        _log('!!! VSTRA GUARD c3 恢复：平板补回失败 %r → 保持现状' % (e,))
        with _S['slab_lock']:
            _S['regrow'].update({'state': 'off', 'why': repr(e), 'gen': gen})


# ---------------------------------------------------------------- I7 装载期页缓存
def _open_files():
    """本进程正在用的文件：{路径: 已读到的位置}；被 mmap 的记 -1（整片不动，内核本来也不会丢映射页）。"""
    out = {}
    try:
        for fd in os.listdir('/proc/self/fd'):
            try:
                p = os.path.realpath('/proc/self/fd/' + fd)
                pos = 0
                with open('/proc/self/fdinfo/' + fd) as f:
                    for ln in f:
                        if ln.startswith('pos:'):
                            pos = int(ln.split()[1])
                if out.get(p, 0) != -1:
                    out[p] = max(out.get(p, 0), pos)
            except (OSError, ValueError):
                pass
    except OSError:
        pass
    try:
        with open('/proc/self/maps') as f:
            for ln in f:
                p = ln.split(None, 5)
                if len(p) == 6 and p[5].startswith('/'):
                    out[p[5].strip()] = -1
    except OSError:
        pass
    return out


def _cached():
    try:
        with open('/proc/meminfo') as f:
            for ln in f:
                if ln.startswith('Cached:'):
                    return int(ln.split()[1]) * 1024
    except OSError:
        pass
    return 0


def weight_files(d):
    files = []
    for root, _dirs, names in os.walk(d, followlinks=True):
        for n in names:
            if n.endswith('.safetensors') or n.endswith('.bin'):
                rp = os.path.realpath(os.path.join(root, n))
                if os.path.isfile(rp):
                    files.append(rp)
    return sorted(set(files))


def fadvise_drop(files, skip=None, keep=64 << 20):
    """丢页缓存。skip={路径: 位置}：-1 = 被映射（不动）；位置 > keep 时只丢 [0, 位置−keep)（正在读的文件）。
    返回 (成功调用数, 请求丢弃区间字节合计)。"""
    n = 0
    nb = 0
    skip = skip or {}
    for p in files:
        pos = skip.get(p)
        if pos == -1 or (pos is not None and pos <= keep):
            continue
        try:
            fd = os.open(p, os.O_RDONLY)
        except OSError:
            continue
        try:
            ln = 0 if pos is None else pos - keep
            os.posix_fadvise(fd, 0, ln, os.POSIX_FADV_DONTNEED)
            n += 1
            nb += ln
        except OSError:
            pass
        finally:
            os.close(fd)
    return n, nb


def ple_files(d):
    """PLE 目录下的全部普通文件（不按扩展名过滤）。"""
    out = []
    if not d:
        return out
    for root, _dirs, names in os.walk(d, followlinks=True):
        for n in names:
            rp = os.path.realpath(os.path.join(root, n))
            if os.path.isfile(rp):
                out.append(rp)
    return sorted(set(out))


class Janitor(object):
    """起服务阶段丢页缓存：权重目录 + PLE 目录。被 mmap 的不动、正在读的只丢已读区间。

    停止条件（任一）：服务健康信号（r8 第一次 step_begin）／48 层装完后过 grace 秒／max_s。
    服务健康以后不再碰 PLE（避免影响解码）。"""

    def __init__(self, d, interval=1.0, max_s=1500.0, log=_log, done_evt=None,
                 ple_dir=None, healthy_evt=None, grace_s=120.0):
        self.d, self.interval, self.max_s, self.log = d, interval, max_s, log
        self.done_evt = done_evt or threading.Event()
        self.healthy_evt = healthy_evt or threading.Event()
        self.grace_s = float(grace_s)
        self.weight_files = weight_files(d) if d and os.path.isdir(d) else []
        self.ple = ple_files(ple_dir)
        self.files = sorted(set(self.weight_files + self.ple))
        self.rounds = 0
        self.dropped = 0
        self.ple_files_n = len(self.ple)
        self.ple_dropped = 0
        self.peak = _cached()
        self.c0 = self.peak

    def run(self):
        t0 = time.time()
        if not self.files:
            self.log('VSTRA FADVISE off（权重/PLE 目录没有文件）')
            return
        self.log('VSTRA FADVISE start files=%d weights=%d ple=%d dir=%s ple_dir=%s'
                 % (len(self.files), len(self.weight_files), len(self.ple), self.d or '-',
                    ', '.join(sorted(set(os.path.dirname(x) for x in self.ple))) or '-'))
        loaded_t = None
        while True:
            if self.healthy_evt.is_set():
                break
            if self.done_evt.is_set():
                if loaded_t is None:
                    loaded_t = time.time()
                if time.time() - loaded_t >= self.grace_s:
                    break
            if time.time() - t0 > self.max_s:
                break
            busy = _open_files()
            n, nb = fadvise_drop(self.files, skip=busy)
            self.dropped += n
            if self.ple:
                _pn, pnb = fadvise_drop(self.ple, skip=busy)
                self.ple_dropped += pnb
            self.rounds += 1
            self.peak = max(self.peak, _cached())
            time.sleep(self.interval)
        self.log('VSTRA FADVISE done rounds=%d calls=%d cached_start=%.2f cached_peak=%.2f cached_end=%.2f GiB'
                 ' secs=%.0f ple_files=%d ple_dropped_gib=%.2f'
                 % (self.rounds, self.dropped, self.c0 / GiB, self.peak / GiB, _cached() / GiB,
                    time.time() - t0, self.ple_files_n, self.ple_dropped / GiB))


# ---------------------------------------------------------------- I6 校准
def measure(p, a, path=None, log=_log):
    try:
        with open('/proc/meminfo') as f:
            mi = {ln.split(':')[0]: int(ln.split()[1]) * 1024 for ln in f}
    except OSError:
        return None
    avail = mi.get('MemAvailable', 0)
    summ = a.summary() if a else {}
    arena_b = sum(v['bytes'] for v in summ.values())
    used = p['A0'] - avail
    # 0.8.7 通用化 P3：规划器单独记账、但不在统一分配器里的部分（如识图：计划 1.84 GiB，arena 里只有塔 0.84，
    # 处理器运行占用与 mm 缓存约 1.0 GiB 在 arena 外）要从"引擎其它"里扣掉，否则校准会重复记账（W3 s8e 实测 7.94 = 6.94 + 1.0）。
    # 计划项名 → 统一分配器块名（c3 的平板叫 slab、nvme 的过路缓冲叫 transit）；s8f 第一次没映射，把 C3 的 5 GiB 也扣了。
    kind_of = {'c3': 'slab', 'nvme': 'transit', 'vision': 'vision'}
    outside = 0
    for name, it in ((p.get('items') or {}).items()):
        if isinstance(it, dict) and it.get('mode') not in (None, 'off') and name in kind_of:
            outside += max(0, int(it.get('bytes') or 0) - int((summ.get(kind_of[name]) or {}).get('bytes') or 0))
    engine = used - arena_b - outside
    vram = None
    try:
        pci = p['vram'].get('pci')
        if pci:
            vram = int(open('/sys/bus/pci/devices/%s/mem_info_vram_used' % pci).read())
    except (OSError, ValueError):
        vram = None
    log('VSTRA MEASURE engine=%.2f arena=%.2f outside=%.2f used=%.2f avail=%.2f vram_used=%s plan_engine=%.2f'
        % (engine / GiB, arena_b / GiB, outside / GiB, used / GiB, avail / GiB,
           '%.2f' % (vram / GiB) if vram else 'NA', p['engine']['bytes'] / GiB))
    path = path or os.environ.get('PAITON_FN_BUDGET_CALIB')
    fp = os.environ.get('PAITON_FN_BUDGET_FPRINT')
    if path and fp and not (2 * GiB <= engine <= 16 * GiB):
        log('!!! VSTRA CALIB write=0 测得的引擎内存 %.2f GiB 不在合理范围 2–16 GiB，不写 / measured engine memory %.2f GiB '
            'outside the plausible 2–16 GiB range, not written' % (engine / GiB, engine / GiB))
    elif path and fp and engine > 0:
        try:
            tmp = path + '.tmp'
            with open(tmp, 'w') as f:
                json.dump({'fingerprint': fp, 'engine': engine / GiB, 'time': time.time(),
                           'vram_used': (vram or 0) / GiB, 'A0': p['A0'] / GiB}, f)
            os.replace(tmp, path)
            log('VSTRA CALIB write=1 fprint=%s engine=%.2f A0=%.2f file=%s 已写本机校准，下次启动按实测引擎内存规划 / '
                'calibration written; next start plans with the measured engine memory' % (fp, engine / GiB, p['A0'] / GiB, path))
        except OSError as e:
            log('!!! VSTRA MEASURE 写校准失败 / failed to write calibration %r' % (e,))
    elif not (path and fp):
        log('VSTRA CALIB write=0 没设校准路径或指纹，不写 / calibration path or fingerprint not set, not written')
    return engine


# ---------------------------------------------------------------- 启动
def bootstrap():
    if _S['booted']:
        return
    _S['booted'] = True
    if os.environ.get('PAITON_FN_BUDGET_DISABLE', '0') == '1':
        return
    try:                                                  # 12-07 §75：硬件状态缓存（指纹）；装不上不影响启动
        _here = os.path.dirname(os.path.abspath(__file__))
        if _here not in sys.path:
            sys.path.append(_here)
        import vstra_fp
        vstra_fp.install(role(), healthy_evt=_S['healthy'], log=_log)
    except Exception as e:                                # noqa: BLE001
        _log('!!! VSTRA BOOT fpcache 装不上 %r（照常全量）' % (e,))
    if role() != 'engine':
        return
    p = plan_read('boot')
    if p is None or p.get('disabled'):
        return
    _S['plan'] = p
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.append(here)
    import vstra_alloc
    import vstra_guard
    try:
        a = vstra_alloc.boot_reserve(p, log=_log)
    except Exception as e:                                # noqa: BLE001
        _log('!!! VSTRA ALLOC 预留失败 %r → 覆盖层将拒绝启动（有计划文件时不退回原分配）' % (e,))
        a = None
    _S['arena'] = a
    if a is None:
        return
    g = vstra_guard.Guard(p, log=_log, ready=_S['healthy'].is_set)   # 服务健康前只记录不动作（r15f1）
    g.register('limit_32k', lambda lv: vstra_guard.set_limit(True))
    g.register('limit_off', lambda lv: vstra_guard.clear_limit())          # G-fix：恢复
    g.register('ple_fadvise', _ple_fadvise)
    g.register('weights_fadvise', _weights_fadvise)
    for step, fn in _S.pop('pending_cb', []):
        g.register(step, fn)
    _S['guard'] = g
    g.start()
    wd = os.environ.get('PAITON_FN_BUDGET_WEIGHTS_DIR', '')
    pld = os.environ.get('PAITON_FN_PLE_FILE_DIR', '')
    if os.environ.get('PAITON_FN_BUDGET_FADVISE', '1') == '1' and (wd or pld):
        j = Janitor(wd, max_s=float(os.environ.get('PAITON_FN_BUDGET_FADVISE_SECS', '1500')),
                    done_evt=_S['loaded'], ple_dir=pld, healthy_evt=_S['healthy'],
                    grace_s=float(os.environ.get('PAITON_FN_BUDGET_FADVISE_GRACE_SECS', '120') or 0))
        _S['fadv'] = j
        threading.Thread(target=j.run, name='vstra-fadvise', daemon=True).start()
    ms = float(os.environ.get('PAITON_FN_BUDGET_MEASURE_SECS', '900') or 0)
    if ms > 0:
        t = threading.Timer(ms, lambda: measure_when_idle(p, a))
        t.daemon = True
        t.start()


def _busy(url):
    """vLLM /metrics：运行+排队 > 0 → True；= 0 → False；取不到 → None。"""
    try:
        import urllib.request
        txt = urllib.request.urlopen(url, timeout=3).read().decode('utf-8', 'replace')
    except Exception:                                   # noqa: BLE001
        return None
    n, seen = 0.0, False
    for ln in txt.splitlines():
        if ln.startswith(('vllm:num_requests_running{', 'vllm:num_requests_waiting{')):
            seen = True
            try:
                n += float(ln.rsplit(None, 1)[1])
            except (IndexError, ValueError):
                pass
    return (n > 0) if seen else None


def measure_when_idle(p, a, busy=None, sleep=time.sleep, now=time.time, log=_log, do=None):
    """0.8.7 通用化 P3：只在服务空闲时测（运行+排队=0 连续 60 s），否则负载里的临时内存会把"引擎其它"测大
    （W2 s8d AVX2 组在单流基准里测到 8.20 GiB，空闲时是 5.77）→ 校准反而让可选功能少分。最多等 PAITON_FN_BUDGET_MEASURE_WAIT_SECS（默认 3600）。"""
    url = os.environ.get('PAITON_FN_BUDGET_MEASURE_URL', 'http://127.0.0.1:8080/metrics')
    busy = busy or (lambda: _busy(url))
    do = do or (lambda: measure(p, a))
    wait = float(os.environ.get('PAITON_FN_BUDGET_MEASURE_WAIT_SECS', '3600') or 0)
    t0, quiet_since = now(), None
    while now() - t0 <= wait:
        b = busy()
        if b is False:
            quiet_since = now() if quiet_since is None else quiet_since
            if now() - quiet_since >= 60:
                return do()
        else:
            quiet_since = None
        sleep(10)
    log('VSTRA CALIB write=0 等了 %.0f s 服务一直不空闲（或取不到 %s），这次不写校准 / service never idle for 60 s within %.0f s '
        '(or metrics unreachable), calibration not written this time' % (wait, url, wait))
    return None


def _ple_fadvise(_lv):
    d = os.environ.get('PAITON_FN_PLE_FILE_DIR', '')
    if not d or not os.path.isdir(d):
        return None
    files = [os.path.join(d, n) for n in os.listdir(d)]
    c0 = _cached()
    n, _nb = fadvise_drop([f for f in files if os.path.isfile(f)])
    return 'files=%d cached %.2f→%.2f GiB' % (n, c0 / GiB, _cached() / GiB) if n else None


def _weights_fadvise(_lv):
    """计算节点吃紧时丢权重目录的页缓存（守护 compute-node 序列第 ② 步）。"""
    d = os.environ.get('PAITON_FN_BUDGET_WEIGHTS_DIR', '')
    if not d or not os.path.isdir(d):
        return None
    c0 = _cached()
    n, _nb = fadvise_drop(weight_files(d))
    return 'files=%d cached %.2f→%.2f GiB' % (n, c0 / GiB, _cached() / GiB) if n else None
