#!/usr/bin/env python3
"""R11 C3 多会话 / 共享前缀的离线自测（CPU，不需要 GPU、不需要 vLLM）。

在仓库 work/r8 下运行（或 realtype 容器里 /r8）：必须带
  PAITON_FN_R8_MULTI=1 PAITON_FN_R8_SNAP=0 PAITON_FN_R8_CASE_A=0
可选：
  R8_C3_BLK=real   块对象用真实 vllm KVCacheBlock（realtype_test.py 用）
其余大小由本文件自己设（PAITON_FN_R8_HOST_PIN_GB 等会被显式覆盖成小值，避免真分配）。

测什么：
  1. 配置：MULTI=1、主机预算读 env、arena 两段容量、启动日志带 MemAvailable；
  2. 异步搬运门：会话下放中（PARKING）不能被匹配；event 完成并 step_begin 后才能命中；
  3. 搬运逐位：KV 与 state 从主机拷回后与源逐位相同（判据 1）；
  4. 跨会话共享锚点：两句会话同一 ≥16K 开头、不同结尾，第二句命中 shared@K（复制路径，源会话不动）；
  5. 淘汰：主机预算装不下时按 LRU 淘汰 / host_refuse；回来的请求正确冷算（miss），块与主机槽守恒；
  6. MULTI=0：模块没有 C3 计数器、不建多会话表（与 C1 版逐位相同的行为由 r8_selftest 全覆盖）。
"""
import os
import re
import subprocess
import sys
import types
import contextlib
import io
from collections import defaultdict

os.environ['PAITON_FN_R8_MULTI'] = '1'
os.environ['PAITON_FN_R8_SNAP'] = '0'
os.environ['PAITON_FN_R8_CASE_A'] = '0'
# R13 P1c：主 CORE 不预分配（离线自测没有 4 GiB 可用内存；平板用例 4e3 自己开开关 + 小容量）
os.environ['PAITON_FN_R8_POOL_PREALLOC'] = '0'
os.environ['PAITON_FN_R8_CKPTS'] = '3'
os.environ.setdefault('PAITON_FN_R8_MIN_TOKENS', '4096')
os.environ.setdefault('PAITON_FN_R4_LAYER_MAJOR', '1')
os.environ['PAITON_FN_R8_HOST_PIN_GB'] = '4'
os.environ['PAITON_FN_R8_HOST_PAGE_GB'] = '4'
os.environ.setdefault('PAITON_FN_R8_CKPT_TAIL', '64')
os.environ.setdefault('PAITON_FN_R8_NAT_MAX', '16384')

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, '/r8'):
    if p not in sys.path:
        sys.path.insert(0, p)

import r8_park as R8  # noqa: E402

FAILS = []


def check(cond, msg):
    print(('PASS ' if cond else 'FAIL ') + msg, flush=True)
    if not cond:
        FAILS.append(msg)


if os.environ.get('R8_C3_BLK') == 'real':
    from vllm.v1.core.kv_cache_utils import KVCacheBlock as Blk
else:
    class Blk:
        def __init__(self, i):
            self.block_id, self.ref_cnt, self.is_null = i, 0, False

        def __repr__(self):
            return 'B%d' % self.block_id


class Pool:
    def __init__(self, n):
        self.all = [Blk(i) for i in range(1, n + 1)]
        self.free = list(self.all)

    def get_num_free_blocks(self):
        return len(self.free)

    def get_new_blocks(self, n):
        if n > len(self.free):
            raise ValueError('pool empty')
        out, self.free = self.free[:n], self.free[n:]
        for b in out:
            assert b.ref_cnt == 0
            b.ref_cnt += 1
        return out

    def free_blocks(self, blocks):
        for b in blocks:
            b.ref_cnt -= 1
            assert b.ref_cnt >= 0, 'ref_cnt < 0'
            if b.ref_cnt == 0:
                assert b not in self.free, 'double free'
                self.free.insert(0, b)


class AttnMgr:
    def __init__(self, pool, bs):
        self.pool, self.block_size, self.req_to_blocks = pool, bs, defaultdict(list)

    def need(self, rid, ntok):
        return max(0, -(-ntok // self.block_size) - len(self.req_to_blocks[rid]))

    def alloc(self, rid, ntok):
        self.req_to_blocks[rid] += self.pool.get_new_blocks(self.need(rid, ntok))

    def pop_blocks_for_free(self, rid):
        return self.req_to_blocks.pop(rid, [])


FullAttentionManager = AttnMgr


class MambaManager(AttnMgr):
    mamba_cache_mode = 'none'

    def __init__(self, pool):
        super().__init__(pool, 10 ** 9)

    def need(self, rid, ntok):
        return max(0, 1 - len(self.req_to_blocks[rid]))


BS = 1696
stkm = types.ModuleType('vllm.v1.core.single_type_kv_cache_manager')
stkm.MambaManager, stkm.FullAttentionManager = MambaManager, FullAttentionManager
stkm.CircularBufferManager = type('CircularBufferManager', (AttnMgr,), {})
for _n in ('vllm', 'vllm.v1', 'vllm.v1.core'):
    sys.modules[_n] = types.ModuleType(_n)
sys.modules['vllm.v1.core.single_type_kv_cache_manager'] = stkm


class Coord:
    def __init__(self, mgrs):
        self.single_type_managers = mgrs


class KVM:
    def __init__(self, pool, mgrs):
        self.block_pool, self.coordinator = pool, Coord(mgrs)

    def allocate_slots(self, request, num_new_tokens, **kw):
        tot = request.nc + num_new_tokens
        need = sum(m.need(request.request_id, tot) for m in self.coordinator.single_type_managers)
        if need > self.block_pool.get_num_free_blocks():
            return None
        for m in self.coordinator.single_type_managers:
            m.alloc(request.request_id, tot)
        return True


class Status:
    def __init__(self, name):
        self.name = name


class SP:
    def __init__(self, extra=None, plp=None):
        self.extra_args, self.prompt_logprobs = extra, plp


class Req:
    def __init__(self, rid, prompt, extra=None, plp=None):
        self.request_id, self.prompt_token_ids = rid, list(prompt)
        self.output_token_ids, self.num_computed_tokens = [], 0
        self.num_output_placeholders, self.num_preemptions = 0, 0
        self.status, self.sampling_params = Status('WAITING'), SP(extra, plp)
        self.nc = 0
        self.num_prompt_tokens = len(prompt)     # R13 P1：prefill/解码判定用


class Cfg:
    pass


class Scheduler:
    def __init__(self, pool, mgrs):
        self.cache_config = Cfg()
        self.cache_config.enable_prefix_caching = False
        self.vllm_config = Cfg()
        self.vllm_config.parallel_config = Cfg()
        self.vllm_config.parallel_config.tensor_parallel_size = 1
        self.scheduler_config = Cfg()
        self.scheduler_config.async_scheduling = True
        self.connector = None
        self.kv_cache_manager = KVM(pool, mgrs)
        self.requests = {}          # R13 P1：schedule 后判 prefill 用（真实调度器本来就有）
        self._out = None            # 本文件让 schedule 返回构造的调度输出（测 prefill 前等预写回）

    def _get_local_prefix_cache_hit(self, request):
        return ([], 0, 0, False)

    def _reserve_prefill_lookahead(self, request, num_computed_tokens, num_new_tokens):
        return num_new_tokens

    def _free_request_blocks(self, request):
        for m in self.kv_cache_manager.coordinator.single_type_managers:
            self.kv_cache_manager.block_pool.free_blocks(reversed(m.pop_blocks_for_free(request.request_id)))

    def schedule(self):
        out, self._out = self._out, None
        return out


class NewReq:
    def __init__(self, rid, block_ids, nc, prompt_len=0):
        self.req_id, self.block_ids, self.num_computed_tokens = rid, block_ids, nc
        self.prompt_token_ids = [0] * int(prompt_len or 0)   # R13 P1b：worker 判 prefill 用长度


class Cached:
    def __init__(self):
        self.req_ids, self.num_computed_tokens = [], []


class SO:
    def __init__(self):
        self.scheduled_new_reqs, self.scheduled_cached_reqs, self.num_scheduled_tokens = [], Cached(), {}


class Runner:
    def __init__(self):
        self.copies = []

    def execute_model(self, scheduler_output=None):
        return 'out'


class Buf:
    """极简"主机张量"：一块数据的值（不需要 numpy/torch）。"""

    def __init__(self, vals):
        self.v = list(vals)

    def numel(self):
        return len(self.v)

    def element_size(self):
        return 4


R8._DISK_BUF_FACTORY = Buf          # rt6d：NVMe 读回按 (8 字节 double) 重建自测缓冲


class Row:
    def __init__(self, m, i):
        self.m, self.i = m, i

    def numel(self):
        return len(self.m.rows[self.i])

    def element_size(self):
        return 4

    def copy_(self, other):
        self.m.rows[self.i] = list(other.v if isinstance(other, Buf) else other.m.rows[other.i])

    def clone(self):
        return Buf(self.m.rows[self.i])


class Mat:
    def __init__(self, nblk, cols, seed):
        self.cols = cols
        self.rows = [[float((seed * 131 + b * 17 + i * 7) % 1009) / 8.0 for i in range(cols)] for b in range(nblk)]

    def __getitem__(self, i):
        return Row(self, i)


class Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


# ---------------------------------------------------------------- 假搬运层（可控制完成时机）
def group_tensors(runner, gid):
    return R8._group_tensors(runner, gid)


class FakeXfer:
    def __init__(self, runner):
        self.runner = runner
        self.pending = []
        self.checks = []                     # H2D 拷贝后立刻比较（逐位）
        self.n = {'off': 0, 'res': 0, 'bytes_off': 0, 'bytes_res': 0}

    def bytes_of(self, gid, bid):
        return sum(t[R8._bid(bid)].numel() * t[R8._bid(bid)].element_size() for t in group_tensors(self.runner, gid))

    def offload(self, ops, arena, tag='', **kw):
        items = []
        for gid, bid in ops:
            nb = self.bytes_of(gid, bid)
            slot = arena.alloc(nb, tag='%s g%d' % (tag, gid))
            if slot is None:
                for _g, s, _b in items:
                    arena.free(s)
                return None
            slot['buf'] = [t[R8._bid(bid)].clone() for t in group_tensors(self.runner, gid)]
            items.append((gid, slot, bid))
            self.n['off'] += 1
            self.n['bytes_off'] += nb
        h = {'items': items, 'ev': None, 'done': False, 'kind': 'off'}
        self.pending.append(h)
        return h

    def restore_host(self, items, arena, tag='', **kw):
        for gid, slot, dst in items:
            ts = group_tensors(self.runner, gid)
            for t, buf in zip(ts, slot['buf']):
                t[R8._bid(dst)].copy_(buf)
                self.checks.append(list(t[R8._bid(dst)].m.rows[R8._bid(dst)]) == list(buf.v))
            self.n['res'] += 1
            self.n['bytes_res'] += slot['bytes']
        return {'items': list(items), 'ev': None, 'done': True, 'kind': 'res'}

    def done(self, h):
        return h is None or h.get('done', True)

    def wait(self, h):
        return None

    def sync(self, h):
        if h is not None:
            h['done'] = True

    def verify_off(self, h):
        return 0

    def complete(self):
        for h in self.pending:
            h['done'] = True
        self.pending = []


# ---------------------------------------------------------------- 装钩子
sched_mod = types.ModuleType('fake_sched'); sched_mod.Scheduler = Scheduler
kvm_mod = types.ModuleType('fake_kvm'); kvm_mod.KVCacheManager = KVM
run_mod = types.ModuleType('fake_runner'); run_mod.GPUModelRunner = Runner
R8.on_scheduler_module(sched_mod)
R8.on_kv_manager_module(kvm_mod)
R8.on_runner_module(run_mod)

POOL = Pool(500)
MGRS = [MambaManager(POOL) for _ in range(4)] + [AttnMgr(POOL, BS)]
STATE = {0, 1, 2, 3}
S = Scheduler(POOL, MGRS)
RUN = Runner()

# 每组一个矩阵，块内容各不同（搬运逐位比较用）
NB = len(POOL.all) + 4
TENS = {g: Mat(NB, 64, g + 1) for g in range(5)}
RUN.kv_cache_config = Obj(kv_cache_groups=[Obj(layer_names=['l%d' % g]) for g in range(5)])
RUN.vllm_config = Obj(compilation_config=Obj(static_forward_context={'l%d' % g: Obj(kv_cache=TENS[g]) for g in range(5)}))

XF = FakeXfer(RUN)
R8.CORE.xfer = XF
R8.CORE.arena = R8.HostArena(2 * 2 ** 20, 2 ** 20)       # 2 MiB pinned + 1 MiB pageable（合成张量够用）
R8.CORE.disable_disk()                                   # 前面的 P1 用例按无盘口径；4f 再显式开
R8._RUN['self'] = RUN


def _copy_groups(runner, ops, tag=''):
    """r8_park._copy_groups 的 CPU 版（本文件不依赖 torch；语义相同：t[dst] = t[src]）。"""
    nb = 0
    for gid, s, d in ops:
        for t in group_tensors(runner, gid):
            t[R8._bid(d)].copy_(t[R8._bid(s)])
            nb += t[R8._bid(d)].numel() * t[R8._bid(d)].element_size()
    return nb


R8._copy_groups = _copy_groups

TT, NL, TH = R8.TURN_TOKEN, R8.NL_TOKEN, R8.THINK_TOKEN
check(R8.MULTI and R8.CORE.multi and R8.CORE.sessions == {}, '配置：MULTI=1、CORE.multi、多会话表为空')
check(abs(R8.HOST_PIN_GB - 4.0) < 1e-9 and abs(R8.HOST_PAGE_GB - 4.0) < 1e-9,
      '主机预算 env：PAITON_FN_R8_HOST_PIN_GB=%.1f PAITON_FN_R8_HOST_PAGE_GB=%.1f（本文件显式 4+4）' % (
          R8.HOST_PIN_GB, R8.HOST_PAGE_GB))
check(R8.SLAB_V2,
      '滑动开关：SLAB_V2 默认开（=0 回到 rt4；本文件显式设了 HOST_PAGE_GB=4 供旧用例）')
check(R8.SLAB_OVERFLOW == 'evict' and R8.SLAB_KEEP_IN_SLAB,
      '平板满策略默认 evict：SLAB_OVERFLOW=%s、禁止平板外 pinned（=alloc 才回 rt5 旧行为）' % (
          R8.SLAB_OVERFLOW))

# 4e1) R14 rt5：HOST_PIN_GB=auto → vstra_budget.plan() 的 c3_slab_gib；显式数字只当上限；
#      模块缺失退回 rt4（4+4）。用假模块覆盖不同拓扑，不需要真的 vstra_budget。
class _FakeVB:
    def __init__(self, slab=5.0, snaps=None, name=''):
        self.slab, self.calls, self.SNAP = slab, [], snaps
        self.name = name

    def plan(self, **kw):
        self.calls.append(kw)
        return {'c3_slab_gib': self.slab, 'F_judge': 8.0, 'optional_total': 8.8,
                'fallbacks': []}

    def node_plan(self, pool_layers=0, layer_gib=1.0, xcode_gib=0.0, snap=None, **kw):
        s = snap if snap is not None else self.SNAP
        self.calls.append({'node_plan': True, 'pool_layers': pool_layers})
        if not isinstance(s, dict):
            return {'single': True, 'reason': 'no-snap'}
        nodes = s.get('nodes') or []
        allowed = s.get('allowed_nodes')
        out, avail = {}, []
        for i, nd in enumerate(nodes):
            if not isinstance(nd, dict) or nd.get('allowed') is False:
                continue
            if isinstance(allowed, (list, tuple, set)) and i not in allowed:
                continue
            v = R8._node_avail_gib(nd)
            out[i] = {'remain_gib': v, 'avail_gib': v, 'total_gib': v, 'cores': 0}
            avail.append(i)
        if len(out) < 2:
            return {'single': True, 'reason': 'nodes<%d' % len(out)}
        return {'single': False, 'nodes': out, 'target_node': avail[0]}


_orig_vb = R8._VBUDGET
try:
    _f1 = _FakeVB(5.0)
    _pin, _page, _bi = R8.resolve_host_budget(
        env={'PAITON_FN_R8_HOST_PIN_GB': 'auto', 'PAITON_FN_BUDGET_POOL_GB': '34.0'}, vb=_f1)
    check(_pin == 5.0 and _page == 0.0 and abs(_bi['delta']) < 1e-9
          and _f1.calls and _f1.calls[0]['pool_gib'] == 34.0 and _f1.calls[0]['vision'] is False
          and 'c3_slab=5.00' in _bi['basis'] and not _bi['fallback'],
          'auto 平板 34G 单路拓扑：要求=5.00 给=5.00 差=0（page=0，plan 参数 pool=34 vision=False）')
    _f2 = _FakeVB(3.0)
    _pin2, _page2, _bi2 = R8.resolve_host_budget(
        env={'PAITON_FN_R8_HOST_PIN_GB': '8', 'PAITON_FN_BUDGET_POOL_GB': '34.0'}, vb=_f2)
    check(_pin2 == 3.0 and abs(_bi2['req'] - 8.0) < 1e-9 and abs(_bi2['delta'] - 5.0) < 1e-9,
          'auto 平板 64G 双路紧凑拓扑：要求=8.00 给=3.00 差=5.00（显式 8 只当上限）')
    _f3 = _FakeVB(6.5)
    _pin3, _, _bi3 = R8.resolve_host_budget(
        env={'PAITON_FN_R8_HOST_PIN_GB': '4', 'PAITON_FN_VIT_HOST': '1'}, vb=_f3)
    check(_pin3 == 4.0 and _f3.calls[0]['vision'] is True,
          'auto 平板 + 识图（VIT_HOST=1）：给=4.00（显式上限 4），plan vision=True')
    R8._VBUDGET = None   # 大脑修：真正模拟"模块缺失"（vb=None 表示用全局模块；VM 上模块存在时原写法前提不成立）
    _pin4, _page4, _bi4 = R8.resolve_host_budget(
        env={'PAITON_FN_R8_HOST_PIN_GB': 'auto'}, vb=None)
    check(_pin4 == 4.0 and _page4 == 4.0 and _bi4['fallback'],
          'vstra_budget 缺失：退回 rt4 原行为 4+4 且 fallback=1')
    _pin5, _page5, _bi5 = R8.resolve_host_budget(
        env={'PAITON_FN_R8_HOST_PIN_GB': '6', 'PAITON_FN_R8_HOST_PAGE_GB': '0'}, vb=None)
    check(_pin5 == 6.0 and _page5 == 0.0 and _bi5['fallback'],
          'vstra_budget 缺失 + 显式 PIN=6/PAGE=0：按显式值（显式 PAGE=0 不被 rt4 默认 4 覆盖）')
finally:
    R8._VBUDGET = _orig_vb
# 4e1b) 启动行：R14 BUDGET 与覆盖层同组字段 + C3 主机热层 节点/可停车段数
try:
    _fb = _FakeVB(5.0)
    R8._VBUDGET = _fb
    R8.POOL_PREALLOC = False
    _oldpin = os.environ.get('PAITON_FN_R8_HOST_PIN_GB')
    os.environ['PAITON_FN_R8_HOST_PIN_GB'] = 'auto'
    _capb = io.StringIO()
    with contextlib.redirect_stderr(_capb):
        _cb = R8.R8Core([], lambda n: None, lambda b: None, lambda: 0, multi=True)
    if _oldpin is None:
        os.environ.pop('PAITON_FN_R8_HOST_PIN_GB', None)
    else:
        os.environ['PAITON_FN_R8_HOST_PIN_GB'] = _oldpin
    _lb = _capb.getvalue().splitlines()
    _bl = [x for x in _lb if 'R14 BUDGET' in x]
    _hl = [x for x in _lb if 'C3 主机热层 要求=' in x]
    check(_bl and all(k in _bl[-1] for k in (
        'pool=', 'engine_other=', 'F_judge=', 'F_plan=', 'optional_total=', 'vision_gib=',
        'nvme_gib=', 'c3_slab_gib=5.00', 'page_gib=', 'fallbacks=', 'notes=')),
        '启动行：R14 BUDGET 字段与覆盖层同组（%s）' % ((_bl or ['无'])[-1][:180],))
    check(_hl and '节点=' in _hl[-1] and '可停车段数=3' in _hl[-1]
          and '按单段 32K 实测 1.35 GiB 估' in _hl[-1],
          '启动行：C3 主机热层 节点=… 可停车段数=floor(5.0/1.35)=3（%s）' % (
              (_hl or ['无'])[-1][:200],))
finally:
    R8._VBUDGET = _orig_vb
# 放置：>=2 个可用节点取余量最大的；单节点不绑（与 §10 框架原则一致）
_nd2, _why2 = R8.budget_slab_node(vb=_FakeVB(snaps={'nodes': [
    {'avail_gib': 1.0}, {'free_gib': 20.0, 'file_gib': 2.0, 'shmem_gib': 0.5}]}))
check(_nd2 == 1 and 'remain' in _why2,
      '平板放置：双节点选规划后余量最大 node1（%.1f GiB；%s）' % (21.5, _why2))
_nd1, _why1 = R8.budget_slab_node(vb=_FakeVB(snaps={'nodes': [{'avail_gib': 9.0}]}))
check(_nd1 is None and 'single' in _why1, '平板放置：单节点 → 不 mbind（%s）' % _why1)
_nd0, _why0 = R8.budget_slab_node(vb=_FakeVB(snaps={'nodes': [
    {'avail_gib': 9.0}, {'avail_gib': 1.0}], 'allowed_nodes': [0]}))
check(_nd0 is None, '平板放置：cpuset 只允许 1 个节点 → 不 mbind（%s）' % _why0)

check(R8.CORE.arena.cap('pinned') == 2 * 2 ** 20 and R8.CORE.arena.cap('pageable') == 2 ** 20,
      'arena 两段容量按构造值：pinned %d 字节 pageable %d 字节' % (
          R8.CORE.arena.cap('pinned'), R8.CORE.arena.cap('pageable')))
_t, _a = R8.meminfo()
check(_t is None or _a is not None, 'meminfo：MemTotal=%s MiB MemAvailable=%s MiB（启动日志会打）' % (_t, _a))
check(not R8.CORE.plans and not any(c['snap'] for c in R8.CORE.plans.values()),
      'SNAP=0/CASE_A=0：计划里没有快照（MULTI 强制关快照）')


def held_blocks():
    return sum(len(v) for m in MGRS for v in m.req_to_blocks.values())


def parked_blocks():
    n = 0
    for s in R8.CORE.sessions.values():
        if s.blocks:
            n += sum(len(g) for g in s.blocks)
        for c in (s.ckpts or ()):
            if not c.get('skey'):
                n += len(c.get('blocks') or ())
    for sh in R8.CORE.shared.values():
        n += len(sh.get('blocks') or ())
    return n


def _all_refs():
    ids = {b.block_id for b in POOL.free}
    for m in MGRS:
        for v in m.req_to_blocks.values():
            ids |= {b.block_id for b in v}
    for s in R8.CORE.sessions.values():
        if s.blocks:
            for g in s.blocks:
                ids |= {b.block_id for b in g}
        for c in (s.ckpts or ()):
            ids |= {b.block_id for b in (c.get('blocks') or {}).values()}
    for sh in R8.CORE.shared.values():
        ids |= {b.block_id for b in (sh.get('blocks') or {}).values()}
    for p in R8.CORE.plans.values():
        for cc in p.get('ckpts', ()):
            ids |= {b.block_id for b in (cc.get('dst') or {}).values()}
    for e in R8.CORE.restore.values():
        ids |= {b.block_id for b in e[1]}
    ids |= {b.block_id for b in R8.CORE.deferred}
    for lst in R8.CORE.inherit.values():                 # R14：命中时保留、还没并进新停车的检查点
        for c in lst:
            ids |= {b.block_id for b in (c.get('blocks') or {}).values()}
    return ids


def conserve(tag):
    c = R8.CORE
    plans = sum(len(cc.get('dst') or ()) for p in c.plans.values() for cc in p.get('ckpts', ()))
    inherit = sum(len(cc.get('blocks') or {}) for lst in c.inherit.values() for cc in lst)
    rest = sum(len(e[1]) for e in c.restore.values()) + len(c.deferred) + inherit
    tot = len(POOL.free) + held_blocks() + parked_blocks() + plans + rest
    check(tot == len(POOL.all), '%s：块守恒 free %d + 请求 %d + 停车 %d + 计划 %d + 待还 %d = %d / %d%s' % (
        tag, len(POOL.free), held_blocks(), parked_blocks(), plans, rest, tot, len(POOL.all),
        '' if tot == len(POOL.all) else ' 缺 %s' % sorted({b.block_id for b in POOL.all} - _all_refs())))
    check(all(b.ref_cnt >= 0 for b in POOL.all), '%s：引用计数都 >= 0' % tag)
    # 主机槽：没有游离槽（每个槽都被某个会话/共享锚点引用或处于待搬运）
    check(all(s.get('refs', 0) >= 1 for s in c.arena.slots.values()), '%s：主机槽引用计数都 >= 1' % tag)


def conv(n_body, seed, tail_extra=None):
    body = [(seed * 7919 + i * 31) % 240000 + 10 for i in range(n_body)]
    return body + [TT, 77, 10, TH, NL] + list(tail_extra or [])


def conv_end(n_body, seed, extra=None):
    """与生产 dsh 提示词同形：auto=end（K=P），最后一个 turn 在 P-5（末尾 5 行 → 免切）。"""
    body = [(seed * 7919 + i * 31) % 240000 + 10 for i in range(n_body)]
    return body + [TT, 77, 10, TH, 20] + list(extra or [])


def run_request(req, gen, finish='FINISHED_STOPPED', placeholders=0, abort_before=False):
    S.schedule()
    r = S._get_local_prefix_cache_hit(req)
    n = r[1]
    req.nc = n
    if abort_before:
        req.status = Status('FINISHED_ABORTED')
        S._free_request_blocks(req)
        return n, []
    P = len(req.prompt_token_ids)
    nc, chunks, first = n, [], True
    while nc < P:
        k = S._reserve_prefill_lookahead(req, nc, min(16384, P - nc))
        req.nc = nc
        if S.kv_cache_manager.allocate_slots(req, k) is None:
            raise RuntimeError('allocate failed')
        so = SO()
        if first:
            bids = tuple([b.block_id for b in m.req_to_blocks[req.request_id]] for m in MGRS)
            so.scheduled_new_reqs.append(NewReq(req.request_id, bids, nc))
            first = False
        else:
            so.scheduled_cached_reqs.req_ids.append(req.request_id)
            so.scheduled_cached_reqs.num_computed_tokens.append(nc)
        so.num_scheduled_tokens = {req.request_id: k}
        RUN.execute_model(so)
        chunks.append(k)
        nc += k
        S.schedule()
    req.output_token_ids = list(gen)
    req.num_computed_tokens = P + len(gen) - 1 + placeholders
    req.num_output_placeholders = placeholders
    req.status = Status(finish)
    S._free_request_blocks(req)
    return n, chunks


def sess_of(rid_contains):
    for s in R8.CORE.sessions.values():
        if rid_contains in str(s.rid):
            return s
    return None


def settle():
    """把预写回推到稳态：完成事件 + 一次 schedule（step_begin 里 _reap_host 收尾，不动显存）。"""
    XF.complete()
    S.schedule()
    XF.complete()
    S.schedule()


def drop_admit(rid, blocks):
    """把一次直接调 _admit_multi 得到的块/待还块/计划全部还池（仿"请求还没上就结束"）。"""
    pl = R8.CORE.plans.pop(rid, None)
    if pl is not None:
        R8.CORE._free_plan(pl)
    ent = R8.CORE.restore.pop(rid, None)
    if ent is not None:
        R8.CORE.pool_free(ent[1])
    if blocks:
        R8.CORE.pool_free([b for g in blocks for b in g])
    R8.CORE.installed.pop(rid, None)


# 1) 预写回（R12 §12）：停车即开始异步 D2H，显存块保留；完成后命中直接用显存那份（不换回）
AG = [g for g, (k, _) in enumerate(R8.CORE.kinds) if k == 'attn'][0]
pA = conv(9000, 1)
_cap1 = io.StringIO()
with contextlib.redirect_stderr(_cap1):
    nA, chA = run_request(Req('A1', pA), gen=[5, 248046], placeholders=1)
sA = sess_of('A1')
check(nA == 0 and sA is not None and sA.vram and sA.state == 'PARKED',
      'A 停车：sid=%s 留在 VRAM（PARKED）' % (sA and sA.sid))
check(sA is not None and sA.pre and sA.pre_ev is not None and not sA.host_ready,
      '停车立刻开始预写回（在途：pre=%s host_ready=%s）' % (sA and sA.pre, sA and sA.host_ready))
check(('C3 预写回 sid=%s 开始' % (sA.sid if sA else -1)) in _cap1.getvalue(),
      '日志：C3 预写回 sid=… 开始（%s）' % (
          [x for x in _cap1.getvalue().splitlines() if 'C3 预写回' in x][-1:] or '无'))
conserve('A 停车（预写回在途）后')

_cap2 = io.StringIO()
with contextlib.redirect_stderr(_cap2):
    XF.complete()
    S.schedule()                                   # step_begin：非阻塞 reap（不动显存）
check(sA.host_ready and not sA.pre and sA.vram and sA.host_kv is not None,
      '预写回完成：host_ready=True、显存保留（vram=%s，%d 段 attn 主机槽）' % (
          sA.vram, len((sA.host_kv or {}).get(AG, []))))
check(('C3 预写回 sid=%s 完成 耗时=' % sA.sid) in _cap2.getvalue(),
      '日志：C3 预写回 sid=… 完成 耗时=…ms（%s）' % (
          [x for x in _cap2.getvalue().splitlines() if '完成' in x][-1:] or '无'))
conserve('预写回完成后')

# 1a) 预写回完成后命中：用显存那份，不换回（没有 H2D restore）
contA = list(pA) + [5, 248046, 10, TT, 91, 10] + list(range(30, 90))
h = R8.CORE._match_multi(contA)
check(h is not None and h[2] is sA and sA.vram,
      '预写回完成后 A 仍在显存、可命中（n=%s）' % (h and h[1]))
_res0 = XF.n['res']
_cap3 = io.StringIO()
with contextlib.redirect_stderr(_cap3):
    nA2, _ = run_request(Req('A2', contA, extra={'r8_resume': 1}), gen=[7, 248046], placeholders=1)
sA2 = sess_of('A2')
check(nA2 == h[1] and XF.n['res'] == _res0,
      '命中直接用显存那份（n=%d；H2D 恢复次数 %d→%d，没有换回）' % (nA2, _res0, XF.n['res']))
check(sA2 is not None and sA2.sid != sA.sid and sA2.pre and not sA2.host_ready,
      '命中后会话再次停车 → 重新预写回（新 sid=%s，pre=%s）' % (
          sA2 and sA2.sid, sA2 and sA2.pre))
_cap3b = io.StringIO()
with contextlib.redirect_stderr(_cap3b):
    XF.complete()
    S.schedule()
check(sA2.host_ready and sA2.vram,
      '重新预写回完成（sid=%s host_ready、显存保留）' % sA2.sid)
conserve('命中 + 重新预写回后')

# 1b) 预写回完成后不命中、需要显存 → 零拷贝还块（副本=已完成，等待 0ms）
_free0 = R8.CORE.pool_free_count()
_pbig = [(123 + (i % 97)) for i in range((_free0 + 8) * BS)]
_c0 = dict(R8.CORE.c)
_cap4 = io.StringIO()
with contextlib.redirect_stderr(_cap4):
    R8.CORE.on_admit('Bbig', _pbig, {'plp': False, 'resume': 0, 'park': 0})
check(not sA2.vram and sA2.host_ready and sA2.state == 'PARKED',
      '需要显存：副本已完成的会话直接还块（vram=False，仍 PARKED）')
check(R8.CORE.c['rel_ready'] == _c0['rel_ready'] + 1 and R8.CORE.c['rel_wait'] == _c0['rel_wait'],
      '零拷贝：rel_ready %d→%d、rel_wait 不变（%d）' % (
          _c0['rel_ready'], R8.CORE.c['rel_ready'], R8.CORE.c['rel_wait']))
check(R8.CORE.pool_free_count() > _free0,
      '释放显存后空闲块增加：%d → %d' % (_free0, R8.CORE.pool_free_count()))
check(('C3 释放显存 sid=%s 副本=已完成 等待=0.0ms' % sA2.sid) in _cap4.getvalue(),
      '日志：C3 释放显存 sid=… 副本=已完成 等待=0.0ms（%s）' % (
          [x for x in _cap4.getvalue().splitlines() if '释放显存' in x][-1:] or '无'))
drop_admit('Bbig', None)
conserve('零拷贝还块后')

# 1b2) 已在主机副本里的会话仍能从主机恢复（预写回的 host_kv / ck['host'] 有效，逐位相同）
contA2 = list(sA2.tokens[:sA2.ckpts[0]['K'] + 1]) + [TT, 66, 66] + list(range(200, 230))
h3 = R8.CORE._match_multi(contA2)
check(h3 is not None and h3[2] is sA2 and not sA2.vram,
      '还块后的会话仍可命中（走主机，n=%s）' % (h3 and h3[1]))
XF.checks = []
nA3, _ = run_request(Req('A3', contA2, extra={'r8_resume': 1}), gen=[8, 248046], placeholders=1)
check(nA3 == h3[1] and XF.checks and all(XF.checks),
      '从主机恢复 A2：n=%d，%d 个 H2D 拷贝逐位相同' % (nA3, len(XF.checks)))
conserve('主机恢复后')
settle()                                   # 让 A3 的预写回也收尾，免得混进下一个"在途"用例

# 1c) 预写回在途、需要显存 → 只等剩下那部分（副本=等待，记等待毫秒）
pC = conv(9000, 31)
_cap5 = io.StringIO()
with contextlib.redirect_stderr(_cap5):
    run_request(Req('C1', pC), gen=[1, 248046], placeholders=1)
sC = sess_of('C1')
check(sC is not None and sC.pre and sC.vram, 'C 停车：预写回在途（sid=%s）' % (sC and sC.sid))
_free1 = R8.CORE.pool_free_count()
_pbig2 = [(211 + (i % 89)) for i in range((_free1 + 8) * BS)]
_c1 = dict(R8.CORE.c)
_cap5b = io.StringIO()
with contextlib.redirect_stderr(_cap5b):
    R8.CORE.on_admit('Cbig', _pbig2, {'plp': False, 'resume': 0, 'park': 0})
check(not sC.pre and sC.host_ready and not sC.vram,
      '在途需要显存：等事件完成后还块（host_ready=True、vram=False）')
check(R8.CORE.c['rel_wait'] == _c1['rel_wait'] + 1 and R8.CORE.c['rel_wait_ms'] >= _c1['rel_wait_ms'],
      'rel_wait +1（%d），等待毫秒已记录（%.3f）' % (R8.CORE.c['rel_wait'], R8.CORE.c['rel_wait_ms']))
check(re.search(r'C3 释放显存 sid=%d 副本=等待 等待=[0-9.]+ms' % sC.sid, _cap5b.getvalue()) is not None,
      '日志：C3 释放显存 sid=… 副本=等待 等待=…ms（%s）' % (
          [x for x in _cap5b.getvalue().splitlines() if '释放显存' in x][-1:] or '无'))
drop_admit('Cbig', None)
conserve('等待完成后')

# 1d) 主机预算不够：先按跨层 LRU 淘汰；仍不够就不预写回（留在显存，冷算兜底）
def reset_all():
    while R8.CORE.sessions:
        R8.CORE._drop_session(next(iter(R8.CORE.sessions.values())), 'probe reset')
    for _rid in list(R8.CORE.inherit):        # R14：请求提前结束时遗留的继承检查点
        R8.CORE._inherit_free(_rid)
    XF.complete()                     # 先让搬运中的 dead 会话还块，再清共享表
    S.schedule()
    for k in list(R8.CORE.shared):
        sh = R8.CORE.shared.pop(k)
        for slot in (sh.get('host') or {}).values():
            R8.CORE.arena.free(slot)
        for bl in (sh.get('blocks'), sh.get('_dead_blocks')):
            for b in (bl or {}).values():
                R8.CORE.pool_free([b])
        sh['host'], sh['blocks'], sh['_dead_blocks'] = None, {}, {}


reset_all()
R8.CORE.arena = R8.HostArena(2 ** 20, 2 ** 20)        # 先量一个 9K 会话要多少主机字节
run_request(Req('E0', conv(9000, 50)), gen=[1, 248046], placeholders=1)
settle()
_one = sess_of('E0').bytes if sess_of('E0') else 0
check(_one > 0, '预算不够预备：一个 9K 会话的主机字节 = %d' % _one)
reset_all()
R8.CORE.arena = R8.HostArena(int(_one * 1.5), 0)      # 只装得下 1.5 个会话
ev0 = R8.CORE.c['host_evict']
for i in range(3):
    run_request(Req('E%d' % i, conv(9000, 50 + i)), gen=[1, 248046], placeholders=1)
    settle()
check(R8.CORE.c['host_evict'] > ev0,
      '预算不够：先按跨层 LRU 淘汰（host_evict %d→%d）' % (ev0, R8.CORE.c['host_evict']))
e0 = sess_of('E0')
check(e0 is None or e0.state != 'PARKED' or e0.pins, 'E0 已被淘汰或不再可命中（%s）' % (
    'gone' if e0 is None else e0.state))
n_back, _ = run_request(Req('E0b', list(conv(9000, 50)) + [TT, 5, 5]), gen=[1, 248046])
check(n_back == 0, '淘汰后回来：miss、冷算（n=%d）' % n_back)
conserve('预算淘汰后')

reset_all()
R8.CORE.arena = R8.HostArena(1024, 0)                # 一个会话都装不下
_c2 = dict(R8.CORE.c)
_cap6 = io.StringIO()
with contextlib.redirect_stderr(_cap6):
    run_request(Req('F1', conv(9000, 55)), gen=[1, 248046], placeholders=1)
sF = sess_of('F1')
check(sF is not None and sF.vram and not sF.pre and not sF.host_ready,
      '预算仍不够：不预写回（留在显存；pre=%s host_ready=%s）' % (
          sF and sF.pre, sF and sF.host_ready))
check(R8.CORE.c['pre_refuse'] == _c2['pre_refuse'] + 1,
      'pre_refuse +1（%d）' % R8.CORE.c['pre_refuse'])
check(('C3 预写回 sid=%s 放弃' % (sF.sid if sF else -1)) in _cap6.getvalue(),
      '日志：C3 预写回 sid=… 放弃（不预写回）')
reset_all()
R8.CORE.arena = R8.HostArena(4 * 2 ** 20, 2 ** 20)   # 后面的共享/计时用例要够用的主机预算
conserve('不预写回后')

# 2b) 首轮开销（2026-12-02）：单检查点对照臂不加共享锚点；16K 的 shared 与 auto 合并
_p16 = [(13 * 7919 + i * 31) % 240000 + 10 for i in range(16434)]
_ks1 = R8.ckpt_positions(_p16, n=1, shared=3)
check([nm for nm, _ in _ks1] == ['auto'], 'r8_ckpts=1：不加共享锚点（PP16K 单检查点对照臂不再被污染）：%s' % (_ks1,))
_ks3 = R8.ckpt_positions(_p16, n=3, shared=3)
check(len(_ks3) == 1 and _ks3[0][0] == 'shared@16384',
      '16K r8_ckpts=3：shared@16384 与 auto(=end, +10) 相差 <=CKPT_TAIL → 合并成 1 个：%s' % (_ks3,))
_st0 = dict(R8.STAT)
R8.CORE._match_multi(_p16)
check(R8.STAT['match'] == _st0['match'] + 1, '匹配计数值得动（诊断计数）')
_st = dict(R8.STAT)
n_np, _ch = run_request(Req('NP0', _p16, extra={'r8_park': 0}), gen=[1])
check(n_np == 0 and R8.STAT == _st, 'MULTI=1 r8_park=0：不扫会话/锚点、不哈希（不停车请求不做共享工作）')

# 3) 跨会话共享锚点：同一 16384 token 开头、不同结尾
BODY = 16384
q1 = [(11 * 7919 + i * 31) % 240000 + 10 for i in range(BODY)]
pS1 = q1 + [TT, 77, 10, TH, NL] + [800 + i for i in range(120)]
pS2 = q1 + [TT, 78, 10, TH, NL] + [900 + i for i in range(80)]
run_request(Req('S1', pS1), gen=[1, 248046], placeholders=1)
s1 = sess_of('S1')
ks = [(c['name'], c['K']) for c in (s1.ckpts or ())]
sh = [k for k, v in R8.CORE.shared.items() if v.get('owner') == s1.sid]
check(s1 is not None and any(nm.startswith('shared@') for nm, _ in ks) and sh,
      'S1 拍到共享锚点：Ks=%s，表内 %d 个' % (ks, len(sh)))
sh_ks = [k for nm, k in ks if nm.startswith('shared@')]
check(bool(sh_ks) and all(k % R8.NAT_MAX == 0 or len(pS1) - k <= R8.CKPT_TAIL for k in sh_ks),
      '共享锚点只落在免切位置（自然步 %d 的倍数 / 末尾 %d 行）：%s' % (R8.NAT_MAX, R8.CKPT_TAIL, sh_ks))
Ksh = R8.CORE.shared[sh[0]]['K'] if sh else 0
check(Ksh == 16384, '共享锚点 K=%d（≥16K 开头）' % Ksh)
XF.checks = []
nS2, _ = run_request(Req('S2', pS2, extra={'r8_resume': 1}), gen=[2, 248046], placeholders=1)
s2 = sess_of('S2')
check(nS2 == Ksh, 'S2 命中共享锚点：n=%d（K=%d），重算 %d' % (nS2, Ksh, len(pS2) - nS2))
check(R8.CORE.c['shared_hit'] >= 1, '计数 shared_hit=%d' % R8.CORE.c['shared_hit'])
check(s1.sid in R8.CORE.sessions and s1.state in ('PARKED', 'PARKING'),
      '共享锚点不消耗源会话（S1 仍在表内，state=%s）' % (s1.state if s1.sid in R8.CORE.sessions else 'gone'))
if R8.CORE.shared[sh[0]].get('host'):
    check(XF.checks and all(XF.checks), '共享锚点恢复逐位：%d 个 H2D 拷贝全部相同' % len(XF.checks))
else:
    check(len(XF.checks) == 0 or all(XF.checks), '共享锚点 state 从 VRAM 块设备内拷贝（H2D 检查 %d 个）' % len(XF.checks))
conserve('共享锚点续算后')

# 4b) 跨层 LRU（R12 §8.1）：pinned 层的老会话与 pageable 层的新会话并存，预算不够时**先淘汰老的**。
#     旧实现按 tier_of 排序（pageable 先走），cf1 实测被淘汰的是最新的 sid=5/6，最老的 sid=1 一直留着。
#     P1b 的 PF_WAIT=1 只走 pinned（不再有跨层拆分），所以这一节和 4c 按 PF_WAIT=0（= c3fix2 原样）测。
R8.PF_WAIT = False
reset_all()
R8.CORE.arena = R8.HostArena(2 ** 20, 2 ** 20)     # 先给大场地：量一个 9K 会话要多少主机字节
run_request(Req('L0a', conv(9000, 61)), gen=[1, 248046], placeholders=1)
run_request(Req('L0b', conv(9000, 62)), gen=[1, 248046], placeholders=1)
settle()
_one = sess_of('L0a').bytes if sess_of('L0a') else 0
check(_one > 0, '跨层 LRU 预备：一个 9K 会话的主机字节 = %d' % _one)
reset_all()
R8.CORE.arena = R8.HostArena(_one, _one)           # pinned / pageable 各刚好装一个会话


def _first_tier(s):
    for slots in (s.host_kv or {}).values():
        if slots:
            return slots[0]['tier']
    return None


for _nm, _sd in (('L1', 63), ('L2', 64)):
    run_request(Req(_nm, conv(9000, _sd)), gen=[1, 248046], placeholders=1)
    settle()
o1, o2 = sess_of('L1'), sess_of('L2')
t1, t2 = (o1 and _first_tier(o1)), (o2 and _first_tier(o2))
sid_old, sid_new = (o1 and o1.sid), (o2 and o2.sid)
check(o1 is not None and o2 is not None and o1.state == 'PARKED' and o2.state == 'PARKED'
      and t1 == 'pinned' and t2 == 'pageable',
      '跨层 LRU 预备：老会话 sid=%s 在 %s 层、新会话 sid=%s 在 %s 层并存' % (sid_old, t1, sid_new, t2))
_errcap = io.StringIO()
with contextlib.redirect_stderr(_errcap):
    run_request(Req('L4', conv(9000, 66)), gen=[1, 248046], placeholders=1)
    settle()
_evlog = _errcap.getvalue()
check(sess_of('L1') is None and sess_of('L2') is not None and sess_of('L2').state == 'PARKED',
      '跨层 LRU：预算不够时先淘汰老会话 sid=%s（pinned），新会话 sid=%s（pageable）保留' % (sid_old, sid_new))
_m = re.search(r'C3 淘汰 sid=(\d+)（host evict）：释放 (\d+) 块、主机 (\d+) 字节', _evlog)
check(bool(_m) and int(_m.group(1)) == (sid_old or -1) and int(_m.group(3)) > 0,
      '跨层 LRU 日志字节数：%s' % (_m.group(0) if _m else '没有「C3 淘汰 sid=… 释放 … 字节」行'))
check(not any(('C3 淘汰 sid=%s' % sid_new) in x for x in _evlog.splitlines()),
      '跨层 LRU：新会话 sid=%s 没有被淘汰' % sid_new)
conserve('跨层 LRU 淘汰后')

# 4c) 预算门口径（R12 修复 1）：一个会话的 ops 是逐块 alloc 的，可以跨 pinned/pageable 拆分。
#     两层剩余之和够、但单层都装不下整个会话时，必须照常停车，而不是 host_refuse；
#     c3r12s1dm1 的 evictc3 就是因为 can_fit(need)（要求单层一次装下）判假而拒绝停车，
#     后续填充连淘汰都不再触发，段 0 一直留着。
reset_all()
R8.CORE.arena = R8.HostArena(2 ** 20, 2 ** 20)       # 先量两个会话要多少主机字节
for _nm, _sd in (('F0a', 71), ('F0b', 72)):
    run_request(Req(_nm, conv(9000, _sd)), gen=[1, 248046], placeholders=1)
    settle()
_one = sess_of('F0a').bytes if sess_of('F0a') else 0
run_request(Req('G0a', conv(18000, 81)), gen=[1, 248046], placeholders=1)
run_request(Req('G0b', conv(18000, 82)), gen=[1, 248046], placeholders=1)
settle()
_big = sess_of('G0a').bytes if sess_of('G0a') else 0
check(_one > 0 and _big > _one, '预算门口径预备：9K 会话 %d 字节、18K 会话 %d 字节' % (_one, _big))
reset_all()
# pinned 先塞一个占位槽，只剩 0.6 个 9K；pageable 只剩 (_big - 0.3 个 9K)：
# 两层各自都 < _big，合计 ≥ _big（旧实现 can_fit 在这里为假）。
R8.CORE.arena = R8.HostArena(int(_one * 1.6), max(1, _big - int(_one * 0.3)))
_fill = R8.CORE.arena.alloc(int(_one * 1.0), tag='probe fill', tier='pinned')
R8.CORE.arena.own(_fill)
_t = R8.CORE.arena.t
_free_p = _t['pinned']['cap'] - _t['pinned']['owned'] - _t['pinned']['reserved']
_free_g = _t['pageable']['cap'] - _t['pageable']['owned'] - _t['pageable']['reserved']
check(_free_p < _big and _free_g < _big and _free_p + _free_g >= _big,
      '预算门口径预备：两层各剩 %d/%d（都 < 18K 会话 %d），合计 %d ≥ %d' % (
          _free_p, _free_g, _big, _free_p + _free_g, _big))
_errcap2 = io.StringIO()
with contextlib.redirect_stderr(_errcap2):
    run_request(Req('G1', conv(18000, 83)), gen=[1, 248046], placeholders=1)
    settle()
_log2 = _errcap2.getvalue()
check(sess_of('G1') is not None and sess_of('G1').state == 'PARKED' and sess_of('G1').host_ready,
      '预算门口径：单层不够、合计够 → 预写回照常完成（跨层拆分）')
check('pre_refuse' not in _log2 and '放弃' not in _log2 and 'C3 淘汰' not in _log2,
      '预算门口径：没有被预算拒绝、也没有多余淘汰')
check('R8TIMING' not in _log2 and 'R8TIMING' not in _evlog,
      'TIMING 关时无新日志（两次捕获的 stderr 里都没有 R8TIMING）')
conserve('预算门口径')
R8.CORE.arena.free(_fill)

# 4d) TIMING=1：同样一次请求要打一行 R8TIMING（只打日志，默认关时上面已验证没有）
R8.TIMING = True
R8.CORE.tim = {}
_errcap3 = io.StringIO()
with contextlib.redirect_stderr(_errcap3):
    run_request(Req('T1', conv(9000, 91)), gen=[1, 248046], placeholders=1)
    XF.complete()
    S.schedule()
_timlog = _errcap3.getvalue()
check('R8TIMING req=T1 ' in _timlog and 'ckpt_ms=' in _timlog and 'q_start=' in _timlog,
      'TIMING=1：打一行 R8TIMING（%s）' % ([x for x in _timlog.splitlines() if 'R8TIMING' in x][:1] or '无'))
R8.TIMING = False
R8.CORE.tim = None

# 4e) R13 P1b：prefill 步前等预写回（PAITON_FN_R8_PF_WAIT 默认 1）；纯解码步不等；=0 回到 c3fix2
#     按 vLLM 真实顺序 schedule → execute（worker）→ update 驱动：等待必须发生在 execute 开头，
#     schedule 返回时不能同步（P1 的 bug 就是把等待放在 schedule 里、事件早就完成了）。
R8.PF_WAIT = True


def prefill_so(rid, prompt_len, before, k):
    """构造一步调度结果（num_scheduled_tokens={rid: k}），before = 本步开始前已算 token 数。
    SchedulerOutput 里存的就是本步开始前的 num_computed_tokens（真实调度器在构造输出之后才加本步）。"""
    so = SO()
    so.num_scheduled_tokens = {rid: k}
    so.scheduled_new_reqs = [NewReq(rid, None, before, prompt_len)]
    S._out = so
    return so


def sched_step(so):
    cap = io.StringIO()
    with contextlib.redirect_stderr(cap):
        S.schedule()
    return cap.getvalue()


def exec_step(so):
    cap = io.StringIO()
    with contextlib.redirect_stderr(cap):
        RUN.execute_model(so)
    return cap.getvalue()


reset_all()
run_request(Req('W1', conv(9000, 101)), gen=[1, 248046], placeholders=1)
sW = sess_of('W1')
check(sW is not None and sW.pre and not sW.host_ready,
      'P1 预备：W1 预写回在途（sid=%s）' % (sW and sW.sid))
_cw = dict(R8.CORE.c)
_so = prefill_so('W1p', 9040, 9000, 40)                  # 本步 40 行提示词 → prefill
_logs = sched_step(_so)
check(sW is not None and not sW.host_ready and len(R8.CORE.host_pending) == 1
      and 'prefill 前等预写回' not in _logs,
      'schedule 返回时还没同步（等待在 worker 的 execute 开头，不在 schedule 里）')
_logw = exec_step(_so)
check(sW is not None and sW.host_ready and not sW.pre,
      'prefill 步前等预写回：execute 开头已等到完成事件（host_ready=True、pre=False）')
check(R8.CORE.c['pf_wait'] == _cw['pf_wait'] + 1 and R8.CORE.c['pf_wait_ms'] >= _cw['pf_wait_ms'],
      'pf_wait +1（%d），等待毫秒已记录（%.3f）' % (R8.CORE.c['pf_wait'], R8.CORE.c['pf_wait_ms']))
_mw = re.search(r'C3 prefill 前等预写回 n=(\d+) 等待=([0-9.]+)ms', _logw)
check(bool(_mw) and _mw.group(1) == '1',
      '日志：C3 prefill 前等预写回 n=1 等待=…ms（%s）' % (
          [x for x in _logw.splitlines() if 'prefill 前等' in x][-1:] or '无'))

run_request(Req('W2', conv(9000, 102)), gen=[1, 248046], placeholders=1)
sW2 = sess_of('W2')
check(sW2 is not None and sW2.pre and not sW2.host_ready,
      'P1 预备：W2 预写回在途（sid=%s）' % (sW2 and sW2.sid))
_cw2 = dict(R8.CORE.c)
_so2 = prefill_so('W2d', 9000, 9041, 1)                  # 本步之前已算 9041 >= 提示词 9000 → 纯解码
_logd = sched_step(_so2) + exec_step(_so2)
check(sW2 is not None and sW2.pre and not sW2.host_ready,
      '纯解码步不等：W2 预写回仍在途（pre=True、host_ready=False）')
check(R8.CORE.c['pf_wait'] == _cw2['pf_wait'] and R8.CORE.c['pf_wait_ms'] == _cw2['pf_wait_ms'],
      '纯解码步 pf_wait 不变（%d）' % R8.CORE.c['pf_wait'])
check('prefill 前等预写回' not in _logd, '纯解码步日志里没有「prefill 前等预写回」')

R8.PF_WAIT = False
_cw3 = dict(R8.CORE.c)
_so3 = prefill_so('W2p', 9040, 9000, 40)                 # prefill，但开关 =0
_log0 = sched_step(_so3) + exec_step(_so3)
check(sW2 is not None and sW2.pre and R8.CORE.c['pf_wait'] == _cw3['pf_wait']
      and 'prefill 前等预写回' not in _log0,
      'PF_WAIT=0：prefill 步也不等（W2 仍在途、计数不变；= c3fix2 原样）')
R8.PF_WAIT = True
settle()
conserve('P1 prefill 等待后')

# 4e2) R13 P1b：pinned 主机缓冲复用池（HostArena.pool_take/pool_give，真实 torch 形状，不碰 GPU）
try:
    import torch as _torch
except Exception:                                                  # noqa: BLE001
    _torch = None
if _torch is None:
    print('SKIP pinned 主机缓冲池自测（没有 torch）', flush=True)
else:
    _KV = (15, 2, 16, 8, 128)                                  # 生产 KV 块形状（fp16），带 15 层
    _ST = (4, 2, 256)                                         # mamba state（fp32）
    _probe_ar = R8.HostArena(32 << 20, 1 << 20)      # 2 × (KV 7.9 MiB + state) 装得下
    _sets = []
    for _i in range(2):
        _bufs = [_torch.zeros(_KV, dtype=_torch.float16), _torch.zeros(_ST, dtype=_torch.float32)]
        _k = R8._buf_key(_bufs)
        _nb = R8._bufs_bytes(_bufs)
        _sl = _probe_ar.alloc(_nb, tag='pool %d' % _i, tier='pinned')
        _probe_ar.own(_sl)
        _sl['buf'], _sl['bkey'] = _bufs, _k
        _sets.append((_sl, _k, _bufs, _nb))
    _cap = _probe_ar.cap('pinned')
    _sl0, _k0, _b0, _n0 = _sets[0]
    _probe_ar.free(_sl0)
    check(_probe_ar.pool_bytes == _n0 and _probe_ar.pool_take(_k0) is not None,
          'pinned 池：free 后按形状/类型入池（%d 字节），take 命中' % _n0)
    _sl1, _k1, _b1, _n1 = _sets[1]
    _got = _probe_ar.pool_take(_k1)
    check(_got is None, 'pinned 池：不同签名不串用（take 返回 None）')
    _probe_ar.free(_sl1)
    _pool_before = _probe_ar.pool_bytes
    check(_probe_ar.pool_bytes + _probe_ar.t['pinned']['owned'] <= _cap,
          'pinned 池：池 + 在槽量 ≤ pinned 上限（%.2f + %.2f ≤ %.2f MiB）' % (
              _probe_ar.pool_bytes / 2 ** 20, _probe_ar.t['pinned']['owned'] / 2 ** 20, _cap / 2 ** 20))
    _a = _probe_ar.pool_take(_k1)
    _b = _probe_ar.pool_take(_k1)
    check(_pool_before > 0 and _a is not None and _b is None,
          'pinned 池：只复用一次、取空后不再给（池 %d 字节）' % _pool_before)
    check(_probe_ar.pool_bytes == 0 and _probe_ar.pool_bytes + _probe_ar.t['pinned']['owned'] <= _cap,
          'pinned 池：取空后池 0 字节；池 + 在槽量 ≤ 上限（%.2f ≤ %.2f MiB）' % (
              (_probe_ar.pool_bytes + _probe_ar.t['pinned']['owned']) / 2 ** 20, _cap / 2 ** 20))

# 4e3) R13 P1c：启动时预分配的 pinned 平板（预分配后首个预写回不再按需分配）
if _torch is None:
    print('SKIP pinned 平板预分配自测（没有 torch）', flush=True)
else:
    try:
        _cuda_ok = bool(_torch.cuda.is_available())
    except Exception:                                                 # noqa: BLE001
        _cuda_ok = False
    _orig_slab_new = R8.HostArena._slab_new
    _orig_prealloc = R8.POOL_PREALLOC
    R8.POOL_PREALLOC = True                       # 本用例自己开（主 CORE 在文件头显式关着）
    if not _cuda_ok:                              # CPU 版 torch 不能真 pin_memory；只换物理分配那一步
        R8.HostArena._slab_new = lambda self, n: _torch.empty(int(n), dtype=_torch.uint8)
    try:
        _arr2 = R8.HostArena(1 << 20, 1 << 20)                        # 1 MiB pinned 平板
        _want = _arr2.cap('pinned')
        _pre = _arr2.slab_prealloc()
        check(_arr2.slab is not None and _pre == _want and _arr2.slab_cur < _want // 2,
              '预分配 pinned 平板：%d 字节（%.2f MiB，%s）' % (
                  _want, _want / 2 ** 20, '真实 pin_memory' if _cuda_ok else 'CPU 替代分配'))
        _kvp = _torch.zeros((2, 3, 128), dtype=_torch.float16)        # 1536 字节
        _stp = _torch.zeros((4,), dtype=_torch.float32)               # 16 字节
        _xf2 = R8.GpuXfer(lambda: None)
        _slp = _arr2.alloc(int(_kvp.numel() * 2), tag='slab probe', tier='pinned')
        _arr2.own(_slp)
        _el = {'n': 0}

        def _no_el(*a, **k):
            _el['n'] += 1
            raise AssertionError('预分配后仍调用 empty_like')

        _orig_el = _torch.empty_like
        _torch.empty_like = _no_el
        try:
            _bp0 = _xf2._host_buf(_arr2, _slp, _kvp, int(_kvp.numel() * 2))
            _bp1 = _xf2._host_buf(_arr2, _slp, _stp, 16)
        finally:
            _torch.empty_like = _orig_el
        check(_el['n'] == 0 and _bp0 is not None and _bp1 is not None and _arr2.c['slab_miss'] == 0,
              '预分配后首个预写回不分配：2 块从平板切出、按需分配 0 次（%d 字节）' % (
                  (_bp0.numel() * _bp0.element_size() + _bp1.numel() * _bp1.element_size()) if _bp0 is not None and _bp1 is not None else 0))
        check(_bp0 is not None and tuple(_bp0.shape) == tuple(_kvp.shape) and _bp0.dtype == _kvp.dtype
              and _arr2.in_slab(_bp0) and _arr2.slab_cur <= _arr2.slab_n,
              '平板切出的缓冲同形同类型、占用 ≤ 平板（%d ≤ %d 字节）' % (_arr2.slab_cur, _arr2.slab_n))
        _kyp = R8._buf_key([_kvp])
        _arr2.pool_give(_kyp, [_bp0])
        _arr2.pool_trim(1 << 30)                                     # 丢弃池里的 → 字节还给平板
        _bp2 = _arr2.slab_take(_kvp)
        check(_bp2 is not None and _arr2.c['slab_recycle'] >= 1 and _arr2.pool_bytes == 0,
              '平板：淘汰/丢弃的缓冲把字节还给平板，能再次切出（回收 %d 次）' % _arr2.c['slab_recycle'])
    finally:
        R8.HostArena._slab_new = _orig_slab_new
        R8.POOL_PREALLOC = _orig_prealloc

# 4e3b) R14 rt5：平板 v2 精确分配（mmap + hipHostRegister，不走 torch 2 的幂取整）+ 节点 placement
if _torch is None:
    print('SKIP 平板 v2 精确分配自测（没有 torch）', flush=True)
else:
    _orig_reg, _orig_mb = R8._host_register, R8._mbind_preferred
    try:
        _reg_calls, _mb_calls = [], []
        R8._host_register = lambda a, n: (_reg_calls.append(int(n)) or (True, 'fake'))
        R8._mbind_preferred = lambda a, n, node: (_mb_calls.append((int(n), int(node))) or True)
        _cap2 = 3 * 2 ** 20 + 8192                       # 故意不是 2 的幂
        _t2, _inf2 = R8._slab_mmap_alloc(_cap2, node=1)
        check(_t2 is not None and _t2.numel() == _cap2 and _t2.element_size() == 1
              and _reg_calls == [_cap2] and _mb_calls == [(_cap2, 1)],
              '平板 v2 精确分配：%d 字节（非 2 的幂）→ tensor %d 字节，注册/绑定都用同一长度' % (
                  _cap2, 0 if _t2 is None else _t2.numel()))
        check(_t2 is not None and _inf2.get('dontfork') and _inf2.get('node') == 1
              and int(_t2[:_cap2].sum()) == 0,
              '平板 v2：MADV_DONTFORK 生效、MPOL_PREFERRED 到 node1、触碰页后全 0')
        if _t2 is not None:
            _t2[0] = 7
            check(int(_t2[0]) == 7 and int(_t2[_cap2 - 1]) == 0,
                  '平板 v2：mmap 映射可读写，末字节在界内（%d 字节）' % _cap2)
        _mb_calls.clear()
        _t3, _inf3 = R8._slab_mmap_alloc(1 << 20, node=None)
        check(_t3 is not None and not _mb_calls and _inf3.get('node') is None,
              '平板 v2：单节点/无目标 → 不 mbind，照常精确分配')
        # 失败退回：注册失败时返回 None（调用方再走 torch 路径）
        R8._host_register = lambda a, n: (False, 'no-hip/cuda-runtime')
        _t4, _why4 = R8._slab_mmap_alloc(1 << 20, node=None)
        check(_t4 is None and 'host-register' in str(_why4),
              '平板 v2：hipHostRegister 失败 → 返回 None（由 slab_prealloc 打 !!! 后退回 torch）')
    finally:
        R8._host_register, R8._mbind_preferred = _orig_reg, _orig_mb

# 4e3c) R14 rt5：归还合并相邻区间（碎片化场景不再平板外分配）；SLAB_V2=0 保持 rt4 不合并
if _torch is None:
    print('SKIP 平板合并自测（没有 torch）', flush=True)
else:
    _orig_reg2, _orig_sv2 = R8._host_register, R8.SLAB_V2
    _orig_pre5 = R8.POOL_PREALLOC
    R8.POOL_PREALLOC = True
    try:
        R8._host_register = lambda a, n: (True, 'fake')
        _arr5 = R8.HostArena(16384, 0)                   # 平板刚好 16 KiB，填满后没有任何 bump 余量
        _arr5.slab_prealloc()
        _src = lambda k: _torch.zeros(int(k), dtype=_torch.uint8)      # noqa: E731
        _a, _b, _c, _d = (_arr5.slab_take(_src(4096)) for _ in range(4))
        check(all(x is not None for x in (_a, _b, _c, _d)) and _arr5.slab_cur == 16384,
              '平板合并预备：4×4096 填满 16 KiB 平板（cur=%d）' % _arr5.slab_cur)
        _arr5.slab_give([_a, _b])
        check(_arr5.slab_free == [(0, 8192)],
              '平板合并：归还 [0,4096)+[4096,8192) → 合并成 (0,8192)（%s）' % (_arr5.slab_free,))
        _e = _arr5.slab_take(_src(8192))
        check(_e is not None and _arr5.in_slab(_e) and _arr5.slab_map[int(_e.data_ptr())][0] == 0
              and _arr5.c['slab_miss'] == 0,
              '碎片化：合并后 8192 从 (0,8192) 切出，0 次平板外分配（cur 仍 %d）' % _arr5.slab_cur)
        _arr5.slab_give([_c, _d])
        check(_arr5.slab_free == [] and _arr5.slab_cur == 8192,
              '顶端合并：归还末尾两段后并回 bump 游标（cur 16384→%d）' % _arr5.slab_cur)
        _f = _arr5.slab_take(_src(8192))
        check(_f is not None and _arr5.slab_map[int(_f.data_ptr())][0] == 8192
              and _arr5.c['slab_miss'] == 0,
              '碎片化：bump 回退后 8 KiB 仍能原地切出（0 次平板外分配）')
        # SLAB_V2=0：rt4 行为（只排序、不合并），同样的归还留下 2 个 4 KiB 区间
        R8.SLAB_V2 = False
        _arr6 = R8.HostArena(16384, 0)
        R8._host_register = lambda a, n: (True, 'fake')
        _arr6.slab = _torch.zeros(16384, dtype=_torch.uint8)
        _arr6.slab_n, _arr6.slab_cur = 16384, 8192
        _x1 = _arr6.slab_take(_src(4096))
        _x2 = _arr6.slab_take(_src(4096))
        _arr6.slab_give([_x1, _x2])
        check(_arr6.slab_free == [(8192, 4096), (12288, 4096)],
              'SLAB_V2=0：回到 rt4（归还只排序不合并，%s）' % (_arr6.slab_free,))
    finally:
        R8._host_register, R8.SLAB_V2 = _orig_reg2, _orig_sv2
        R8.POOL_PREALLOC = _orig_pre5

# 4e3d) R14 rt5：平板外分配每次都打一行、计数带累计字节（R8TIMING/统计同源）
if _torch is None:
    print('SKIP 平板未命中日志自测（没有 torch）', flush=True)
else:
    _arr7 = R8.HostArena(8192, 0)
    _arr7.slab = _torch.zeros(4096, dtype=_torch.uint8)   # 平板比请求小 → 必 miss
    _arr7.slab_n, _arr7.slab_cur = 4096, 0
    _c7 = io.StringIO()
    _src7 = _torch.zeros((8192,), dtype=_torch.uint8)
    _sl7 = _arr7.alloc(8192, tag='miss probe', tier='pinned')
    _arr7.own(_sl7)
    _xf7 = R8.GpuXfer(lambda: None)
    _keep7 = R8.SLAB_KEEP_IN_SLAB
    R8.SLAB_KEEP_IN_SLAB = False                     # 本用例测 alloc 旧行为（默认 evict 见 4e3e）
    with contextlib.redirect_stderr(_c7):
        for _ in range(2):
            try:
                _xf7._host_buf(_arr7, _sl7, _src7, 8192)
            except MemoryError:
                pass
    R8.SLAB_KEEP_IN_SLAB = _keep7
    _lines7 = [x for x in _c7.getvalue().splitlines() if 'C3 预分配池未命中' in x]
    check(_arr7.c['slab_miss'] == 2 and _arr7.c['slab_miss_bytes'] == 16384 and len(_lines7) == 2,
          '平板未命中：2 次都打日志（rt4 只打 1 次），累计字节=%d（%s 行）' % (
              _arr7.c['slab_miss_bytes'], len(_lines7)))
    _arr7.free(_sl7)


import tempfile                                                      # noqa: E402
DISKTMP = tempfile.mkdtemp(prefix='c3nvme_probe_',
                           dir='/tmp/opencode' if os.path.isdir('/tmp/opencode') else None)


# 4e3e) R14 rt5b/rt6b：平板满 → 先淘汰主机层（复用 _evict_host），单个会话 > 平板 → 放弃；
#       默认 evict 策略下 0 次平板外分配（_host_buf 抛 SlabFull，不调 torch.empty_like）。
if _torch is None:
    print('SKIP 平板满淘汰自测（没有 torch）', flush=True)
else:
    _orig_reg3, _orig_pre6 = R8._host_register, R8.POOL_PREALLOC
    try:
        R8._host_register = lambda a, n: (True, 'fake')
        R8.POOL_PREALLOC = False
        _core6 = R8.R8Core([], lambda n: None, lambda b: None, lambda: 0, multi=True)
        R8.POOL_PREALLOC = True
        _core6.kinds = [('attn', 16)]
        _core6.disk_on = False
        _core6.sessions.clear()
        _core6.c['slab_evict'] = 0
        _core6.arena = R8.HostArena(4 << 20, 0)
        _core6.arena.slab_prealloc()
        _src6 = _torch.zeros(2 << 20, dtype=_torch.uint8)
        _b1 = _core6.arena.slab_take(_src6)
        _b2 = _core6.arena.slab_take(_src6)
        check(_b1 is not None and _b2 is not None and _core6.arena.slab_free_bytes() == 0,
              '平板满预备：4 MiB 平板装入 2 个 2 MiB 会话（空闲 %d 字节）' % _core6.arena.slab_free_bytes())

        def _sess6(sid, buf, last):
            s = R8.Park('r%d' % sid, [1] * 10, 10, 10, False, 8, True, [], [], ckpts=[])
            s.sid, s.state, s.vram, s.host_ready = sid, 'PARKED', False, True
            s.last_used, s.bytes = last, len(buf)
            sl = _core6.arena.alloc(len(buf), tag='s6', tier='pinned')
            _core6.arena.own(sl)
            sl['buf'] = [buf]
            sl['bkey'] = R8._buf_key([buf])
            s.host_kv = {0: [sl]}
            _core6.sessions[sid] = s
            return s

        _sess6(1, _b1, 1)
        _sess6(2, _b2, 2)
        _miss6 = _core6.arena.c['slab_miss']
        _ok6, _nev6 = _core6._evict_for_slab([2 << 20], None)
        check(_ok6 and _nev6 >= 1 and 1 not in _core6.sessions and 2 in _core6.sessions,
              '平板满：装第 3 个 2 MiB 会话前淘汰最老 sid=1（淘汰 %d 个）' % _nev6)
        check(_core6.arena.slab_free_bytes() >= (2 << 20) and _core6.arena.c['slab_miss'] == _miss6,
              '平板满：淘汰后平板放得下，0 次平板外分配（slab_miss %d→%d）' % (
                  _miss6, _core6.arena.c['slab_miss']))
        _b3 = _core6.arena.slab_take(_src6)
        check(_b3 is not None and _core6.arena.slab_sizes_fit([2 << 20]) is False,
              '平板满：第 3 个会话写入后平板再次装满（仍 0 次平板外分配）')
        # 单个会话 > 平板：预算 cap 放大到 8 MiB、平板仍 4 MiB → _host_buf 必须抛 SlabFull
        _core6.arena = R8.HostArena(8 << 20, 0)
        _core6.arena.slab = _torch.zeros(4 << 20, dtype=_torch.uint8)
        _core6.arena.slab_n = 4 << 20
        _src_big = _torch.zeros(5 << 20, dtype=_torch.uint8)
        _sl_big = _core6.arena.alloc(5 << 20, tag='big', tier='pinned')
        _core6.arena.own(_sl_big)
        _xf6 = R8.GpuXfer(lambda: None)
        _el6 = {'n': 0}
        _orig_el6 = _torch.empty_like

        def _no_el6(*a, **k):
            _el6['n'] += 1
            raise AssertionError('evict 策略下不应平板外分配 pinned')
        _torch.empty_like = _no_el6
        try:
            _raised6 = False
            try:
                _xf6._host_buf(_core6.arena, _sl_big, _src_big, 5 << 20)
            except R8.SlabFull:
                _raised6 = True
        finally:
            _torch.empty_like = _orig_el6
        check(_raised6 and _el6['n'] == 0 and _core6.arena.c['slab_full'] >= 1,
              '单个会话 > 平板：抛 SlabFull、0 次 torch.empty_like(pin)（slab_full=%d）' % (
                  _core6.arena.c['slab_full']))
        # 4e3e-2) need = 实际缺口（不是总上限+1）：平板 4 MiB 满、要 2 MiB → 第一次 need 恰为 2 MiB
        _core6.arena = R8.HostArena(4 << 20, 0)
        _core6.arena.slab_prealloc()
        _core6.sessions.clear()
        _n1 = _core6.arena.slab_take(_src6)
        _n2 = _core6.arena.slab_take(_src6)
        _sess6(3, _n1, 3)
        _sess6(4, _n2, 4)
        _needs6 = []
        _orig_eh6 = _core6._evict_host

        def _rec_eh6(need=0, pin_only=False, fit=None):
            _needs6.append(int(need))
            return _orig_eh6(need=need, pin_only=pin_only, fit=fit)
        _core6._evict_host = _rec_eh6
        try:
            _ok6g, _nev6g = _core6._evict_for_slab([2 << 20], None)
        finally:
            _core6._evict_host = _orig_eh6
        check(_ok6g and _needs6 and _needs6[0] == (2 << 20),
              'rt6c 平板淘汰 need=实际缺口：首轮 need=%d（应为 2 MiB，不是总上限+1；%s）' % (
                  _needs6[0] if _needs6 else -1, _needs6))
        # _prewrite 的放弃行：普通日志（不带 !!!），计数 pre_refuse
        class _X6:
            def bytes_of(self, g, b):
                return 5 << 20

            def host_sizes(self, ops):
                return [5 << 20]

            def offload(self, *a, **k):
                raise AssertionError('放弃路径不应开始 offload')
        _core6.xfer = _X6()
        _core6.sessions.clear()
        _p6 = R8.Park('z6', [1] * 10, 10, 10, False, 8, True, [[7]], {}, ckpts=[])
        _p6.sid, _p6.state, _p6.vram, _p6.pre, _p6.host_ready = 99, 'PARKED', True, False, False
        _pre6 = _core6.c['pre_refuse']
        _cap6 = io.StringIO()
        with contextlib.redirect_stderr(_cap6):
            _r6 = _core6._prewrite(_p6)
        _l6 = [x for x in _cap6.getvalue().splitlines() if 'C3 平板满' in x]
        check(_r6 is False and _core6.c['pre_refuse'] == _pre6 + 1 and _l6
              and '放弃预写回' in _l6[-1] and '!!!' not in _l6[-1],
              '_prewrite 平板满：普通行「C3 平板满：淘汰 0 个 … 放弃预写回」（不带 !!!，%s）' % (
                  (_l6 or ['无'])[-1][:160]))
    finally:
        R8._host_register, R8.POOL_PREALLOC = _orig_reg3, _orig_pre6


# 4e3f) R14 rt6c：读权重前的早预留被 R8Core 采用（mmap+触碰已完成，注册在初始化时补）
if _torch is None:
    print('SKIP 平板早预留自测（没有 torch）', flush=True)
else:
    _orig_reg4, _orig_pre7 = R8._host_register, R8.POOL_PREALLOC
    _orig_early = dict(R8._EARLY)
    _orig_mb4 = R8._mbind_preferred
    try:
        R8._host_register = lambda a, n: (True, 'fake')
        R8._mbind_preferred = lambda a, n, node: True
        R8.POOL_PREALLOC = True
        _cap_early = (2 << 20) + 4096
        _e4 = R8._slab_reserve(_cap_early, 1)
        check(isinstance(_e4, dict) and _e4.get('node') == 1 and _e4.get('dontfork'),
              '早预留：mmap+DONTFORK+绑 node1+触碰（%s）' % (_e4,))
        R8._EARLY['slab'] = dict(_e4)
        _arrE = R8.HostArena(_cap_early, 0)
        _capE = io.StringIO()
        with contextlib.redirect_stderr(_capE):
            _preE = _arrE.slab_prealloc()
        _logE = _capE.getvalue()
        check(_preE == _cap_early and _arrE.slab is not None
              and _arrE.slab.numel() == _cap_early and R8._EARLY.get('slab') is None
              and '方式=mmap+early' in _logE and '注册=' in _logE,
              '早预留：R8Core 直接采用（注册在初始化），日志 方式=mmap+early（%s）' % (
                  (_logE.strip().splitlines() or ['无'])[-1][:150]))
    finally:
        R8._host_register, R8.POOL_PREALLOC, R8._mbind_preferred = _orig_reg4, _orig_pre7, _orig_mb4
        R8._EARLY.clear()
        R8._EARLY.update(_orig_early)


# 4e4) R14 rt6 第 1 处：主机热层 mbind 节点 = vstra_budget.node_plan 的余量最大节点 + MPOL_PREFERRED
class _FakeNP:
    def __init__(self, np, err=None):
        self.np, self.err, self.calls, self.SNAP = np, err, [], None

    def node_plan(self, **kw):
        self.calls.append(kw)
        if self.err is not None:
            raise self.err
        return self.np


_vb_np = _FakeNP({'single': False, 'nodes': {
    0: {'remain_gib': 3.0}, 1: {'remain_gib': 8.5}}})
_hn, _hw = R8.budget_headroom_node(vb=_vb_np)
check(_hn == 1 and 'remain' in _hw and _vb_np.calls
      and _vb_np.calls[0]['pool_layers'] > 0 and _vb_np.calls[0]['xcode_gib'] == R8.BUDGET_XCODE_GB,
      'rt6c 服务节点：node_plan 无 service_node → 规划后余量最大 node1（%s）' % _hw)
_vb_sn = _FakeNP({'single': False, 'service_node': 1, 'nodes': {
    0: {'remain_gib': 9.0}, 1: {'remain_gib': 2.0}}})
_sn, _sw = R8.budget_slab_node(vb=_vb_sn)
check(_sn == 1 and 'service_node' in _sw,
      'rt6c 服务节点：node_plan 给 service_node=1 → 平板选 node1（不被 remain 带走；%s）' % _sw)
check(R8.budget_slab_node(vb=_FakeNP({'single': True, 'reason': '单节点'}))[0] is None,
      'rt6c 服务节点：node_plan single=True → None（不绑）')
_caperr = io.StringIO()
with contextlib.redirect_stderr(_caperr):
    _hne, _ = R8.budget_headroom_node(vb=_FakeNP(None, err=RuntimeError('boom')))
check(_hne is None and 'node_plan() 失败' in _caperr.getvalue(),
      'rt6c 服务节点：node_plan 异常 → None（不绑，打一行）')
_orig_vb6 = R8._VBUDGET
R8._VBUDGET = None
check(R8.budget_headroom_node()[0] is None, 'rt6c 服务节点：模块缺失 → None（不绑）')
R8._VBUDGET = _orig_vb6

_orig_bh, _orig_pref = R8.budget_headroom_node, R8._mbind_preferred
_orig_mbst = dict(R8._MBIND)
try:
    _mbc = []
    R8.budget_headroom_node = lambda vb=None, snap=None: (1, 'test-node_plan')
    R8._mbind_preferred = lambda a, n, node: (_mbc.append((int(n), int(node))) or True)
    R8._MBIND.update(done=False, ok=None, node=None)

    class _B:
        def data_ptr(self):
            return 4096

        def numel(self):
            return 1024

        def element_size(self):
            return 8

    _capm = io.StringIO()
    with contextlib.redirect_stderr(_capm):
        _okm = R8._mbind_headroom(_B())
    check(_okm and _mbc == [(8192, 1)] and 'MPOL_PREFERRED' in _capm.getvalue(),
          'rt6 mbind：MPOL_PREFERRED 到 node_plan 选出的 node1（%s）' % (_mbc,))
    _mbc[:] = []
    R8._MBIND.update(done=False, ok=None)
    R8.budget_headroom_node = lambda vb=None, snap=None: (None, 'single')
    with contextlib.redirect_stderr(_capm):
        _okm2 = R8._mbind_headroom(_B())
    check(not _okm2 and not _mbc and '跳过' in _capm.getvalue(),
          'rt6 mbind：单节点 → 不调用 numa_mbind，只打一行跳过')
    check(R8._mbind_node1 is R8._mbind_headroom,
          'rt6：_mbind_node1 是 _mbind_headroom 的兼容别名')
finally:
    R8.budget_headroom_node, R8._mbind_preferred = _orig_bh, _orig_pref
    R8._MBIND.clear()
    R8._MBIND.update(_orig_mbst)

# 4e4b) R14 rt6c：_mbind_preferred 真正调用 libnuma `mbind`（不是不存在的 numa_mbind）；
#        符号缺失/失败打 !!!（不再静默吞掉）。
import ctypes as _ct6                                                   # noqa: E402
_orig_cdll6 = _ct6.CDLL
_orig_mbw6 = dict(R8._MBINDW)
try:
    _mb6 = []

    class _LibMB:
        def mbind(self, addr, n, mode, mask, maxnode, flags):
            _mb6.append((int(addr.value), int(n.value), int(mode.value), int(mask[0]), int(maxnode.value),
                         int(flags.value)))
            return 0

    _ct6.CDLL = lambda name, **kw: _LibMB()
    R8._MBINDW['n'] = 0
    _ok6m = R8._mbind_preferred(0x1000, 8192, 1)
    check(_ok6m and _mb6 == [(0x1000, 8192, 1, 2, 1024, 0)],
          'rt6c mbind：调用 libnuma.mbind（addr/len/MPOL_PREFERRED/mask=node1）；%s' % (_mb6,))
    _ct6.CDLL = lambda name, **kw: object()          # 没有 mbind 符号
    R8._MBINDW['n'] = 0
    _cap6m = io.StringIO()
    with contextlib.redirect_stderr(_cap6m):
        _ok6n = R8._mbind_preferred(0x2000, 4096, 1)
    check(not _ok6n and '!!!' in _cap6m.getvalue() and '没有 mbind 符号' in _cap6m.getvalue(),
          'rt6c mbind：符号缺失 → False 且打 !!!（%s）' % _cap6m.getvalue().strip()[:120])
finally:
    _ct6.CDLL = _orig_cdll6
    R8._MBINDW.clear()
    R8._MBINDW.update(_orig_mbw6)


# 4e5) R14 rt6 第 3 处：NVMe 读回优先从 pinned 平板切；没空间才按需 pinned（计数+每次打印）
class _FB:
    def __init__(self, v):
        self.v = list(v)

    def detach(self):
        return self

    def numel(self):
        return len(self.v)

    def element_size(self):
        return 8

    def copy_(self, o):
        self.v = list(o.v)

    def data_ptr(self):
        return id(self)

    def __repr__(self):
        return 'FB(%s)' % (self.v,)


class _FA:
    def __init__(self, ok=True):
        self.ok, self.c, self.n, self.given = ok, {}, 0, []

    def slab_take(self, src):
        if not self.ok:
            return None
        self.n += 1
        return _FB(src.v)

    def slab_give(self, bufs):
        self.given.extend(bufs)


_src6 = [[_FB([1, 2, 3])], [_FB([4])]]
_a6 = _FA(True)
_o6 = R8._disk_repin(_src6, _a6)
check(_o6[0][0] is not _src6[0][0] and _o6[0][0].v == [1, 2, 3] and _a6.n == 2
      and _a6.c.get('nvme_repin_miss', 0) == 0,
      'rt6 NVMe 读回：优先从平板切 2 个张量（0 次按需分配）')
_a6m = _FA(False)
_cap6 = io.StringIO()
_orig_al6 = R8._repin_alloc
R8._repin_alloc = lambda o: _FB(o.v)
try:
    with contextlib.redirect_stderr(_cap6):
        _o6m = R8._disk_repin(_src6, _a6m)
finally:
    R8._repin_alloc = _orig_al6
check(_o6m[0][0].v == [1, 2, 3] and _a6m.c.get('nvme_repin_miss') == 2
      and _cap6.getvalue().count('平板切不出') == 2 and '!!!' not in _cap6.getvalue(),
      'rt6 NVMe 读回：平板没空间 → 退回按需分配，累计 2 次、不带 !!!（%s）' % (
          _cap6.getvalue().strip().splitlines()[:1],))
_o6n = R8._disk_repin(_src6)                          # arena=None → rt5 路径（不崩）
check(_o6n[0][0] is _src6[0][0], 'rt6 NVMe 读回：arena=None 走 rt5 路径（不崩）')


# 4e6) R14 rt6 第 2 处：写盘 fsync 后 posix_fadvise(DONTNEED)（页缓存不留在主机）
_dtmp6 = tempfile.mkdtemp(prefix='rt6w_', dir='/tmp/opencode' if os.path.isdir('/tmp/opencode') else None)
_tok6 = {'bufs': [[[1, 2, 3]], [[4, 5]]], 'layout': {}, 'sizes': [1, 1], 'bytes': 8,
         'path': os.path.join(_dtmp6, 'c3park-test.pt'), 'sid': 99, 't0': 0.0}
_fc6 = []
_orig_fa6 = os.posix_fadvise


def _fake_fa6(fd, off, ln, adv):
    _fc6.append((int(off), int(ln), int(adv)))
    return None


try:
    os.posix_fadvise = _fake_fa6
    R8.CORE._disk_writer(_tok6)
finally:
    os.posix_fadvise = _orig_fa6
check(_tok6.get('ok') and _tok6.get('fadv') is True and _fc6
      and _fc6[0][2] == os.POSIX_FADV_DONTNEED,
      'rt6 写盘：fsync 后 posix_fadvise(DONTNEED)（%s）' % (_fc6[:1],))


def disk_flush():
    R8.CORE._disk_flush()
    XF.complete()
    S.schedule()


def disk_logs(cap):
    return [x for x in cap.getvalue().splitlines() if 'C3 NVMe' in x]


reset_all()
R8.CORE.arena = R8.HostArena(2 ** 20, 2 ** 20)
run_request(Req('P0a', conv(9000, 201)), gen=[1, 248046], placeholders=1)
settle()
_one = sess_of('P0a').bytes if sess_of('P0a') else 0
check(_one > 0, 'NVMe 预备：一个 9K 会话的主机字节 = %d' % _one)
reset_all()
R8.CORE.enable_disk(DISKTMP, 4.0)
check(R8.CORE.disk_on and R8.CORE.disk_cap > 0, 'NVMe 层可开：目录 %s、上限 %.2f GiB' % (
    R8.CORE.disk_dir, R8.CORE.disk_cap / R8.GIB))
R8.CORE.arena = R8.HostArena(_one, 0)                # 主机热层只装得下 1 个会话

# A/B) 主机层满 → 写盘；命中盘上会话 → 读回主机、校验 ok、逐位相同、命中位置 = 主机恢复
_capw = io.StringIO()
with contextlib.redirect_stderr(_capw):
    for _nm, _sd in (('N0', 201), ('N1', 202), ('N2', 203)):
        run_request(Req(_nm, conv(9000, _sd)), gen=[1, 248046], placeholders=1)
        settle()
    disk_flush()
_wlog = _capw.getvalue()
n0, n1, n2 = sess_of('N0'), sess_of('N1'), sess_of('N2')
check(R8.CORE.c['disk_write'] >= 2 and R8.CORE._disk_files() >= 2,
      '主机层满 → 写 NVMe：disk_write=%d 文件=%d' % (R8.CORE.c['disk_write'], R8.CORE._disk_files()))
check(('C3 NVMe 写 sid=%d' % n0.sid) in _wlog and '盘占用=' in _wlog and 'lru=' in _wlog,
      '日志：C3 NVMe 写 sid=… 字节=… 耗时=…ms 盘占用=…/上限… lru=…（%s）' % (
          [x for x in disk_logs(_capw) if '写 sid=' in x][:1] or '无'))
check(n0 is not None and n0.disk is not None and not n0.vram and n0.host_kv is None,
      '最老会话落到 NVMe：sid=%s disk=%s vram=%s' % (
          n0 and n0.sid, bool(n0 and n0.disk), n0 and n0.vram))
check(n2 is not None and n2.disk is None and n2.host_ready,
      '最新会话留在主机热层：sid=%s host_ready=%s' % (n2 and n2.sid, n2 and n2.host_ready))

Kd = n0.ckpts[0]['K']
cont0 = list(n0.tokens[:Kd]) + [TT, 5, 6] + list(range(300, 330))
_capr = io.StringIO()
XF.checks = []
with contextlib.redirect_stderr(_capr):
    nd, _ = run_request(Req('N0b', cont0, extra={'r8_resume': 1}), gen=[2, 248046], placeholders=1)
    disk_flush()
_rlog = _capr.getvalue()
check(nd == Kd, 'NVMe 命中位置 n=%d（=检查点 K=%d）、重算 %d' % (nd, Kd, len(cont0) - nd))
check(XF.checks and all(XF.checks), 'NVMe 读回 H2D 逐位相同（%d 个拷贝）' % len(XF.checks))
check(R8.CORE.c['disk_read'] >= 1 and R8.CORE.c['disk_bad'] == 0,
      'disk_read=%d、disk_bad=%d' % (R8.CORE.c['disk_read'], R8.CORE.c['disk_bad']))
check(('C3 NVMe 读回 sid=%d' % n0.sid) in _rlog and '校验=ok' in _rlog
      and re.search(r'C3 NVMe 读回 sid=%d 字节=\d+ 读=[0-9.]+ms GiB/s=[0-9.]+ H2D=[0-9.]+ms 校验=ok 盘占用=' % n0.sid,
                    _rlog) is not None,
      '日志：C3 NVMe 读回 sid=… 字节=… 读=…ms GiB/s=… H2D=…ms 校验=ok 盘占用=…（%s）' % (
          [x for x in disk_logs(_capr) if '读回' in x][:1] or '无'))
conserve('NVMe 写盘/读回后')

# 与"同一用例从主机层恢复"对比：同样三个会话、主机足够大、磁盘关，命中位置必须相同
_nd = nd
reset_all()
R8.CORE.disable_disk()
R8.CORE.arena = R8.HostArena(4 * 2 ** 20, 2 ** 20)
with contextlib.redirect_stderr(io.StringIO()):
    nh0 = None
    for _nm, _sd in (('H0', 201), ('H1', 202), ('H2', 203)):
        run_request(Req(_nm, conv(9000, _sd)), gen=[1, 248046], placeholders=1)
        settle()
    h0 = sess_of('H0')
    nh0 = h0.ckpts[0]['K']
    cont_h = list(h0.tokens[:nh0]) + [TT, 5, 6] + list(range(300, 330))
    n_host, _ = run_request(Req('H0b', cont_h, extra={'r8_resume': 1}), gen=[2, 248046], placeholders=1)
    settle()
check(n_host == _nd and nh0 == Kd,
      '与主机层恢复相同：NVMe n=%d / 主机 n=%d（K=%d）' % (_nd, n_host, Kd))
conserve('主机恢复对照后')

# C) 盘上限满 → 按跨层 LRU 删最老的（日志 lru=0）
reset_all()
R8.CORE.enable_disk(DISKTMP, (2.4 * _one) / R8.GIB)
R8.CORE.arena = R8.HostArena(_one, 0)
_capd = io.StringIO()
with contextlib.redirect_stderr(_capd):
    for i in range(5):
        run_request(Req('D%d' % i, conv(9000, 301 + i)), gen=[1, 248046], placeholders=1)
        settle()
    disk_flush()
_dlog = _capd.getvalue()
_del = re.findall(r'C3 NVMe 删 sid=\d+ 字节=\d+ 盘占用=[0-9.]+GiB/上限[0-9.]+GiB lru=(\d+)', _dlog)
check(R8.CORE.c['disk_evict'] >= 1 and bool(_del) and all(x == '0' for x in _del),
      '盘满按跨层 LRU 删最老：disk_evict=%d 删行 lru=%s' % (R8.CORE.c['disk_evict'], _del))
check(R8.CORE.disk_used <= R8.CORE.disk_cap,
      '盘占用不超上限：%.3f / %.3f GiB' % (R8.CORE.disk_used / R8.GIB, R8.CORE.disk_cap / R8.GIB))

# D) 校验和坏 → 当未命中、冷算、计 disk_bad
victim = next((s for s in R8.CORE.sessions.values() if s.disk is not None), None)
check(victim is not None, '校验坏块预备：盘上有一个会话（sid=%s）' % (victim and victim.sid))
if victim is not None:
    _p = victim.disk['file']
    with open(_p, 'r+b') as _f:
        _f.seek(max(0, os.path.getsize(_p) - 16))
        _b = _f.read(1)
        _f.seek(max(0, os.path.getsize(_p) - 16))
        _f.write(bytes([(_b[0] if _b else 0) ^ 0xFF]))
    Kv = victim.ckpts[0]['K']
    contv = list(victim.tokens[:Kv]) + [TT, 8, 9] + list(range(400, 420))
    _cb = dict(R8.CORE.c)
    _capb = io.StringIO()
    with contextlib.redirect_stderr(_capb):
        nb, _ = run_request(Req('Bbad', contv, extra={'r8_resume': 1}), gen=[3, 248046], placeholders=1)
        disk_flush()
    check(nb == 0, '校验和坏 → 未命中冷算（n=%d）' % nb)
    check(R8.CORE.c['disk_bad'] == _cb['disk_bad'] + 1,
          'disk_bad +1（%d）' % R8.CORE.c['disk_bad'])
    check('校验=bad' in _capb.getvalue(), '日志：C3 NVMe 读回 … 校验=bad')

# E) DISK_DIR 空 → 与 P1 相同（不写/不读/不删，主机层照旧淘汰）
reset_all()
R8.CORE.disable_disk()
check(not R8.CORE.disk_on, '关掉 NVMe：disk_on=False')
R8.CORE.arena = R8.HostArena(_one * 1.5, 0)
_ev = R8.CORE.c['host_evict']
_capn = io.StringIO()
with contextlib.redirect_stderr(_capn):
    for i in range(3):
        run_request(Req('O%d' % i, conv(9000, 501 + i)), gen=[1, 248046], placeholders=1)
        settle()
check(R8.CORE.c['host_evict'] > _ev and not disk_logs(_capn),
      'DISK 关：主机层照旧跨层淘汰（host_evict %d→%d），无 C3 NVMe 行' % (
          _ev, R8.CORE.c['host_evict']))

# E2) R14 rt6：DISK_DIR 空 → 三处 rt6 专有路径一次都不调用（与 rt5 的关盘代码路径相同）。
#     这是「DISK_DIR 空 = 与 rt5 逐位相同」的结构性证明：rt6 的三处改动都只在磁盘层可达。
reset_all()
R8.CORE.disable_disk()
_hits = []
_orig_bh7, _orig_rp7, _orig_dw7 = R8._mbind_headroom, R8._disk_repin, R8.R8Core._disk_writer


def _no_disk_path(name):
    def _f(*a, **k):
        _hits.append(name)
        raise AssertionError('DISK 关时不应调用 %s' % name)
    return _f


try:
    R8._mbind_headroom = _no_disk_path('_mbind_headroom')
    R8._disk_repin = _no_disk_path('_disk_repin')
    R8.R8Core._disk_writer = _no_disk_path('_disk_writer')
    R8.CORE.arena = R8.HostArena(_one * 1.5, 0)
    _c7 = dict(R8.CORE.c)
    _cap7 = io.StringIO()
    with contextlib.redirect_stderr(_cap7):
        for i in range(3):
            run_request(Req('Q%d' % i, conv(9000, 801 + i)), gen=[1, 248046], placeholders=1)
            settle()
    check(not _hits and not disk_logs(_cap7),
          'rt6 关盘：_mbind_headroom/_disk_repin/_disk_writer 0 次调用、无 C3 NVMe 行（%s）' % (
              _hits or '无',))
    check(R8.CORE.c['disk_write'] == _c7['disk_write']
          and R8.CORE.c['disk_read'] == _c7['disk_read']
          and R8.CORE.c['disk_evict'] == _c7['disk_evict'],
          'rt6 关盘：disk_write/read/evict 计数不变（%d/%d/%d）' % (
              R8.CORE.c['disk_write'], R8.CORE.c['disk_read'], R8.CORE.c['disk_evict']))
finally:
    R8._mbind_headroom, R8._disk_repin, R8.R8Core._disk_writer = _orig_bh7, _orig_rp7, _orig_dw7

# F) 起服务清空：只删自己前缀的文件
CLRTMP = tempfile.mkdtemp(prefix='c3nvme_clear_',
                          dir='/tmp/opencode' if os.path.isdir('/tmp/opencode') else None)
for _n in ('c3park-sid1-1.pt', 'c3park-sid2-2.pt', 'other.bin'):
    open(os.path.join(CLRTMP, _n), 'wb').write(b'x')
_capc = io.StringIO()
with contextlib.redirect_stderr(_capc):
    R8.CORE.enable_disk(CLRTMP, 1.0)
_left = sorted(os.listdir(CLRTMP))
check('C3 NVMe 层 清空 n=2' in _capc.getvalue() and _left == ['other.bin'],
      '起服务清空：n=2、只留外来文件（%s）' % _left)
reset_all()
R8.CORE.disable_disk()

# F2) R14 rt6d 根因回归（第 15 窗口 Xd）：平板视图写盘只写视图字节；读回直达平板；
#     小主机反复"落盘→读回"不产生 pageable 中转、RSS 不随轮次增长。
#     旧 rt6 用 pickle 张量：视图 sharing 整块 pinned 平板 storage → 每个 0.55 GiB 会话
#     的盘文件≈2 GiB、读回再分配 2 GiB pageable（Xd 换页 15.9/22.9 GiB 的根因）。
try:
    import torch as _T6
except Exception:                                                  # noqa: BLE001
    _T6 = None
if _T6 is None:
    print('SKIP rt6d 平板视图写盘/读回：本进程没有 torch（realtype 容器/本机会跑）')
else:
    import hashlib as _hl6
    import json as _js6
    import struct as _st6
    _d6 = tempfile.mkdtemp(prefix='rt6d_',
                           dir='/tmp/opencode' if os.path.isdir('/tmp/opencode') else None)

    def _arena6(cap):
        _a = R8.HostArena(cap, 0)
        _fl = _T6.zeros(cap, dtype=_T6.uint8)
        _a.slab, _a.slab_n, _a.slab_cur, _a.slab_free = _fl, cap, 0, []
        return _a, _fl

    def _rss6():
        try:
            with open('/proc/self/statm') as _f:
                return int(_f.read().split()[1]) * (os.sysconf('SC_PAGE_SIZE') // 1024)
        except Exception:                                          # noqa: BLE001
            return 0

    _cap6, _n6 = 8 << 20, 1 << 20
    _a6, _fl6 = _arena6(_cap6)
    _v6 = []
    for _i in range(2):
        _x = _fl6.narrow(0, _i * _n6, _n6).view(_T6.float16).view(_n6 // 2)
        _x.fill_(float(_i + 1))
        _v6.append(_x)
    _tok6d = {'bufs': [[_v6[0]], [_v6[1]]], 'sizes': [_n6, _n6], 'bytes': 2 * _n6,
              'layout': {}, 'path': os.path.join(_d6, 'c3park-rt6d.pt'), 'sid': 906, 't0': 0.0}
    R8.CORE._disk_writer(_tok6d)
    _fsz = os.path.getsize(_tok6d['path']) if _tok6d.get('ok') else -1
    check(_tok6d.get('ok') and 0 < _fsz <= 2 * _n6 + (64 << 10),
          'rt6d 写盘只写视图字节（%d 字节；平板 %d 字节；pickle 旧实现会写整块 8 MiB）' % (
              _fsz, _cap6))
    with open(_tok6d['path'], 'rb') as _f:
        _okmagic = _f.read(len(R8._DISK_MAGIC)) == R8._DISK_MAGIC
        _ln = _st6.unpack('<Q', _f.read(8))[0]
        _hdr = _js6.loads(_f.read(_ln))
        _poff = _f.tell()
    check(_okmagic and _hdr.get('magic') == 'c3nvme2'
          and len(_hdr.get('items') or []) == 2
          and sum(int(x.get('n') or 0) for x in _hdr['items']) == 2 * _n6,
          'rt6d 文件头 MAGIC=c3nvme2、2 项、原始字节=%d' % (2 * _n6,))
    _a7, _fl7 = _arena6(_cap6)
    _o7 = []
    with open(_tok6d['path'], 'rb') as _f:
        _f.seek(_poff)
        _sh = _hl6.sha256()
        for _m in _hdr['items']:
            _ob, _mv, _bl = R8._disk_read_view(_m, _a7)
            R8._disk_sha_meta(_sh, _m)
            R8._disk_read_all(_f.fileno(), _mv, _sh)
            _o7.append(_ob)
    check(all(_ob is not None and _a7.in_slab(_ob) for _ob in _o7),
          'rt6d 读回直达平板（%d 个视图都在平板内）' % len(_o7))
    check(_sh.hexdigest() == _hdr.get('sha'), 'rt6d 读回边读边算 sha256 与头一致')
    check(all(bool((_o7[i] == _v6[i]).all()) for i in range(2)), 'rt6d 读回内容逐位相同')
    check(R8._DISK_MEM['page'] == 0,
          'rt6d 平板视图路径 0 字节 pageable 中转（累计=%d）' % R8._DISK_MEM['page'])

    _r0, _p0 = None, R8._DISK_MEM['page']
    for _r in range(12):
        _a8, _fl8 = _arena6(_cap6)
        _vv = [_fl8.narrow(0, j * _n6, _n6).view(_T6.float16).view(_n6 // 2) for j in range(2)]
        _vv[0].fill_(1.0)
        _vv[1].fill_(2.0)
        _tk = {'bufs': [[_vv[0]], [_vv[1]]], 'sizes': [_n6, _n6], 'bytes': 2 * _n6,
               'layout': {}, 'path': os.path.join(_d6, 'c3park-cyc%d.pt' % _r),
               'sid': 910 + _r, 't0': 0.0}
        R8.CORE._disk_writer(_tk)
        with open(_tk['path'], 'rb') as _f:
            _f.seek(len(R8._DISK_MAGIC))
            _l2 = _st6.unpack('<Q', _f.read(8))[0]
            _h2 = _js6.loads(_f.read(_l2))
            _p2 = _f.tell()
        _a9, _fl9 = _arena6(_cap6)
        with open(_tk['path'], 'rb') as _f:
            _f.seek(_p2)
            for _m in _h2['items']:
                _ob, _mv, _ = R8._disk_read_view(_m, _a9)
                R8._disk_read_all(_f.fileno(), _mv)
        os.unlink(_tk['path'])
        del _a8, _fl8, _vv, _a9, _fl9, _tk
        if _r == 1:                                        # 预热 2 轮后再取基线（torch/分配器稳定）
            _r0 = _rss6()
    _r1 = _rss6()
    _pg = R8._DISK_MEM['page'] - _p0
    check(_pg == 0, 'rt6d 12 轮落盘/读回：NVMe 临时 pageable 增量 0（累计 %d 字节）' % _pg)
    check(_r0 is not None and _r1 - _r0 < 16 * 1024,
          'rt6d 10 轮落盘/读回：RSS 增量 %d KiB < 16 MiB（不随轮次增长）' % (
              (_r1 - _r0) if _r0 is not None else -1))

# G) R14 §3 追加：五段 32K 交替（超过 2 GiB 主机热层）→ 至少 3 段从 NVMe 读回命中，
#    命中位置/重算与"主机层足够大"的同一套用例相同。32K 在 CPU 自测里只是更多 token/块，
#    主机字节按 Buf 计；arena 压到 1.2 个会话，其余必须落盘。
P32 = [conv(32768, 700 + i) for i in range(5)]
reset_all()
R8.CORE.disable_disk()
R8.CORE.arena = R8.HostArena(8 * 2 ** 20, 2 ** 20)
run_request(Req('M0', P32[0]), gen=[1, 248046], placeholders=1)
settle()
_m0 = sess_of('M0')
_one32 = _m0.bytes if _m0 else 0
check(_one32 > 0, '五段 32K 预备：一个 32K 会话的主机字节 = %d' % _one32)
reset_all()


def _five_rounds(tagp):
    out = []
    for rnd in (1, 2):
        for i in range(5):
            cont = list(P32[i]) + [TT, 5, 6] + list(
                range(600 + rnd * 20 + i * 2, 630 + rnd * 20 + i * 2))
            _n, _ = run_request(Req('%s%d_r%d' % (tagp, i, rnd), cont, extra={'r8_resume': 1}),
                                gen=[2, 248046], placeholders=1)
            settle()
            out.append((i, rnd, _n))
        disk_flush()
    return out


# 控制组：主机足够大、盘关（同一套 32K 提示词）
R8.CORE.arena = R8.HostArena(max(8 * 2 ** 20, _one32 * 8), 2 ** 20)
with contextlib.redirect_stderr(io.StringIO()):
    for i in range(5):
        run_request(Req('H%d' % i, P32[i]), gen=[1, 248046], placeholders=1)
        settle()
    host_hits = _five_rounds('H')
conserve('五段 32K 主机对照后')

# 盘组：主机 1.2 个会话 + DISK_GB=4
reset_all()
R8.CORE.enable_disk(DISKTMP, 4.0)
R8.CORE.arena = R8.HostArena(int(_one32 * 1.2), 0)
_d0 = dict(R8.CORE.c)
_cap5 = io.StringIO()
with contextlib.redirect_stderr(_cap5):
    for i in range(5):
        run_request(Req('K%d' % i, P32[i]), gen=[1, 248046], placeholders=1)
        settle()
    disk_flush()
    disk_hits = _five_rounds('K')
check(len(host_hits) == len(disk_hits) == 10 and all(n > 0 for _i, _r, n in host_hits),
      '五段 32K 两轮：控制组 10 次全命中（%s）' % ([n for _i, _r, n in host_hits],))
check(host_hits == disk_hits,
      '五段 32K：盘组命中位置/重算与主机组相同（盘=%s / 主机=%s）' % (
          disk_hits, host_hits))
_nrd = R8.CORE.c['disk_read'] - _d0['disk_read']
check(_nrd >= 3, '五段 32K 超主机层：至少 3 段从 NVMe 读回命中（disk_read 增 %d）' % _nrd)
check(R8.CORE.c['disk_bad'] == _d0['disk_bad'], '五段 32K：读回校验坏块没有增加（disk_bad=%d）' % R8.CORE.c['disk_bad'])
check('C3 NVMe 读回' in _cap5.getvalue() and '校验=ok' in _cap5.getvalue(),
      '五段 32K 日志：C3 NVMe 读回 … 校验=ok')
conserve('五段 32K 盘组后')

# H) R14 重发保留 + NVMe：keep 检查点随会话落盘，读回后仍保留，下一次原样重发仍命中
reset_all()
R8.CORE.disable_disk()
R8.CORE.arena = R8.HostArena(8 * 2 ** 20, 2 ** 20)
run_request(Req('KKm', conv_end(9000, 700)), gen=[1, 248046], placeholders=1)
settle()
_mK = sess_of('KKm')
_oneK = _mK.bytes if _mK else 0
check(_oneK > 0, 'R14 保留+NVMe 预备：一个 9K conv_end 会话的主机字节 = %d' % _oneK)
reset_all()
R8.CORE.enable_disk(DISKTMP, 4.0)
R8.CORE.arena = R8.HostArena(int(_oneK * 1.2), 0)     # 只装 1 个（conv_end 有两个检查点）
pK = conv_end(9000, 701)
KK = len(pK) - 5
_d1 = dict(R8.CORE.c)
_capk = io.StringIO()
with contextlib.redirect_stderr(_capk):
    run_request(Req('KK0', pK), gen=[300, 248046], placeholders=1)
    settle()
    _n1, _ = run_request(Req('KK1', pK), gen=[301, 248046], placeholders=1)
    settle()
    # 再停两个不同会话，把 KK1（LRU 第二老）挤到盘上
    for _j in range(2):
        run_request(Req('KKx%d' % _j, conv(9000, 710 + _j)), gen=[1, 248046], placeholders=1)
        settle()
    disk_flush()
    sK = sess_of('KK1')
    on_disk = bool(sK is not None and sK.disk is not None)
    # 原样重发：必须从盘读回并命中保留的 turn 检查点（不是冷算）
    _n2, _ = run_request(Req('KK2', pK), gen=[302, 248046], placeholders=1)
    settle()
check(_n1 == KK and on_disk, 'R14 保留+NVMe 预备：第 2 次命中 K=%d、源会话已在盘上（disk=%s）' % (
    KK, on_disk))
check(_n2 == KK, 'R14 保留+NVMe：盘上会话原样重发仍命中 K=%d（n=%d，不冷算）' % (KK, _n2))
check(R8.CORE.c['disk_read'] > _d1['disk_read'] and R8.CORE.c['disk_bad'] == _d1['disk_bad'],
      'R14 保留+NVMe：读回发生、校验坏块 0（disk_read=%d disk_bad=%d）' % (
          R8.CORE.c['disk_read'], R8.CORE.c['disk_bad']))
check('C3 NVMe 读回' in _capk.getvalue() and '用的是保留的旧检查点' in _capk.getvalue(),
      'R14 保留+NVMe 日志：先 C3 NVMe 读回、命中行带「用的是保留的旧检查点」')
_s3 = sess_of('KK2')
_ck3 = next((c for c in (_s3.ckpts if _s3 else ()) if c.get('keep') and c.get('K') == KK), None)
check(_ck3 is not None and (bool(_ck3.get('host')) or bool(_ck3.get('blocks'))),
      'R14 保留+NVMe：读回后 keep 检查点仍有主机/设备副本（host=%s blocks=%s）' % (
          bool(_ck3 and _ck3.get('host')), bool(_ck3 and _ck3.get('blocks'))))
conserve('R14 保留+NVMe 后')

# 4g) R14 §2：原样重发保留"续算用的那个检查点"（C3 多会话路径；生产单停车路径在 r8_selftest 14d）
#     生产 v2.2 实测 32K 提示词连续重发：命中后重新停车只剩 auto(=P)，下一次原样重发 L<=K 不命中 → 冷算，
#     冷算后又拍出 turn、再命中 —— 首字 8.4s/0.35s 交替。这里要求第 2–4 次全部命中。
reset_all()
R8.CORE.disable_disk()
R8.CORE.arena = R8.HostArena(4 * 2 ** 20, 2 ** 20)
R8.RESEND_KEEP = True
pR = conv_end(9000, 601)
KR = len(pR) - 5                                        # 最后一个 turn（末尾 5 行，免切）
nsR = []
_capR = io.StringIO()
with contextlib.redirect_stderr(_capR):
    _n, _ = run_request(Req('RR0', pR), gen=[300, 248046], placeholders=1)
    settle()
    nsR.append(_n)
    s0 = sess_of('RR0')
    _ck0 = next((c for c in (s0.ckpts or ()) if c.get('K') == KR), None)
    _ids0 = sorted(b.block_id for b in (_ck0.get('blocks') or {}).values()) if _ck0 else []
    for _i in range(1, 4):
        _n, _ = run_request(Req('RR%d' % _i, pR), gen=[300 + _i, 248046], placeholders=1)
        settle()
        nsR.append(_n)
check(nsR[0] == 0 and all(x == KR for x in nsR[1:]),
      'R14 多会话原样重发 4 次：第 2–4 次全部命中 turn K=P-5（n=%s，重算 %d 词元）' % (nsR, len(pR) - (nsR[1] or 0)))
check(R8.CORE.c.get('keep_hit', 0) >= 3 and R8.CORE.c.get('resend_keep', 0) >= 4,
      'R14 多会话计数：keep_hit=%s resend_keep=%s' % (R8.CORE.c.get('keep_hit'), R8.CORE.c.get('resend_keep')))
check('用的是保留的旧检查点' in _capR.getvalue(), 'R14 命中行带「用的是保留的旧检查点」标记')
sR = sess_of('RR3')
_ckR = next((c for c in (sR.ckpts or ()) if c.get('keep') and c.get('K') == KR), None) if sR else None
_idsR = sorted(b.block_id for b in (_ckR.get('blocks') or {}).values()) if _ckR else []
check(bool(_ids0) and _idsR == _ids0,
      'R14 保留的检查点块不释放、不重拍：第 1 次 %s = 第 4 次 %s' % (_ids0, _idsR))
_ksR = [(c.get('name'), c.get('K'), bool(c.get('keep'))) for c in (sR.ckpts if sR else [])]
_exR = [('auto', len(pR), False), ('turn', KR, True)]
check(bool(sR) and _ksR[:2] == _exR and all(bool(c.get('keep')) for c in sR.ckpts[2:]),
      'R14 重新停车有新 auto + 保留 turn%s：Ks=%s' % (
          '（GEOBACK=1 时允许更多继承的检查点）' if R8.GEOBACK else '（只有一个）', _ksR))
conserve('R14 多会话原样重发后')

# 4g2) 交替两段会话 + 原样重发混合：MULTI_VRAM=1 会把不用的那段下放到主机，
#      交替命中会走 _copy_in(consume=True) 主机路径（继承的主机检查点不能丢、也不能被 _forget_session 释放）。
reset_all()
R8.CORE.arena = R8.HostArena(4 * 2 ** 20, 2 ** 20)
pA = conv_end(9000, 611)
pB = conv_end(9003, 612, extra=[21])                    # 与 A 不同前缀/长度
KA, KB = len(pA) - 5, len(pB) - 6
_kh0, _res0 = R8.CORE.c.get('keep_hit', 0), XF.n['res']
seqM = []
_capM = io.StringIO()
with contextlib.redirect_stderr(_capM):
    for _i, (_tag, _p) in enumerate((('A', pA), ('B', pB), ('A', pA), ('B', pB), ('A', pA), ('B', pB))):
        _n, _ = run_request(Req('MX%d%s' % (_i, _tag), _p), gen=[400 + _i, 248046], placeholders=1)
        settle()
        seqM.append(_n)
check(seqM[0] == 0 and seqM[1] == 0 and seqM[2] == KA and seqM[3] == KB
      and seqM[4] == KA and seqM[5] == KB,
      'R14 交替两段会话 + 原样重发：冷算 %s，之后全命中（n=%s）' % (seqM[:2], seqM[2:]))
check(R8.CORE.c.get('keep_hit', 0) - _kh0 >= 4, 'R14 交替：keep_hit +%d（命中用的是保留检查点）' % (
    R8.CORE.c.get('keep_hit', 0) - _kh0))
check(XF.n['res'] > _res0, 'R14 交替：走了主机检查点路径（H2D 恢复 %d→%d）' % (_res0, XF.n['res']))
conserve('R14 交替两段会话后')

# 4g3) RESEND_KEEP=0：逐位回到 59a3104 的交替（冷算/命中交替）。
#      GEOBACK=1 时它会接管保留逻辑，这里临时关掉 GEOBACK，测的才是 RESEND_KEEP 的最小版。
R8.RESEND_KEEP = False
_geo0 = R8.GEOBACK
R8.GEOBACK = False
reset_all()
R8.CORE.arena = R8.HostArena(4 * 2 ** 20, 2 ** 20)
pZ = conv_end(9000, 621)
KZ = len(pZ) - 5
nsZ = []
with contextlib.redirect_stderr(io.StringIO()):
    for _i in range(4):
        _n, _ = run_request(Req('RZ%d' % _i, pZ), gen=[500 + _i, 248046], placeholders=1)
        settle()
        nsZ.append(_n)
check(nsZ == [0, KZ, 0, KZ], 'R14 RESEND_KEEP=0：复现旧的一好一坏交替（n=%s）' % (nsZ,))
R8.RESEND_KEEP = True
R8.GEOBACK = _geo0
conserve('R14 RESEND_KEEP=0 后')
reset_all()

# 4h) R14 P0-1：8 个无主共享锚点占着时，200K 请求先整段准入失败；reclaim 回收锚点后能拿到整段块。
#     复现 W1 long200k：owner 已消失、refs=0，但旧代码的 reclaim 从不碰 self.shared。
reset_all()
R8.CORE.disable_disk()
R8.CORE.arena = R8.HostArena(4 * 2 ** 20, 2 ** 20)
_mv0, _cfs0 = R8.MULTI_VRAM, R8.CONSUME_FREE_SHARED
R8.MULTI_VRAM = 8                                  # 8 个会话都留在 VRAM → 锚点仍持有设备块
R8.CONSUME_FREE_SHARED = False                     # 模拟旧行为：consume 后不释放锚点 host/块
_capH = io.StringIO()
with contextlib.redirect_stderr(_capH):
    for _i in range(8):
        run_request(Req('H8_%d' % _i, conv_end(16384, 700 + _i)), gen=[1, 248046], placeholders=1)
        settle()
check(len(R8.CORE.shared) == 8,
      'P0-1 预备：8 个 16K 会话各拍一个 shared@16384（表内 %d 个）' % len(R8.CORE.shared))
for _s in list(R8.CORE.sessions.values()):         # 模拟 consume 后：KV/私有块还池，只留锚点
    if _s.blocks:
        R8.CORE.pool_free([b for g in _s.blocks for b in g])
        _s.blocks = None
    for _ck in (_s.ckpts or ()):
        if not _ck.get('skey'):
            _bl = list((_ck.get('blocks') or {}).values())
            if _bl:
                R8.CORE.pool_free(_bl)
            _ck['blocks'] = {}
    R8.CORE._forget_session(_s, consumed=True)
_anchor_blk = sum(len(sh.get('blocks') or {}) for sh in R8.CORE.shared.values())
check(len(R8.CORE.sessions) == 0 and len(R8.CORE.shared) == 8 and _anchor_blk > 0
      and all(R8.CORE._shared_idle(sh) for sh in R8.CORE.shared.values()),
      'P0-1 预备：8 个锚点全部无主（refs=0、owner 消失），仍占 %d 个设备块' % _anchor_blk)
check(any(('blocks=' in _x and 'host=' in _x and 'refs=' in _x and 'owner=' in _x)
          for _x in _capH.getvalue().splitlines() if 'C3 共享锚点 key=' in _x),
      'P1-3 锚点创建行带 blocks/host/refs/owner（%s）' % (
          [_x for _x in _capH.getvalue().splitlines() if 'C3 共享锚点 key=' in _x][:1] or '无'))

# refs>0 的锚点（H2D 在途）绝不能被回收；分配失败时打印剩余锚点账
_k0 = sorted(R8.CORE.shared)[0]
R8.CORE.shared[_k0]['refs'] = 1
_capL0 = io.StringIO()
with contextlib.redirect_stderr(_capL0):
    R8.CORE.reclaim('probe ledger', park_only=True)
check(len(R8.CORE.shared) == 1 and int(R8.CORE.shared[_k0].get('refs') or 0) == 1,
      'P0-1 refs>0 的锚点不动（剩 %d 个）' % len(R8.CORE.shared))
check('只剩共享锚点 1 个占 %d 块' % len(R8.CORE.shared[_k0].get('blocks') or {}) in _capL0.getvalue(),
      'P1-3 分配失败日志：只剩共享锚点 1 个占 N 块（%s）' % (
          [x for x in _capL0.getvalue().splitlines() if '只剩共享锚点' in x][:1] or '无'))
R8.CORE.shared[_k0]['refs'] = 0

# 200K 整段准入：先占满到差 1 块，分配失败；reclaim 回收最后 1 个锚点后成功
_need200 = sum((-(-200000 // bs) if kind == 'attn' else 1) for kind, bs in R8.CORE.kinds)
_free0 = R8.CORE.pool_free_count()
_fill_n = max(0, _free0 - (_need200 - 1))
_filler = POOL.get_new_blocks(_fill_n)
check(R8.CORE.pool_free_count() == _need200 - 1,
      'P0-1 200K 预备：空闲块压到 %d（200K 整段要 %d，差 1 块）' % (
          R8.CORE.pool_free_count(), _need200))
_reqL = Req('L200k', [(i * 7) % 240000 + 10 for i in range(200000)])
_reqL.nc = 0
check(S.kv_cache_manager.allocate_slots(_reqL, 200000) is None,
      'P0-1 200K：锚点占着时整段准入失败（复现活锁）')
_capL = io.StringIO()
with contextlib.redirect_stderr(_capL):
    _nrec = R8.CORE.reclaim('probe 200k', park_only=True)
check(_nrec >= 4 and not R8.CORE.shared and '共享锚点回收' in _capL.getvalue(),
      'P0-1 reclaim 回收无主锚点：%d 块（日志 %s）' % (
          _nrec, [x for x in _capL.getvalue().splitlines() if '共享锚点回收' in x][:1] or '无'))
check(R8.CORE.pool_free_count() >= _need200,
      'P0-1 回收后空闲块 %d ≥ 200K 整段 %d' % (R8.CORE.pool_free_count(), _need200))
check(S.kv_cache_manager.allocate_slots(_reqL, 200000) is True,
      'P0-1 200K 修复后：拿到整段块（%d 块）' % _need200)
S._free_request_blocks(_reqL)
POOL.free_blocks(_filler)
R8.MULTI_VRAM, R8.CONSUME_FREE_SHARED = _mv0, _cfs0
conserve('200K 活锁修复后')

# 4h2) R14 P0-1：无主的 R14 保留检查点（inherit 里 rid 已不在 installed/plans/会话）也被回收；
#      RECLAIM_IDLE=0 时回到旧行为（不回收）。
_rk = 'ORPHAN_KEEP'
_blk = POOL.get_new_blocks(2)
R8.CORE.inherit[_rk] = [{'name': 'turn', 'K': 123, 'blocks': {0: _blk[0], 1: _blk[1]}}]
_fk = R8.CORE.pool_free_count()
R8.RECLAIM_IDLE = False
with contextlib.redirect_stderr(io.StringIO()):
    R8.CORE.reclaim('probe orphan keep off', park_only=True)
check(_rk in R8.CORE.inherit and R8.CORE.pool_free_count() == _fk,
      'P0-1 RECLAIM_IDLE=0：无主 keep 不回收（块数 %d）' % R8.CORE.pool_free_count())
R8.RECLAIM_IDLE = True
_capK = io.StringIO()
with contextlib.redirect_stderr(_capK):
    _nk = R8.CORE.reclaim('probe orphan keep', park_only=True)
check(_nk >= 2 and _rk not in R8.CORE.inherit and R8.CORE.pool_free_count() == _fk + 2,
      'P0-1 无主 R14 保留检查点回收 %d 块（日志 %s）' % (
          _nk, [x for x in _capK.getvalue().splitlines() if '保留检查点' in x][:1] or '无'))
conserve('无主 keep 回收后')

# 4i) R14 P0-2：3 段 32K（每段带 2 个共享锚点 + 1 个 keep）在 HOST_PIN_GB=5 下 3 段全命中。
#     主机字节按"一个 32K 会话 = 1.22 GiB"缩放（生产 W1 实测），预算 5 GiB。
reset_all()
R8.CORE.disable_disk()
R8.CORE.arena = R8.HostArena(4 * 2 ** 20, 2 ** 20)
R8.MULTI_VRAM = 1
run_request(Req('SC0', conv_end(32812, 800)), gen=[1, 248046], placeholders=1)
settle()
_one32 = sess_of('SC0').bytes if sess_of('SC0') else 0
check(_one32 > 0, 'P0-2 预备：一个 32K 会话的主机字节 = %d（缩放前）' % _one32)
reset_all()
_scale = (1.22 * R8.GIB) / max(1, _one32)
_orig_bytes_of = XF.bytes_of
XF.bytes_of = lambda gid, bid: int(_orig_bytes_of(gid, bid) * _scale)
R8.CORE.arena = R8.HostArena(int(5 * R8.GIB), 0)      # HOST_PIN_GB=5（只走 pinned）
_p3 = [conv_end(32812, 900 + _i) for _i in range(3)]
_K3 = [len(_p) - 5 for _p in _p3]
_ev3 = R8.CORE.c['host_evict']
_kh3 = R8.CORE.c.get('keep_hit', 0)
_seq3 = []
_cap3 = io.StringIO()
with contextlib.redirect_stderr(_cap3):
    for _r in range(3):
        for _i, _p in enumerate(_p3):
            _n, _ = run_request(Req('M3_%d_%d' % (_r, _i), _p), gen=[700 + _r * 10 + _i, 248046], placeholders=1)
            settle()
            _seq3.append(_n)
XF.bytes_of = _orig_bytes_of
check(_seq3[:3] == [0, 0, 0] and _seq3[3:] == _K3 * 2,
      'P0-2 3 段 32K × 3 轮：冷算 3 次后 6 次全命中 turn K=%s（n=%s）' % (_K3, _seq3))
check(R8.CORE.c['host_evict'] == _ev3,
      'P0-2 HOST_PIN_GB=5：3 段驻留期间 0 次主机淘汰（host_evict %d→%d）' % (
          _ev3, R8.CORE.c['host_evict']))
check(R8.CORE.c.get('keep_hit', 0) - _kh3 >= 6,
      'P0-2 keep 生效：keep_hit +%d' % (R8.CORE.c.get('keep_hit', 0) - _kh3))
check(len(R8.CORE.shared) == 0 or all(int(sh.get('refs') or 0) >= 0 for sh in R8.CORE.shared.values()),
      'P0-2 锚点账守恒（表内 %d 个）' % len(R8.CORE.shared))
conserve('3 段 32K × 3 轮后')
reset_all()

# 4j) R14 P1-1：pinned 平板接受非连续源视图（KV 的 permute/stride 视图），不再 miss
if _torch is not None:
    _orig_slab_new2 = R8.HostArena._slab_new
    _orig_pre2, _orig_strided = R8.POOL_PREALLOC, R8.SLAB_STRIDED
    R8.POOL_PREALLOC = True
    if not _cuda_ok:
        R8.HostArena._slab_new = lambda self, n: _torch.empty(int(n), dtype=_torch.uint8)
    try:
        _arr4 = R8.HostArena(2 << 20, 1 << 20)
        _arr4.slab_prealloc()
        _src_nc = _torch.arange(4 * 8 * 16, dtype=_torch.float16).reshape(4, 8, 16).transpose(0, 1)[:, ::2]
        _miss0 = _arr4.c['slab_miss']
        _sl4 = _arr4.alloc(int(_src_nc.numel() * _src_nc.element_size()), tag='strided', tier='pinned')
        _arr4.own(_sl4)
        _xf4 = R8.GpuXfer(lambda: None)
        _b4 = _xf4._host_buf(_arr4, _sl4, _src_nc, int(_src_nc.numel() * _src_nc.element_size()))
        check(not _src_nc.is_contiguous() and _b4 is not None and _b4.is_contiguous()
              and _arr4.in_slab(_b4) and _arr4.c['slab_miss'] == _miss0,
              'P1-1 非连续源从平板切出连续缓冲（shape=%s，miss 不变 %d）' % (
                  tuple(_src_nc.shape), _arr4.c['slab_miss']))
        _b4.copy_(_src_nc)
        check(_torch.equal(_b4, _src_nc),
              'P1-1 非连续源 copy_ 逐位相同（%d 个元素）' % _src_nc.numel())
        R8.SLAB_STRIDED = False
        _miss1 = _arr4.c['slab_miss']
        _keep5 = R8.SLAB_KEEP_IN_SLAB
        R8.SLAB_KEEP_IN_SLAB = False                 # 测 alloc 旧行为（evict 策略会拒绝，见 4e3e）
        _b5 = _xf4._host_buf(_arr4, _sl4, _src_nc, int(_src_nc.numel() * _src_nc.element_size()))
        R8.SLAB_KEEP_IN_SLAB = _keep5
        check(_b5 is not None and _arr4.c['slab_miss'] == _miss1 + 1,
              'P1-1 SLAB_STRIDED=0：回到旧行为（非连续 miss，%d→%d）' % (
                  _miss1, _arr4.c['slab_miss']))
    finally:
        R8.HostArena._slab_new = _orig_slab_new2
        R8.POOL_PREALLOC, R8.SLAB_STRIDED = _orig_pre2, _orig_strided
else:
    print('SKIP 平板非连续自测（没有 torch）', flush=True)

reset_all()

# 5) 主机槽全部释放干净（没有会话/共享锚点引用时）
XF.complete()
S.schedule()
while R8.CORE.sessions:
    s = next(iter(R8.CORE.sessions.values()))
    R8.CORE._drop_session(s, 'probe cleanup')
    XF.complete()
    S.schedule()
for sh in list(R8.CORE.shared.values()):
    for slot in (sh.get('host') or {}).values():
        R8.CORE.arena.free(slot)
    for b in (sh.get('blocks') or {}).values():
        R8.CORE.pool_free([b])
    sh['host'], sh['blocks'] = None, {}
R8.CORE.shared.clear()
XF.complete()
S.schedule()
check(not R8.CORE.arena.slots, '清理后主机槽全空（%d 个残留）' % len(R8.CORE.arena.slots))
conserve('清理后')

# 6) MULTI=0：C3 分支不进入（另起子进程看模块级配置）
code = ('import sys; sys.path.insert(0, %r); import r8_park as R;'
        'print("MULTI0", R.MULTI);'
        'c = R.R8Core([], lambda n: None, lambda b: None, lambda: 0);'
        'print("counters", sorted(c.c.keys()))' % HERE)
env0 = dict(os.environ, PAITON_FN_R8_MULTI='0')
p0 = subprocess.run([sys.executable, '-I', '-c', code], env=env0, capture_output=True, text=True)
out0 = (p0.stdout or '') + (p0.stderr or '')
check(p0.returncode == 0 and 'MULTI0 False' in out0 and 'host_offload' not in out0,
      'MULTI=0：模块 mulit=False、CORE 计数器没有 C3 键（%s）' % out0.strip().splitlines()[-1:])

print('C3 计数：', R8.CORE.counters())
print('arena：', R8.CORE.arena.stats(), 'xfer：', XF.n)
print('C3 RESULT %s（%d 项失败）' % ('PASS' if not FAILS else 'FAIL', len(FAILS)), flush=True)
sys.exit(1 if FAILS else 0)
