#!/usr/bin/env python3
"""R14 B2-W4 消息边界切刀 + 完整几何退避的离线自测（CPU，不需要 GPU、不需要 vLLM）。

在仓库 work/r8 下运行（或 realtype 容器里 /r8），自己设：
  PAITON_FN_R8_MULTI=1 PAITON_FN_R8_SNAP=0 PAITON_FN_R8_CASE_A=0
  PAITON_FN_R8_BOUNDARY=1 PAITON_FN_R8_GEOBACK=1
可选：
  R8_C3_BLK=real   块对象用真实 vllm KVCacheBlock（realtype_test.py 用）

覆盖判据第 4 节第 1–3 条（本机可测的离线部分）：
  1. 多轮对话：每轮追加 user 消息并改写上一轮 assistant 回复 → 第 2 轮起命中，重算 ≈ 一轮；
  2. 中段编辑：改倒数第 2 条消息 → 必须命中（命中位置在编辑点之前的消息边界/阶梯点上）；
  3. 原样重发：同一提示词连发 4 次，第 2–4 次全部命中；
  4. 消息边界锚点：chat 模板第一个 system 消息结束处切 msg@K，登记共享锚点；同一前缀第二个请求
     命中该锚点且不再切（msg_cut 仍为 1）；纯文本/短 system/末尾太近都不切；
  5. 几何退避：每会话私有检查点数 ≤ GEOM_MAX；阶梯保留更深的历史点（丢弃只发生在继承的检查点上）；
  6. 继承来的主机检查点不被 _reap_host 覆盖（主机槽指针在预写回完成后不变）；
  7. 关掉两个开关：位置表无 msg@、_keep_pick 回到 RESEND_KEEP_MAX、_ladder_merge 原样返回。
"""
import os
import re
import sys
import types
import contextlib
import io
from collections import defaultdict

os.environ['PAITON_FN_R8_MULTI'] = '1'
os.environ['PAITON_FN_R8_SNAP'] = '0'
os.environ['PAITON_FN_R8_CASE_A'] = '0'
os.environ['PAITON_FN_R8_BOUNDARY'] = '1'
os.environ['PAITON_FN_R8_GEOBACK'] = '1'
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
      '主机预算 env：PAITON_FN_R8_HOST_PIN_GB=%.1f PAITON_FN_R8_HOST_PAGE_GB=%.1f（默认 4+4）' % (
          R8.HOST_PIN_GB, R8.HOST_PAGE_GB))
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


# ====================================================================== R14 B2-W4 用例
TT, NL, TH = R8.TURN_TOKEN, R8.NL_TOKEN, R8.THINK_TOKEN
SYS_BODY = 5000
KMSG = 1 + SYS_BODY                       # 第二个 <|im_start|>（system 消息结束）


def sys_prefix(body=SYS_BODY, seed=3):
    return [TT] + [(seed * 7919 + i * 31) % 240000 + 10 for i in range(body)] + [TT]


def uturn(seed, n=120):
    return [(seed * 104729 + i * 97) % 240000 + 10 for i in range(n)]


def chat_prompt(sys_body=SYS_BODY, user_body=3000, seed=10):
    """chat 模板形状：system（msg 锚点在第二个 TT）+ user + assistant 头（最后一个 TT，P-5 → 免切）。"""
    return (sys_prefix(sys_body) + uturn(seed, user_body)
            + [TT, 77, 10, TH, NL])


def one_round(p, r, gen_seed):
    """发一轮：返回 (n, gen)；调用方把 gen + 下一轮 user 接到 p 后面。"""
    gen = [5000 + gen_seed + i for i in range(3)] + [248046]
    n, _ = run_request(Req('MT%d' % r, p, extra={'r8_resume': 1}), gen=gen, placeholders=1)
    return n, gen


def private_ck(s):
    return [c for c in (s.ckpts or ()) if not c.get('skey')]


# 1) 配置
check(R8.MULTI and R8.BOUNDARY and R8.GEOBACK,
      '配置：MULTI=1 BOUNDARY=1 GEOBACK=1')
check(KMSG >= R8.MSG_MIN and R8.msg_anchor(sys_prefix()) == KMSG,
      '消息边界：msg_anchor 找第二个 <|im_start|> = %d（MSG_MIN=%d）' % (KMSG, R8.MSG_MIN))

# 2) 多轮对话：system+第一轮 user 冷算 → 每轮追加 user 并改写上一轮 assistant 回复
reset_all()
R8.CORE.arena = R8.HostArena(4 * 2 ** 20, 2 ** 20)
p = chat_prompt()
ns, ps, gens = [], [], []
for r in range(6):
    n, gen = one_round(p, r, 10 * r)
    ns.append(n)
    settle()
    s = sess_of('MT%d' % r)
    check(s is not None and len(private_ck(s)) <= R8.GEOM_MAX,
          '多轮第 %d 轮：私有检查点 %d 个 ≤ GEOM_MAX(%d)（hit n=%d）' % (
              r, len(private_ck(s)) if s else -1, R8.GEOM_MAX, n))
    ps.append(len(p))
    gens.append(gen)
    if r < 5:
        p = p + gen + [TT] + uturn(20 + r) + [TT, 77, 10, TH, NL]
check(ns[0] == 0 and all(x > 0 for x in ns[1:]),
      '多轮：第 1 轮冷算，第 2–6 轮全部命中（n=%s）' % (ns,))
check(all(x <= ps[i - 1] and x >= ps[i - 1] - 200 for i, x in enumerate(ns[1:], 1)),
      '多轮：每轮命中上一轮末尾附近（n=%s，上一轮 P=%s）' % (ns[1:], ps[:-1]))
# 重算 = 本轮提示词 - 命中位置；每轮只多上一轮生成 + 下一条 user（< 400）
lens = []
_p = chat_prompt()
lens.append(len(_p))
for r in range(5):
    _p = _p + gens[r] + [TT] + uturn(20 + r) + [TT, 77, 10, TH, NL]
    lens.append(len(_p))
recomp = [lens[i] - ns[i] for i in range(1, 6)]
check(all(0 < x < 300 for x in recomp),
      '多轮：重算词元都在 (0,300)（%s）' % (recomp,))
check(R8.CORE.c.get('ladder_keep', 0) > 0 and R8.CORE.c.get('ladder_drop', 0) >= 0,
      '几何退避：阶梯计数 ladder_keep=%d ladder_drop=%d' % (
          R8.CORE.c.get('ladder_keep', 0), R8.CORE.c.get('ladder_drop', 0)))
s_last = sess_of('MT5')
_ks = [c.get('K') for c in private_ck(s_last)] if s_last else []
check(bool(_ks) and len(_ks) == len(set(_ks)) and len(_ks) <= R8.GEOM_MAX,
      '几何退避：最后一轮私有检查点 K=%s（无重复、≤%d）' % (_ks, R8.GEOM_MAX))
check(len(_ks) >= 2 and any(K < ps[-1] for K in _ks),
      '几何退避：保留了点早于上一轮末尾的历史检查点（K=%s，上一轮 P=%d）' % (_ks, ps[-1]))

# 2b) 继承来的主机检查点：预写回完成后指针不被覆盖（设计稿风险 1）
_kept = next((c for c in private_ck(s_last) if c.get('keep') and c.get('host')), None)
if _kept is not None:
    _b = {g: id(slot) for g, slot in _kept['host'].items()}
    settle()
    _a = {g: id(slot) for g, slot in _kept['host'].items()}
    check(_a == _b and bool(_a), '几何退避：继承检查点 K=%s 的主机槽指针在预写回后不变' % _kept.get('K'))
else:
    check(False, '几何退避：多轮后应有继承的主机检查点（实际没有）')

# 3) 中段编辑：改倒数第 2 条消息（上一轮 assistant 回复里的一个词元）
p3 = chat_prompt()
for r in range(3):
    p3 = p3 + gens[r] + [TT] + uturn(20 + r) + [TT, 77, 10, TH, NL]
p4 = p3 + gens[3] + [TT] + uturn(23) + [TT, 77, 10, TH, NL]
EDIT_AT = len(p3) + 1                       # gens[3] 的第二个词元
pedit = list(p4)
pedit[EDIT_AT] = (pedit[EDIT_AT] + 1) % 240000 + 1
n_edit, _ = run_request(Req('MEDIT', pedit, extra={'r8_resume': 1}), gen=[700, 248046], placeholders=1)
settle()
check(n_edit > 0 and n_edit <= EDIT_AT,
      '中段编辑：必须命中且命中位置 ≤ 编辑点（n=%d，编辑点=%d）' % (n_edit, EDIT_AT))
check(0 < len(pedit) - n_edit < 2048,
      '中段编辑：重算 %d 词元（<2048）' % (len(pedit) - n_edit))
s_edit = sess_of('MEDIT')
_ks2 = [c.get('K') for c in private_ck(s_edit)] if s_edit else []
check(bool(_ks2) and len(_ks2) <= R8.GEOM_MAX,
      '中段编辑后：私有检查点 K=%s（≤%d）' % (_ks2, R8.GEOM_MAX))
check(n_edit in _ks2 or n_edit in (ps + [len(p3)]),
      '中段编辑：命中位置落在保留的阶梯点/消息边界上（n=%d）' % n_edit)

# 4) 原样重发：同一提示词连发 4 次，第 2–4 次全部命中
reset_all()
R8.CORE.arena = R8.HostArena(4 * 2 ** 20, 2 ** 20)
pr = chat_prompt(user_body=3000, seed=30)
nr = []
for i in range(4):
    n, _ = run_request(Req('RS%d' % i, pr, extra={'r8_resume': 1}), gen=[800 + i, 248046], placeholders=1)
    settle()
    nr.append(n)
check(nr[0] == 0 and all(x == len(pr) - 5 for x in nr[1:]),
      '原样重发 4 次：第 2–4 次全部命中 P-5（n=%s，P-5=%d）' % (nr, len(pr) - 5))

# 5) 消息边界锚点：第一个请求切 msg@K 并登记共享锚点；第二个同前缀请求命中且不再切
reset_all()
R8.CORE.arena = R8.HostArena(4 * 2 ** 20, 2 ** 20)
_cut0 = R8.CORE.c.get('msg_cut', 0)
pA = chat_prompt(user_body=3000, seed=40)
_capA = io.StringIO()
with contextlib.redirect_stderr(_capA):
    run_request(Req('MSG_A', pA, extra={'r8_resume': 1}), gen=[900, 248046], placeholders=1)
settle()
sA = sess_of('MSG_A')
_ksA = [(c.get('name'), c.get('K')) for c in (sA.ckpts if sA else [])]
check(any(nm.startswith('msg@') and K == KMSG for nm, K in _ksA),
      '消息边界：第一个请求位置表含 msg@%d（%s）' % (KMSG, _ksA))
check(R8.CORE.c.get('msg_cut', 0) == _cut0 + 1,
      '消息边界：首切计数 +1（%d）' % R8.CORE.c.get('msg_cut', 0))
check('C3 消息边界锚点' in _capA.getvalue() and '首切=1' in _capA.getvalue(),
      '消息边界：日志有「C3 消息边界锚点 … 首切=1」')
_shm = [sh for sh in R8.CORE.shared.values() if sh.get('msg')]
check(bool(_shm), '消息边界：锚点已登记到共享锚点表（msg=True）')
pB = chat_prompt(user_body=2600, seed=41)   # 同一 system 前缀、不同用户消息
nB, _ = run_request(Req('MSG_B', pB, extra={'r8_resume': 1}), gen=[901, 248046], placeholders=1)
settle()
check(nB == KMSG, '消息边界：第二个同前缀请求命中共享锚点 n=%d（K=%d）' % (nB, KMSG))
check(R8.CORE.c.get('msg_cut', 0) == _cut0 + 1,
      '消息边界：第二个请求不再切（msg_cut 仍为 %d）' % R8.CORE.c.get('msg_cut', 0))
check(R8.CORE.c.get('msg_hit', 0) >= 1, '消息边界：msg_hit=%d' % R8.CORE.c.get('msg_hit', 0))

# 5b) 纯文本不切；短 system 不切
_cut1 = R8.CORE.c.get('msg_cut', 0)
run_request(Req('TXT', [7] * 9000, extra={'r8_resume': 1}), gen=[910, 248046], placeholders=1)
settle()
check(R8.CORE.c.get('msg_cut', 0) == _cut1, '消息边界：纯文本提示词不切（msg_cut 不变）')
_pshort = chat_prompt(sys_body=3000, user_body=3000, seed=42)
run_request(Req('MSGS', _pshort, extra={'r8_resume': 1}), gen=[911, 248046], placeholders=1)
settle()
check(R8.CORE.c.get('msg_cut', 0) == _cut1, '消息边界：system 段 <4096 不切')

# 6) 关掉两个开关：位置表无 msg@、_keep_pick 回到 RESEND_KEEP_MAX、_ladder_merge 原样返回
R8.BOUNDARY = False
R8.GEOBACK = False
_posoff = R8.ckpt_positions(pA, mode='end', n=3, nat=16384)
check(not any(nm.startswith('msg@') for nm, _ in _posoff),
      '关：位置表无 msg@（%s）' % (_posoff,))
_pickoff = R8.CORE._keep_pick(sA.ckpts if sA else [], len(pA))
check(len(_pickoff) <= R8.RESEND_KEEP_MAX,
      '关：_keep_pick 最多 %d 个（实际 %d）' % (R8.RESEND_KEEP_MAX, len(_pickoff)))
_same = list(s_last.ckpts) if s_last else []
check(R8.CORE._ladder_merge('OFF', _same) is _same,
      '关：_ladder_merge 原样返回同一个列表（不裁剪）')
R8.BOUNDARY = True
R8.GEOBACK = True

# 7) 全局块守恒
conserve('R14 B2-W4 全部用例后')
print('C3 计数：', R8.CORE.counters())
print('arena：', R8.CORE.arena.stats(), 'xfer：', XF.n)
print('C3 RESULT %s（%d 项失败）' % ('PASS' if not FAILS else 'FAIL', len(FAILS)), flush=True)
