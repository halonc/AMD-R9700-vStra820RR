#!/usr/bin/env python3
"""R8 方案 S 阶段 1 的 CPU 自测（不需要 vLLM、不需要 GPU）。
用假的块池 / 管理器 / 调度器 / worker 模块把 r8_park 的 6 个钩子真实地装上去，按 vLLM 的调用顺序驱动：
  入场 _get_local_prefix_cache_hit → _reserve_prefill_lookahead → allocate_slots → execute_model（worker 前/后钩子）
  → … → _free_request_blocks；每步开头 schedule()。
核对：匹配结果、转交的块、检查点拷贝的源/目标、按需让位、拒绝路径、块守恒（引用计数不为负、不泄漏、不重复释放）。
用法：python3 -I r8_selftest.py    （-I：不从当前目录导入；本脚本自己把所在目录加进 sys.path）
"""
import os
import sys
import types
from collections import defaultdict

os.environ.setdefault('PAITON_FN_R8_MIN_TOKENS', '4096')
os.environ.setdefault('PAITON_FN_R4_LAYER_MAJOR', '1')   # 与生产一致：按层分段开，段长 4096
os.environ.setdefault('PAITON_FN_R8_LM_TAIL_GUARD', '1')   # 默认已改成 0（覆盖层 R9 TAILFIX）；这里仍测保护逻辑本身
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r8_park as R8  # noqa: E402

FAILS = []


def check(cond, msg):
    print(('PASS ' if cond else 'FAIL ') + msg)
    if not cond:
        FAILS.append(msg)


# ---------------------------------------------------------------- 假块池 / 管理器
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
            assert b.ref_cnt >= 0, 'ref_cnt < 0 for %r' % b
            if b.ref_cnt == 0:
                assert b not in self.free, 'double free %r' % b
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


FullAttentionManager = AttnMgr                    # 适配层按类判断：FullAttentionManager 精确类型 = attn


class MambaManager(AttnMgr):                       # 真实的 none 模式 + RecoverSSM：每组每请求 1 块（r8s1b 日志：10 块 / 8270 token）
    mamba_cache_mode = 'none'

    def __init__(self, pool, nspec=0):
        super().__init__(pool, 10 ** 9)
        self.nspec = nspec

    def need(self, rid, ntok):
        return max(0, 1 + self.nspec - len(self.req_to_blocks[rid]))


class CircularBufferManager(AttnMgr):              # QSA 环形缓冲（真实 block_size=8，每请求 1 块）—— r8s1b 的"handover inconsistent"来源
    def __init__(self, pool, bs=8):
        super().__init__(pool, bs)

    def need(self, rid, ntok):
        return 0 if self.req_to_blocks[rid] else 1


class SlidingWindowManager(AttnMgr):
    pass


fake_stkm = types.ModuleType('vllm.v1.core.single_type_kv_cache_manager')
fake_stkm.MambaManager = MambaManager
fake_stkm.CircularBufferManager = CircularBufferManager
fake_stkm.FullAttentionManager = FullAttentionManager
for _n in ('vllm', 'vllm.v1', 'vllm.v1.core'):
    sys.modules[_n] = types.ModuleType(_n)
sys.modules['vllm.v1.core.single_type_kv_cache_manager'] = fake_stkm


class Coord:
    def __init__(self, mgrs):
        self.single_type_managers = mgrs


class KVM:
    def __init__(self, pool, mgrs):
        self.block_pool, self.coordinator = pool, Coord(mgrs)

    def allocate_slots(self, request, num_new_tokens, **kw):
        tot = request.num_computed_tokens_admit + num_new_tokens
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
        self.num_computed_tokens_admit = 0


class Cfg:
    pass


class Scheduler:
    """最小骨架：只实现被钩子替换的 5 个方法的原始语义。"""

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

    def _get_local_prefix_cache_hit(self, request):
        return ([], 0, 0, False)

    def _reserve_prefill_lookahead(self, request, num_computed_tokens, num_new_tokens):
        return num_new_tokens

    def _free_request_blocks(self, request):
        for m in self.kv_cache_manager.coordinator.single_type_managers:
            self.kv_cache_manager.block_pool.free_blocks(reversed(m.pop_blocks_for_free(request.request_id)))

    def schedule(self):
        return None


class NewReq:
    def __init__(self, rid, block_ids, nc):
        self.req_id, self.block_ids, self.num_computed_tokens = rid, block_ids, nc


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


# 用真实钩子装假模块
sched_mod = types.ModuleType('fake_sched'); sched_mod.Scheduler = Scheduler
kvm_mod = types.ModuleType('fake_kvm'); kvm_mod.KVCacheManager = KVM
run_mod = types.ModuleType('fake_runner'); run_mod.GPUModelRunner = Runner
R8.on_scheduler_module(sched_mod)
R8.on_kv_manager_module(kvm_mod)
R8.on_runner_module(run_mod)
COPIES = []
R8._copy_groups = lambda runner, ops, tag="": COPIES.append(list(ops)) or 123 * 2 ** 20

BS, BATCH, TT = 1696, 16384, R8.TURN_TOKEN
POOL = Pool(130)
# 与 r8s1b 日志相同的 6 组：4 个 mamba、QSA 环形缓冲（块长 8）、注意力（块长 1696）
MGRS = [MambaManager(POOL), MambaManager(POOL), MambaManager(POOL), MambaManager(POOL), CircularBufferManager(POOL), AttnMgr(POOL, BS)]
STATE = {0, 1, 2, 3, 4}
MODE = R8.CKPT_MODE
S = Scheduler(POOL, MGRS)
RUN = Runner()
check(R8.CORE is not None and R8._DEAD['why'] is None and R8.CORE.kinds == [('state', None)] * 5 + [('attn', BS)],
      '适配层装上（6 组 = 5 个 state + 1 个注意力，CKPT=%s）：%s' % (MODE, R8.CORE.kinds if R8.CORE else None))


def held_by_reqs():
    return sum(len(v) for m in MGRS for v in m.req_to_blocks.values())


def conserve(tag):
    c = R8.CORE
    held = held_by_reqs()
    park = (sum(len(g) for g in c.park.blocks) + len(R8.park_ckpt_blocks(c.park))
            + len(R8.snap_blocks(c.park.snap))) if c.park else 0
    plans = (sum(len(cc.get('dst') or ()) for p in c.plans.values() for cc in p.get('ckpts', ()))
             + sum(len(R8.snap_blocks(p.get('snap'))) for p in c.plans.values()))
    rest = sum(len(e[1]) for e in c.restore.values()) + len(c.deferred)
    inherit = sum(len(cc.get('blocks') or {}) for lst in c.inherit.values() for cc in lst)
    rest += inherit
    tot = len(POOL.free) + held + park + plans + rest
    check(tot == len(POOL.all), '%s：块守恒 free %d + 请求 %d + 停车 %d + 计划 %d + 待还 %d（含继承 %d） = %d / %d'
          % (tag, len(POOL.free), held, park, plans, rest, inherit, tot, len(POOL.all)))
    check(all(b.ref_cnt >= 0 for b in POOL.all), '%s：引用计数都 >= 0' % tag)


def run_request(req, gen, finish='FINISHED_STOPPED', placeholders=0, abort_before=False):
    """按 vLLM 顺序跑一个请求（单请求、16384 批），返回 (n_resumed, chunks)。"""
    S.schedule()
    r = S._get_local_prefix_cache_hit(req)
    n = r[1]
    req.num_computed_tokens_admit = n
    if abort_before:
        req.status = Status('FINISHED_ABORTED')
        S._free_request_blocks(req)
        return n, []
    P = len(req.prompt_token_ids)
    nc, chunks, first = n, [], True
    while nc < P:
        k = S._reserve_prefill_lookahead(req, nc, min(BATCH, P - nc))
        req.num_computed_tokens_admit = nc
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


def conv(nctx, seed):
    """造一段 chat 风格 token：…正文… <|im_start|> assistant \\n <think> \\n"""
    body = [(seed * 7919 + i * 31) % 240000 + 10 for i in range(nctx)]
    return body + [TT, 77, 10, 248068, 10]


# 1. 第一轮：K 切块、拍检查点、异步结束（有在途步）→ 只能做情形 B
p1 = conv(9000, 1)
K1 = R8.ckpt_position(p1)
n, ch = run_request(Req('t1', p1), gen=[5, 6, 7, 248046], placeholders=4)
want = [len(p1)] if K1 == len(p1) else [K1, len(p1) - K1]
check(n == 0 and ch == want, '第一轮：K=%d，切块 %s（end 模式不多切）' % (K1, ch))
check(len(COPIES) == 1 and {op[0] for op in COPIES[0]} == STATE, '第一轮：K 处拍了检查点（5 个 state 组，含环形缓冲）')
src_ck = {g: d for g, s, d in COPIES[0]}
pk = R8.CORE.park
check(pk is not None and pk.rid == 't1' and not pk.case_a and pk.ckpt and pk.K == K1,
      '停车：有在途步 → caseA 关、检查点可用、K=%s' % (pk and pk.K))
conserve('停车后')

# 2. 第二轮：客户端改了 assistant 段（剥掉 thinking）→ 情形 B，n = K
p2 = pk.tokens[:K1 + 1] + [10, 10, 248069, 10, 10, 555, 556, 248046, 10, TT, 88, 10] + list(range(300, 500))   # 前 K+1 个一样，之后改过
COPIES.clear()
n, ch = run_request(Req('t2', p2), gen=[9, 248046], placeholders=0)
check(n == K1, '第二轮：情形 B 续算 n=%d（K=%d）' % (n, K1))
check(len(COPIES) >= 1 and sorted(d for g, s, d in COPIES[0]) and all(s == src_ck[g] for g, s, d in COPIES[0]),
      '第二轮：第一步前把检查点块拷进新请求的 state 块')
check({g for g, s_, d in COPIES[0]} == STATE, 'r8s1b 回归：环形缓冲组（块长 8、1 块）也整套转交并从检查点恢复')
check(R8.CORE.c['hit_B'] == 1, '计数 hit_B=1')
_pk = R8.CORE.park
check(_pk is not None and _pk.rid == 't2' and all(d == _pk.blocks[g][0].block_id for g, s, d in COPIES[0]),
      '恢复拷贝的目标 = 新请求各 mamba 组第 0 列的块（转交来的旧块）')
check(len(_pk.blocks[5]) >= -(-len(p2) // BS) and len(_pk.blocks[4]) == 1, '注意力组按需追加；环形缓冲仍是 1 块')
conserve('第二轮结束')

# 3. 第三轮：完整延续第二轮（没有在途步）→ 情形 A
pk2 = R8.CORE.park
check(pk2 is not None and pk2.rid == 't2' and pk2.case_a, '第二轮结束后停车（caseA 可用）')
p3 = list(p2) + [9, 248046, 10, TT, 99, 10] + list(range(600, 700)) + [TT, 77, 10]
COPIES.clear()
n, ch = run_request(Req('t3', p3), gen=[1, 248046])
check(n == len(p2) + 2 - 1, '第三轮：情形 A 续算 n=%d（= 上轮 prompt+输出 −1）' % n)
check(len(COPIES) == 1 and R8.CORE.c['restore'] == 1, '情形 A 没有恢复拷贝（本轮只有自己的 K 处检查点）')
conserve('第三轮结束')

# 3b. r8_force_b：没有在途步也只停情形 B（诊断用）
run_request(Req('fb1', conv(9000, 9), extra={'r8_force_b': 1}), gen=[1], placeholders=0)
check(R8.CORE.park is not None and R8.CORE.park.rid == 'fb1' and not R8.CORE.park.case_a and R8.CORE.park.ckpt,
      'r8_force_b=1：caseA 关、只能走检查点')
conserve('force_b 后')

# 4. 无关请求：情形 C，keep 策略保留停车；短请求不停车
before = R8.CORE.park.rid
n, _ = run_request(Req('x1', list(range(10, 900))), gen=[3])
check(n == 0 and R8.CORE.park is not None and R8.CORE.park.rid == before, '情形 C（短无关请求）：不续算，停车保留')
conserve('无关请求后')

# 5. prompt_logprobs：默认不续算；r8_resume=1 续算；r8_resume=0 永不续算
p4 = list(R8.CORE.park.tokens) + [TT, 1, 2, 3]
_st = dict(R8.STAT)
n, _ = run_request(Req('plp0', p4, plp=1, extra={'r8_park': 0}), gen=[1])
check(n == 0, 'prompt_logprobs 请求默认不读停车')
check(R8.STAT == _st, 'r8_park=0（未要 resume）：0 次会话扫描、0 次哈希（不停车请求不做共享工作）')
n, _ = run_request(Req('rs0', p4, extra={'r8_resume': 0, 'r8_park': 0}), gen=[1])
check(n == 0 and R8.CORE.park is not None, 'r8_resume=0 不续算、停车还在')
n, _ = run_request(Req('plp1', p4, plp=1, extra={'r8_resume': 1}), gen=[1, 2])
check(n > 0, 'prompt_logprobs + r8_resume=1 续算 n=%d' % n)
conserve('plp 测试后')

# 6. 中止 / 被抢占 / 长度截断
park_rid = R8.CORE.park.rid if R8.CORE.park else None
n, _ = run_request(Req('ab', conv(6000, 3)), gen=[1], finish='FINISHED_ABORTED')
check(R8.CORE.park is not None and R8.CORE.park.rid == park_rid, '中止的请求不停车（旧停车不动）')
rq = Req('pre', conv(6000, 4)); rq.num_preemptions = 1
run_request(rq, gen=[1], placeholders=0)
check(R8.CORE.park.rid == park_rid, '被抢占过的请求不停车')
run_request(Req('len', conv(6000, 5)), gen=[1, 2], finish='FINISHED_LENGTH_CAPPED')
check(R8.CORE.park.rid == 'len', '长度截断（正常结束）可以停车，并替换旧停车')
conserve('拒绝路径后')

# 7. 续算请求入场后、上第一步前被中止：检查点块还池，无泄漏
run_request(Req('t5', conv(7000, 6)), gen=[1, 248046], placeholders=2)
pk5 = R8.CORE.park
p6 = pk5.tokens[:pk5.K + 1] + [TT, 5, 5] + list(range(10, 80))
n, _ = run_request(Req('t6', p6), gen=[], abort_before=True)
check(n == pk5.K and not R8.CORE.restore, '续算请求未上就中止：恢复登记清掉（n=%d）' % n)
conserve('中止续算后')

# 8. 按需让位：池子不够时先释放停车再分配
run_request(Req('t7', conv(9000, 7)), gen=[1, 248046])
free0 = len(POOL.free)
big = list(range(20, 20 + (free0 + 3) * BS))               # 需要 free0+3 个注意力块 + 5 个 state 块：比空闲多、比空闲+停车少
ev0 = R8.CORE.c['evict']
ok = True
try:
    run_request(Req('big', big, extra={'r8_park': 0}), gen=[1])
except RuntimeError:
    ok = False
check(ok and R8.CORE.c['evict'] == ev0 + 1 and R8.CORE.park is None, '分配不够 → 停车让位后分配成功（evict +1）')
conserve('让位后')

# 9. 重入幂等：续算请求第一次分配失败，下一次入场返回同一 n、不重复转交
run_request(Req('t8', conv(9000, 8)), gen=[1, 248046], placeholders=1)
pk8 = R8.CORE.park
p9 = pk8.tokens[:pk8.K + 1] + [TT, 4, 4] + list(range(5, 50))
rq9 = Req('t9', p9)
hb0 = R8.CORE.c['hit_B']
r1 = S._get_local_prefix_cache_hit(rq9)
r2 = S._get_local_prefix_cache_hit(rq9)
check(r1[1] == r2[1] == pk8.K and R8.CORE.c['hit_B'] == hb0 + 1, '重入：两次入场都返回 n=%d、只转交一次' % r1[1])
rq9.status = Status('FINISHED_ABORTED'); S._free_request_blocks(rq9)
S.schedule()
conserve('重入后中止')

# 9b. 按层分段末段保护（r8s1d 的 8K 不可复现根因）：ctx0 % 4096 == 0 且 行数 % 4096 ∈ [1, 64] → 截到 4096 的倍数
C = R8.CORE
check(C.split_at('g1', 0, 8253) == 8192, '末段保护：0 起 8253 行 → 8192（剩 61 行下一步）')
check(C.split_at('g1', 0, 8256) == 8192 and C.split_at('g1', 0, 8320) == 8320 and C.split_at('g1', 0, 8257) == 8257,
      '末段 64 行 → 截；末段 65 行 / 128 行 → 不截')
check(C.split_at('g1', 0, 4160) == 4096 and C.split_at('g1', 0, 4096) == 4096, '4096+64 → 4096；正好 4096 不动')
check(C.split_at('g1', 8255, 8253) == 8253, 'ctx0 不对齐（不会走按层分段）→ 不动')
check(C.split_at('g1', 16384, 16384 + 0) == 16384 and C.split_at('g1', 16384, 12350 - 0) == 12350 - (12350 % 4096 if 1 <= 12350 % 4096 <= 64 else 0),
      'ctx0=16384 对齐：同样规则')
_l = []
n, ch = run_request(Req('lmg', list(range(10, 10 + 12350)), extra={'r8_park': 0}), gen=[1])
check(ch == [12288, 62], '端到端：12350 行提示词切成 %s（= [12288, 62]）' % ch)
# 续算小段分步（问题 1，默认关；请求级 r8_resume_step 打开）
run_request(Req('rs1', conv(9000, 21)), gen=[1, 248046], placeholders=1)
pkr = R8.CORE.park
p_rs = pkr.tokens[:pkr.K + 1] + list(range(10, 210))
n, ch = run_request(Req('rs2', p_rs, extra={'r8_resume_step': 64}), gen=[1])
check(n == pkr.K and ch == [64, 64, 64, 9], '续算 201 行、r8_resume_step=64 → 每步 <= 64 行：%s' % ch)
run_request(Req('rs3', conv(9000, 22)), gen=[1, 248046], placeholders=1)
pkr = R8.CORE.park
n, ch = run_request(Req('rs4', pkr.tokens[:pkr.K + 1] + list(range(10, 210))), gen=[1])
check(ch == [201], '默认（RESUME_STEP=0）续算段一步算完：%s' % ch)
conserve('分步测试后')

# 10. 开着前缀缓存 → 整体不生效（另起一个假调度器类）
CORE_SAVED = R8.CORE
R8.CORE = None; R8._DEAD['why'] = None


class SchedPC(Scheduler):
    def __init__(self, pool, mgrs):
        Scheduler.__init__(self, pool, mgrs)


m2 = types.ModuleType('fake_sched2'); m2.Scheduler = type('Scheduler', (SchedPC,), {})
_orig_base_init = Scheduler.__init__        # 已被钩子包过；这里用一个开着 PC 的配置
def _pc_init(self, pool, mgrs):
    _orig_base_init(self, pool, mgrs)
m2.Scheduler.__init__ = _pc_init
R8.on_scheduler_module(m2)
pool2 = Pool(10)
x = m2.Scheduler.__new__(m2.Scheduler)
x.cache_config = Cfg(); x.cache_config.enable_prefix_caching = True
R8.CORE = None; R8._DEAD['why'] = None
# 直接调用被包的 __init__ 的检查部分：构造一个"已初始化、开着 PC"的对象再走一次钩子
def _bare(self, pool, mgrs):
    self.cache_config = Cfg(); self.cache_config.enable_prefix_caching = True
    self.vllm_config = Cfg(); self.vllm_config.parallel_config = Cfg(); self.vllm_config.parallel_config.tensor_parallel_size = 1
    self.connector = None; self.kv_cache_manager = KVM(pool, mgrs); self.scheduler_config = Cfg()
m3 = types.ModuleType('fake_sched3'); m3.Scheduler = type('Scheduler', (), {
    '__init__': _bare, '_get_local_prefix_cache_hit': Scheduler._get_local_prefix_cache_hit,
    '_reserve_prefill_lookahead': Scheduler._reserve_prefill_lookahead,
    '_free_request_blocks': Scheduler._free_request_blocks, 'schedule': Scheduler.schedule})
R8.on_scheduler_module(m3)
m3.Scheduler(pool2, [AttnMgr(pool2, BS)])
check(R8._DEAD['why'] is not None and 'prefix caching' in R8._DEAD['why'] and R8.CORE is None,
      '开着前缀缓存 → 停用（%s）' % R8._DEAD['why'])
R8.CORE = CORE_SAVED

# 11. 不认识的管理器（例如滑窗）→ 整体不生效
R8.CORE = None; R8._DEAD['why'] = None
def _bare_ok(self, pool, mgrs):
    _bare(self, pool, mgrs); self.cache_config.enable_prefix_caching = False
m4 = types.ModuleType('fake_sched4'); m4.Scheduler = type('Scheduler', (), {
    '__init__': _bare_ok, '_get_local_prefix_cache_hit': Scheduler._get_local_prefix_cache_hit,
    '_reserve_prefill_lookahead': Scheduler._reserve_prefill_lookahead,
    '_free_request_blocks': Scheduler._free_request_blocks, 'schedule': Scheduler.schedule})
R8.on_scheduler_module(m4)
pool3 = Pool(10)
m4.Scheduler(pool3, [MambaManager(pool3), SlidingWindowManager(pool3, 16)])
check(R8.CORE is None and 'unsupported KV manager SlidingWindowManager' in (R8._DEAD['why'] or ''),
      '不认识的管理器 → 停用（%s）' % R8._DEAD['why'])
R8.CORE = CORE_SAVED

# 12. R8 阶段 1：每步把 r8_pfdec / r8_rstat 交给覆盖层（单请求才交；步结束清空）
fov = types.ModuleType('paiton_vllm_plugin.flashnext.fnx_experts')
fov._S = {}
fov._cont_dec_ok = lambda m, layer: False
fov._cont_dec_m = lambda: 1024
sys.modules[fov.__name__] = fov
R8._OV['mod'] = None; R8._OV['looked'] = 0
R8.CORE.rflags['q1'] = {'pfdec': 0, 'rstat': 1}
R8._step_flags({'q1': 200})
check(fov._S.get('r8_step') == {'cont_dec': 0, 'rstat': 1}, '步覆盖值交给覆盖层（%s）' % fov._S.get('r8_step'))
R8._step_flags({'q1': 200, 'q2': 4})
check(fov._S.get('r8_step') == {}, '两个请求的步不交覆盖值')
R8._step_flags(None)
check(fov._S.get('r8_step') == {}, '步结束清空')
# C2 第一步：r8_fdec 同样进 rflags，单请求步交给覆盖层 fresh_dec，多请求不交，步结束清空
check(R8._flags(Req('fd0', [1], extra={'r8_fdec': 1}))['fdec'] == 1
      and R8._flags(Req('fd1', [1]))['fdec'] is None, 'fdec 来自请求字段 r8_fdec（缺省 None）')
_fr = Req('fdadm', [7] * 500, extra={'r8_fdec': 1})
R8._DEAD['why'] = None
S._get_local_prefix_cache_hit(_fr)
check(R8.CORE.rflags.get('fdadm', {}).get('fdec') == 1, 'fdec 请求进 rflags')
R8.CORE.rflags.pop('fdadm', None)
R8.CORE.rflags['q3'] = {'fdec': 1}
R8._step_flags({'q3': 300})
check(fov._S.get('r8_step') == {'fresh_dec': 1}, '单请求步把 fdec 交给覆盖层（%s）' % fov._S.get('r8_step'))
R8._step_flags({'q3': 300, 'q4': 4})
check(fov._S.get('r8_step') == {}, '多请求步不交 fresh_dec')
R8._step_flags(None)
check(fov._S.get('r8_step') == {}, 'fdec 步结束清空')
R8.CORE.rflags.pop('q3', None)
R8.CORE.rflags.clear()
# r8_ckpt：每请求的检查点位置
pr = [1] * 5000 + [R8.TURN_TOKEN] + [2] * 7
check(R8.ckpt_position(pr, mode='turn') == 5000 and R8.ckpt_position(pr, mode='end') == len(pr), 'ckpt_position turn/end')
pt = [1] * 5000 + [R8.TURN_TOKEN, 77, 10, R8.THINK_TOKEN, R8.NL_TOKEN]
check(R8.ckpt_position(pt, mode='auto') == 5000 and R8.ckpt_position(pr, mode='auto') == len(pr), 'ckpt_position auto（<think>\\n 结尾 → turn，否则 end）')

# 13. R8 阶段 2：快照（情形 A 的异步版）
R8._DEAD['why'] = None
SNAPV = {}
R8._snap_alloc = lambda: {'v': [-1] * R8.SNAP_SLOTS}
def _fake_nc_copy(runner, rid, dst, slot):
    dst['v'][slot] = SNAPV['next']
R8._snap_nc_copy = _fake_nc_copy
R8._snap_read = lambda nc: None if nc is None else list(nc['v'])
COPIES.clear()
pa = conv(9000, 13)
ra = Req('sa', pa, extra={'r8_snap': 1})
S.schedule()
S._get_local_prefix_cache_hit(ra)
ra.num_computed_tokens_admit = 0
S.kv_cache_manager.allocate_slots(ra, len(pa))
so = SO()
so.scheduled_new_reqs.append(NewReq('sa', tuple([b.block_id for b in m.req_to_blocks['sa']] for m in MGRS), 0))
so.num_scheduled_tokens = {'sa': len(pa)}
RUN.execute_model(so)
check(R8.CORE.plans['sa']['captured'] and R8.CORE.plans['sa']['snap'] is not None, '快照：计划带 2 格快照、检查点已拍')
gen_a = [501, 502, 503, 504, 505, 506, 507, 248046]
for k, Pv in enumerate((len(pa), len(pa) + 3, len(pa) + 7)):      # 三个解码步：开头的已处理数
    SNAPV['next'] = Pv
    so = SO(); so.scheduled_cached_reqs.req_ids.append('sa'); so.scheduled_cached_reqs.num_computed_tokens.append(Pv)
    so.num_scheduled_tokens = {'sa': 4}
    n0 = len(COPIES)
    RUN.execute_model(so)
    check(len(COPIES) == n0 + 1 and {op[0] for op in COPIES[-1]} == STATE, '快照：第 %d 步拍了（5 个 state 组）' % (k + 1))
ra.output_token_ids = list(gen_a)           # L = len(pa) + 8；最新快照 P = len(pa)+7，上一格 P = len(pa)+3
ra.num_computed_tokens = len(pa) + 8 + 3
ra.num_output_placeholders = 4
ra.status = Status('FINISHED_STOPPED')
S._free_request_blocks(ra)
pk = R8.CORE.park
check(pk is not None and pk.rid == 'sa' and pk.snap is not None and not pk.case_a, '快照：停车带快照（有在途步 → 活状态不可用）')
conserve('快照停车后')
t2 = pa + gen_a + [248045, 872, 10, 11, 12, 248045, 77, 10]
case, n = R8.CORE.match(t2, pk)
check(case == 'S0' and n == len(pa) + 7, '快照：匹配取最新且 <= 停车 token 数的 P（%s n=%d，期望 S0 n=%d）' % (case, n, len(pa) + 7))
t2b = pa + gen_a[:5] + [999] * 20           # 客户端改了回答第 6 个 token 起 → 最新快照用不上，上一格 P=len+3 可用
case2, n2 = R8.CORE.match(t2b, pk)
check(case2 == 'S1' and n2 == len(pa) + 3, '快照：回答中途分叉 → 用较早的一格（%s n=%d）' % (case2, n2))
t2c = pa[:-3] + [999] * 30                  # 分叉在提示词里 → 什么都不匹配（检查点 K=P 要求 c >= K+1）
check(R8.CORE.match(t2c, pk)[0] is None, '快照：分叉在提示词里 → 不续算')
COPIES.clear()
rb = Req('sb', t2)
nb, chb = run_request(rb, gen=[7, 248046], placeholders=4)
check(nb == len(pa) + 7 and len(COPIES) >= 1 and COPIES[0][0][1] == pk.snap['blocks'][0][0].block_id,
      '快照：续算 n=%d、第一步前从快照格 0 恢复' % nb)
conserve('快照续算后')

# 13b. R11 B2：P == 停车 token 数（T）的格子保守不用（至少重算 1 个 token）。
# r11w1 的 ac32768_d74b3e：snapP=[32840,32836]、停车 token 32840，选中 P=T 的格子 → 重算 67 = 新内容 67（多 0），
# 第一个生成 token 就错。这里用纯 Park 直接测匹配规则（不碰块池）。
def _snap_park(vals, ckpt=False, K=None):
    T = 100
    return R8.Park('snapt', list(range(T)), T - 5, T - 3, False, K, ckpt, [], None,
                   {'blocks': [{}, {}], 'nc': {'v': list(vals)}, 'seq': [1, 2], 'n': 2})

p_eq_t = _snap_park([100, 96])                       # slot0 P=T（最新）、slot1 P=T-4
new_prompt = list(range(100)) + [777]                # 公共前缀 = T，比停车序列长
c0, n0 = R8.CORE.match(new_prompt, p_eq_t)
check(c0 == 'S1' and n0 == 96, 'B2 保护：P=T 的格子不用，退到较早的 P=T-4（%s n=%d）' % (c0, n0))
skip0 = R8.CORE.c['snap_tail_skip']
p_only_t = _snap_park([100, -1])
c1, n1 = R8.CORE.match(new_prompt, p_only_t)
check(c1 is None and n1 == 0, 'B2 保护：只有 P=T 一格 → 不快照续算（%s n=%d）' % (c1, n1))
check(R8.CORE.c['snap_tail_skip'] == skip0 + 1, 'B2 保护：跳过计数 +1（%d）' % R8.CORE.c['snap_tail_skip'])
p_t1 = _snap_park([99, 96])
c2, n2 = R8.CORE.match(new_prompt, p_t1)
check(c2 == 'S0' and n2 == 99, 'B2 保护：SNAP_MIN_RECOMP=1 时 P=T-1 可用且优先（%s n=%d）' % (c2, n2))
R8.SNAP_MIN_RECOMP = 2
c3, n3 = R8.CORE.match(new_prompt, p_t1)
check(c3 == 'S1' and n3 == 96, 'B2 保护：MIN_RECOMP=2 时 P=T-1 不用、退到 P=T-4（%s n=%d）' % (c3, n3))
R8.SNAP_MIN_RECOMP = 0
c4, n4 = R8.CORE.match(new_prompt, p_eq_t)
check(c4 == 'S0' and n4 == 100, 'B2 保护：MIN_RECOMP=0 恢复旧行为（P=T 可用，%s n=%d）' % (c4, n4))
R8.SNAP_MIN_RECOMP = 1
p_ck = _snap_park([100, -1], ckpt=True, K=90)
c5, n5 = R8.CORE.match(new_prompt, p_ck)
check(c5 == 'B' and n5 == 90, 'B2 保护：P=T 不可用时仍可回退检查点（%s n=%d）' % (c5, n5))

# R10 问题 3：thinking 开、客户端丢掉 reasoning（按 chat_template.jinja:117 重渲染成 "<think>\n\n<\/think>\n\n" + 回答）。
# 生成提示词以 "<think>" "\n"(198) 结尾；回传在同一位置是 "\n\n"(271) → 分叉在 P-1。end（K=P）按构造不可能命中，turn（K=最后一个 <|im_start|>）命中 B。
body = [(13 * 7919 + i * 31) % 240000 + 10 for i in range(9000)]
t1 = body + [TT, 77, 198, 248068, 198]
gen_r, gen_a2 = [500 + i for i in range(40)], [900 + i for i in range(12)]
t1gen = gen_r + [198, 248069, 271] + gen_a2 + [248046]
t2 = body + [TT, 77, 198, 248068, 271, 248069, 271] + gen_a2 + [248046, 198, TT, 872, 198] + [700 + i for i in range(30)] + [248046, 198] + [TT, 77, 198, 248068, 198]
check(R8.common_prefix(t2, t1 + t1gen) == len(t1) - 1, '问题 3：think 回传的分叉在 P-1（公共前缀 %d，P=%d）' % (R8.common_prefix(t2, t1 + t1gen), len(t1)))
check(R8.ckpt_position(t1, mode='auto') == len(body) and R8.ckpt_position(t1, mode='turn') == len(body)
      and R8.ckpt_position(t1, mode='end') == len(t1), '问题 3：auto 对 think 提示词 = turn（K=%d），end K=P' % R8.ckpt_position(t1, mode='auto'))
for mode, want in (('end', None), ('turn', 'B')):
    K = R8.ckpt_position(t1, mode=mode)
    pk3 = R8.Park('q3', t1 + t1gen, len(t1), len(t1) + len(t1gen) + 3, False, K, True, [], {}, None)
    c3, n3 = R8.CORE.match(t2, pk3)
    check(c3 == want and (n3 == K if want else n3 == 0),
          '问题 3：%s 检查点（K=%d）→ %s n=%d（期望 %s；重算 %d = 新内容 %d + 重渲染回答 %d + 轮首头 5）' % (
              mode, K, c3, n3, want, len(t2) - n3, len(t2) - len(body) - (7 + len(gen_a2) + 1) - 5, len(gen_a2) + 1))

# R10 问题 2：条件快照（r8_snap=2）。设备 kernel 在 CPU 上跑不了 → 用桩记录调用；核对：计划标 cond、带停止集合、
# 每个解码步只发一次条件 kernel（不走 _copy_groups）、force 由调度器侧 force_window 决定。
class SPx:
    def __init__(self, extra, stops, eos_ign=False):
        self.extra_args, self.prompt_logprobs = extra, None
        self.all_stop_token_ids, self.stop_token_ids, self.ignore_eos, self.max_tokens = set(stops), [], eos_ign, 64
rq = Req('cq', [1], extra={'r8_snap': 2}); rq.sampling_params = SPx({'r8_snap': 2}, {248046, 248044}); rq.eos_token_id = 248046
check(R8.stop_ids(rq) == (248044, 248046), '条件快照：停止集合 = all_stop_token_ids ∪ eos（%s）' % (R8.stop_ids(rq),))
rq2 = Req('cq2', [1]); rq2.sampling_params = SPx({}, set(), eos_ign=True); rq2.eos_token_id = 248046
check(R8.stop_ids(rq2) == (), 'ignore_eos：停止集合不含 eos')
check(R8.force_window(56, 64, 3) and R8.force_window(63, 64, 3) and not R8.force_window(55, 64, 3)
      and not R8.force_window(10, None, 3), 'force_window：离 max_tokens 不到 2 步（每步 1+3）才强制')
CONDC = []
R8._cond_snap = lambda runner, rid, ops, slot, snap, force: CONDC.append((rid, slot, force, len(ops), snap.get('cond'), snap.get('stop')))
COPIES.clear()
pc = conv(9000, 21)
rc = Req('cq', pc, extra={'r8_snap': 2}); rc.sampling_params = SPx({'r8_snap': 2}, {248046}); rc.eos_token_id = 248046
S.schedule()
S._get_local_prefix_cache_hit(rc)
S.kv_cache_manager.allocate_slots(rc, len(pc))
so = SO()
so.scheduled_new_reqs.append(NewReq('cq', tuple([b.block_id for b in m.req_to_blocks['cq']] for m in MGRS), 0))
so.num_scheduled_tokens = {'cq': len(pc)}
RUN.execute_model(so)
plc = R8.CORE.plans.get('cq')
check(plc is not None and plc['snap'] is not None and plc['snap']['cond'] and plc['snap']['stop'] == (248046,),
      '条件快照：计划带快照、cond=True、停止集合 (248046,)')
n_cp = len(COPIES)
for k, fz in enumerate((False, False, True)):
    R8.CORE.force = {'cq'} if fz else set()
    so = SO(); so.scheduled_cached_reqs.req_ids.append('cq'); so.scheduled_cached_reqs.num_computed_tokens.append(len(pc) + 4 * k)
    so.num_scheduled_tokens = {'cq': 4}
    RUN.execute_model(so)
check(len(COPIES) == n_cp and [(c[1], c[2], c[4]) for c in CONDC] == [(0, False, True), (1, False, True), (0, True, True)]
      and all(c[3] == len(STATE) for c in CONDC), '条件快照：每步一次条件 kernel（不走整拷），槽位轮换，force 照传：%s' % CONDC)
R8.CORE.force = set()
rc.output_token_ids = [5, 248046]; rc.num_computed_tokens = len(pc) + 8 + 3; rc.num_output_placeholders = 4
rc.status = Status('FINISHED_STOPPED')
S._free_request_blocks(rc)
pkc = R8.CORE.park
check(pkc is not None and pkc.rid == 'cq' and pkc.snap is not None and pkc.snap.get('cond'), '条件快照：停车带快照格')
R8.CORE.drop('selftest cond')
conserve('条件快照后')

# R10 第 5 轮：MTP 一步接受多个 token 时的判定时序（r10w4 的 ac15000：快照 P=15072 > 停车 token 15071 → 只能退回 B）。
E, X = 248046, 248044                                         # <|im_end|>、<|endoftext|>
def sim(steps, stops=(E, X)):
    """steps: 每步 (本步输入 = [last] + drafts, 本步接受的草稿 + 最后采样的 token)。prompt 1000 个已算完，输出从 steps[0] 的 last 开始。
    P = 每步开头已算 token 数（last 尚未算）。采到停止 token 后异步还会再起一步（在途），它的开头也判一次。返回 (各次拍时的 P, T)。"""
    P, out, latch, shots, stop_at = 1000, [steps[0][0][0]], False, [], None
    for inp, acc in steps:
        do, latch = R8.cond_decide(inp[0], inp[1:], out[-4:], stops, False, latch)
        if do:
            shots.append(P)
        if stop_at is not None:
            break                                                    # 在途步：只判开头
        P += len(acc)                                                # last + 被接受的草稿（= len(acc)：草稿数 + 1 个最后采样）
        out += acc
        if any(x in stops for x in out[1:]):
            stop_at = next(i for i, x in enumerate(out) if x in stops)
    return shots, 1000 + stop_at + 1
# (ii) 停止 token 是本步最后一个（修正/奖励 token）→ 下一步开头 last=E → 拍，P = T-1
sh, T = sim([([5, 6, 7, 8], [6, 7, 9]), ([9, 1, 2, 3], [1, E]), ([E, X, X, X], [X])])
check(sh and max(p for p in sh if p <= T) == T - 1, '条件快照 (ii)：停止 token 在步末 → 下一步开头拍，P=T-1（拍 %s，T=%d）' % (sh, T))
# (i) 停止 token 是被接受的草稿、后面同步还接受了 X（r10w4 的情形）→ 必须在本步开头拍（草稿里有 E）
sh, T = sim([([5, 6, 7, 8], [6, 7, 9]), ([9, 1, E, X], [1, E, X, X]), ([X, X, X, X], [X])])
ok = [p for p in sh if p <= T]
check(ok and T - max(ok) <= 4, '条件快照 (i)：停止 token 在步中（草稿被接受）→ 本步开头拍，P<=T 且 T-P<=4（拍 %s，T=%d）' % (sh, T))
# 锁存：停止之后的在途步（last=X）不再拍 → 有效格不被覆盖
d1, l1 = R8.cond_decide(X, [X, X, X], [1, E, X, X], (E, X), False, True)
check(not d1 and l1, '条件快照：锁存后不再拍')
d2, l2 = R8.cond_decide(5, [6, 7, 8], [1, 2, 3, 4], (E, X), False, False)
check(not d2 and not l2, '条件快照：普通步不拍、不锁存')

check(R8.SNAP and R8.SNAP_COND and os.environ.get('PAITON_FN_R8_SNAP') is None, 'R10 第 6 轮：默认快照模式 = cond（未设 env）')
check(R8._CK.get('dead') is None, '条件快照全程没有因异常停用（_CK.dead=%r）' % (R8._CK.get('dead'),))

# 14. C1 多检查点：位置选择 / 去重 / 匹配 / 预算；默认 CKPTS=1 时行为 = 单检查点。
TT = R8.TURN_TOKEN
# 14a. 位置选择（纯函数）
p_think = [1] * 9000 + [TT, 77, R8.NL_TOKEN, R8.THINK_TOKEN, R8.NL_TOKEN]      # 以 <think>\n 结尾 → auto=turn
pos1 = R8.ckpt_positions(p_think, mode='auto', n=1)
pos3 = R8.ckpt_positions(p_think, mode='auto', n=3, nat=4096)      # nat=4096：让 8192 成为自然步边界（纯函数测试）
check(pos1 == [('auto', 9000)], 'C1 位置：n=1 只返回 auto（%s）' % (pos1,))
check(pos3[0] == ('auto', 9000) and all(K != 9000 for _, K in pos3[1:]) and pos3[-1] == ('grid', 8192),
      'C1 位置：think 提示词 auto=turn，grid=8192，去重（%s）' % (pos3,))
p_short = [1] * 9000 + [TT] + [2] * 25 + [TT, 77, 198, 248069, 271]           # 最后一轮用户消息 26 token
pos_s = R8.ckpt_positions(p_short, mode='auto', n=3)
check([x[0] for x in pos_s] == ['auto', 'turn', 'uturn'] and pos_s[-1][1] == 9000,
      'C1 位置：最后一轮用户消息 <=64 且在末尾 tail 行内 → 第三位取 uturn（%s）' % (pos_s,))
p_60 = [1] * 9000 + [TT] + [2] * 59 + [TT, 77, 198, 248069, 271]             # aturn-uturn=60，但 P-uturn=65 > tail
pos_60 = R8.ckpt_positions(p_60, mode='auto', n=3)
check([x[0] for x in pos_60] == ['auto', 'turn', 'tail'] and pos_60[-1][1] == len(p_60) - R8.CKPT_TAIL,
      'C1 位置：uturn 超出末尾 tail 行 → 退到末尾 tail 检查点（%s）' % (pos_60,))
p_long = [1] * 9000 + [TT] + [2] * 2000 + [TT, 77, 198, 248069, 271]          # 最后一轮用户消息 2000 token
pos_l = R8.ckpt_positions(p_long, mode='auto', n=3, nat=4096)
check([x[0] for x in pos_l] == ['auto', 'turn', 'grid'] and pos_l[-1][1] == 8192,
      'C1 位置：最后一轮用户消息 >64 → 第三位取 grid（nat=4096）（%s）' % (pos_l,))
# R11 第 8 轮：不在自然步边界、也不在末尾 tail 行的 grid 必须丢弃（默认 nat=16384）
drop = []
pos_l2 = R8.ckpt_positions(p_long, mode='auto', n=3, dropped=drop)
check([x[0] for x in pos_l2] == ['auto', 'turn'] and ('grid', 8192, 'grid-not-natural') in drop,
      '免切策略：grid=8192 不是 16384 倍数 → 丢弃、只打 auto/turn（%s，drop=%s）' % (pos_l2, drop))
p16k = [7] * 16394                                       # 16K 纯文本：grid=12288 非自然边界
pos16 = R8.ckpt_positions(p16k, mode='auto', n=3)
check(pos16 == [('auto', 16394)] and pos16 == R8.ckpt_positions(p16k, mode='auto', n=1),
      '免切策略：PP16K 形态 CKPTS=3 与 =1 的位置完全相同（%s）' % (pos16,))
check(R8.ckpt_positions(p_short, mode='auto', n=1) == [('auto', len(p_short))],
      'C1 位置：n=1 不受新增 turn/uturn 影响')

# 14a2. R14 B2-W4：几何阶梯与消息边界锚点（纯函数；开关关时不改变任何位置）
_ll = R8.ladder_select([14000, 32768, 49152, 59995, 65536, 71995, 72000], 4096, 8)
check(_ll == [14000, 32768, 49152, 59995, 65536, 71995, 72000],
      '几何阶梯：设计稿附录 A 的 72K/8 轮候选 → 7 个（%s）' % (_ll,))
check(R8.ladder_select([14000, 32768, 49152, 59995, 65536, 71995, 72000], 4096, 3)
      == [65536, 71995, 72000], '几何阶梯：cap=3 保留最深的 3 个')
check(R8.ladder_select([14000, 32768, 49152, 59995, 65536, 71995, 72000], 4096, 8)
      == _ll, '几何阶梯：重复调用结果相同（绝对桶，不越丢越靠尾巴）')
check(R8.ladder_select([], 4096, 8) == [] and R8.ladder_select([8192], 4096, 8) == [8192],
      '几何阶梯：空/单点边界')
_pmsg = [R8.TURN_TOKEN] + [7] * 5000 + [R8.TURN_TOKEN] + [9] * 3000 + [R8.TURN_TOKEN, 77, 10]
check(R8.msg_anchor(_pmsg) == 5001, '消息边界：第二个 <|im_start|> 下标 = 5001（%d）' % R8.msg_anchor(_pmsg))
check(R8.msg_anchor([1, 2, 3]) == 0 and R8.msg_anchor([R8.TURN_TOKEN]) == 0,
      '消息边界：纯文本/只有一个 <|im_start|> → 0（不扫）')
_posb = R8.ckpt_positions(_pmsg, mode='end', n=3, nat=16384, msg=1, msg_keys=set())
check(any(nm.startswith('msg@') for nm, _ in _posb), '消息边界：BOUNDARY 打开时位置表含 msg@K（%s）' % (_posb,))
check(not any(nm.startswith('msg@') for nm, _ in R8.ckpt_positions(_pmsg, mode='end', n=3, nat=16384)),
      '消息边界：开关关时不出现 msg@（位置表与 rt3 相同）')
_pshort = [R8.TURN_TOKEN] + [7] * 3000 + [R8.TURN_TOKEN] + [9] * 3000 + [R8.TURN_TOKEN, 77, 10]
check(not any(nm.startswith('msg@') for nm, _ in R8.ckpt_positions(_pshort, mode='end', n=3, nat=16384, msg=1, msg_keys=set())),
      '消息边界：system 段 < MSG_MIN(4096) → 不切')
_ptail = [R8.TURN_TOKEN] + [7] * 5000 + [R8.TURN_TOKEN] + [9] * 100
check(not any(nm.startswith('msg@') for nm, _ in R8.ckpt_positions(_ptail, mode='end', n=3, nat=16384, msg=1, msg_keys=set())),
      '消息边界：P-K < MSG_TAILGAP(2048) → 不切')
_keyb = R8.prefix_key(_pmsg, 5001)
check(not any(nm.startswith('msg@') for nm, _ in R8.ckpt_positions(_pmsg, mode='end', n=3, nat=16384, msg=1, msg_keys={_keyb})),
      '消息边界：同一前缀已经在共享表（key 命中）→ 不重复切')
_Kb = 5001
check(not R8._ckpt_free(_Kb, 0, len(_pmsg), 16384, 64) and R8._ckpt_free(_Kb, 0, len(_pmsg), 16384, 64, allow=(_Kb,)),
      '消息边界：非自然步位置只有 allow 时才算免切（其余位置规则不变）')

# 14b. 多检查点匹配：取 <= 公共前缀的最大 K
pk_m = R8.Park('m1', list(range(10000)), 9900, 9950, False, 9000, True, [], {},
               ckpts=[{'name': 'auto', 'K': 9000, 'blocks': {}}, {'name': 'grid', 'K': 8192, 'blocks': {}}])
new = list(range(9500)) + [777]
case_m, n_m = R8.CORE.match(new, pk_m)
check(case_m == 'B' and n_m == 9000, 'C1 匹配：多检查点取最大 K<=公共前缀（%s n=%d）' % (case_m, n_m))
# 分叉落在 9000 之前 → 退到 grid 8192
new2 = list(range(8500)) + [888] * 500 + [999]
case_m2, n_m2 = R8.CORE.match(new2, pk_m)
check(case_m2 == 'B' and n_m2 == 8192, 'C1 匹配：分叉后取更早的 grid（%s n=%d）' % (case_m2, n_m2))
# 多检查点按卡片用 K <= 公共前缀；默认单检查点仍用 K+1（行为不变）
bound = list(range(8192)) + [777]
pk_b = R8.Park('m2', list(range(10000)), 9900, 9950, False, 8192, True, [], {},
               ckpts=[{'name': 'auto', 'K': 9000, 'blocks': {}}, {'name': 'grid', 'K': 8192, 'blocks': {}}])
cb, nb = R8.CORE.match(bound, pk_b)
check(cb == 'B' and nb == 8192, 'C1 匹配：多检查点 K==公共前缀 可用（%s n=%d）' % (cb, nb))
pk_s = R8.Park('m3s', list(range(10000)), 9900, 9950, False, 8192, True, [], {})
cs, ns = R8.CORE.match(bound, pk_s)
check(cs == 'B' and ns == 8192, 'R14 匹配：单检查点 K==公共前缀 命中（need=0；%s n=%d）' % (cs, ns))
R8.RESEND_KEEP = False
cs0, ns0 = R8.CORE.match(bound, pk_s)
check(cs0 is None, 'R14 匹配：RESEND_KEEP=0 回到旧 K+1 不命中（%s n=%d）' % (cs0, ns0))
R8.RESEND_KEEP = True

# 14c. 端到端：CKPTS=3 时一个请求拍 3 个检查点，块守恒；CKPTS=1 时回到 1 个
R8.CKPTS = 3
_nat0 = R8.NAT_MAX
R8.NAT_MAX = 4096                    # 让 8192 成为自然步边界，端到端验多检查点（生产 16384 下该 grid 会被丢弃）
run_request(Req('m3', conv(9000, 30)), gen=[1, 248046], placeholders=1)
pk3 = R8.CORE.park
ks = [c['K'] for c in (pk3.ckpts if pk3 else [])]
check(pk3 is not None and len(pk3.ckpts) == 3 and 8192 in ks and 9000 in ks and len(ks) == 3,
      'C1 端到端：CKPTS=3 拍到 3 个检查点（%s）' % (ks,))
conserve('C1 多检查点停车后')
# 从中间检查点续算：match 选 9000，_handover 从 9000 的块恢复；其余检查点的块下一步还池
p2m = pk3.tokens[:9001] + [TT, 42, 42] + list(range(100, 160))
n2m, _ = run_request(Req('m3r', p2m, extra={'r8_resume': 1}), gen=[7, 248046], placeholders=1)
check(n2m == 9000, 'C1 续算：从多检查点的 turn K=9000 命中（n=%d）' % n2m)
conserve('C1 多检查点续算后')
R8.NAT_MAX = _nat0
R8.CKPTS = 1
run_request(Req('m1c', conv(9000, 31)), gen=[1, 248046], placeholders=1)
pk1 = R8.CORE.park
check(pk1 is not None and len(pk1.ckpts) <= 1 and (not pk1.ckpts or pk1.ckpts[0]['K'] == pk1.K),
      'C1 端到端：CKPTS=1 回到单检查点（ckpts=%s K=%s）' % ([c['K'] for c in pk1.ckpts] if pk1 else None, pk1.K if pk1 else None))
conserve('C1 单检查点停车后')

# 14d. R14：原样重发保留"续算用的那个检查点"（C1 单停车路径，MULTI=0）
#      生产 v2.2 实测：同一 32K 提示词连续重发，首字 8.4s/0.35s 交替 —— 命中后重新停车只剩 auto(=P)，
#      下一次原样重发 L<=K 不命中 → 冷算；冷算后又拍出 turn、再命中，于是一好一坏。
R8.CKPTS = 3
pR = conv(9000, 41)
ns = []
_capR = __import__('io').StringIO()
with __import__('contextlib').redirect_stderr(_capR):
    _n, _ = run_request(Req('r14r0', pR), gen=[100, 248046], placeholders=1)
    ns.append(_n)
    _pk0 = R8.CORE.park
    _ck0 = next((c for c in (_pk0.ckpts or ()) if c.get('K') == len(pR) - 5), None) if _pk0 else None
    _ids0 = sorted(b.block_id for b in (_ck0.get('blocks') or {}).values()) if _ck0 else []
    for _i in range(1, 4):
        _n, _ = run_request(Req('r14r%d' % _i, pR), gen=[100 + _i, 248046], placeholders=1)
        ns.append(_n)
check(ns[0] == 0 and all(x == len(pR) - 5 for x in ns[1:]),
      'R14 原样重发 4 次：第 2–4 次全部命中 turn K=P-5（n=%s，重算 %d 词元）' % (ns, len(pR) - (ns[1] or 0)))
pkR = R8.CORE.park
_kr = [(c.get('name'), c.get('K'), bool(c.get('keep'))) for c in (pkR.ckpts if pkR else [])]
_ckR = next((c for c in (pkR.ckpts or ()) if c.get('keep') and c.get('K') == len(pR) - 5), None) if pkR else None
_idsR = sorted(b.block_id for b in (_ckR.get('blocks') or {}).values()) if _ckR else []
check(pkR is not None and any(c.get('keep') and c.get('K') == len(pR) - 5 for c in (pkR.ckpts or ())),
      'R14 重新停车保留旧检查点：ckpts=%s' % (_kr,))
check(bool(_ids0) and _idsR == _ids0,
      'R14 保留的检查点块不释放、不重拍：第 1 次 %s = 第 4 次 %s' % (_ids0, _idsR))
check(R8.CORE.c.get('keep_hit', 0) >= 3 and R8.CORE.c.get('resend_keep', 0) >= 3,
      'R14 计数：keep_hit=%s resend_keep=%s' % (R8.CORE.c.get('keep_hit'), R8.CORE.c.get('resend_keep')))
check('用的是保留的旧检查点' in _capR.getvalue(), 'R14 命中行带「用的是保留的旧检查点」标记')
conserve('R14 原样重发后')
# =0：逐位回到 59a3104 的交替（冷算/命中交替）；先丢掉上一步带 keep 的停车，从冷算起
R8.RESEND_KEEP = False
R8.CORE.drop('R14 reset')
ns0 = []
with __import__('contextlib').redirect_stderr(__import__('io').StringIO()):
    for _i in range(4):
        _n, _ = run_request(Req('r14z%d' % _i, pR), gen=[200 + _i, 248046], placeholders=1)
        ns0.append(_n)
check(ns0 == [0, len(pR) - 5, 0, len(pR) - 5],
      'R14 RESEND_KEEP=0：复现旧的一好一坏交替（n=%s）' % (ns0,))
R8.RESEND_KEEP = True
conserve('R14 RESEND_KEEP=0 后')

# 15. 放弃零重算快照后的运行配置：SNAP=0 + CASE_A=0 时任何快照函数都不被调用
#     （子进程独立 env；探针把快照函数全换成抛异常，再走一遍停车→续算）
import subprocess  # noqa: E402
_probe = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'r8_nosnap_probe.py')
_penv = dict(os.environ, PAITON_FN_R8_SNAP='0', PAITON_FN_R8_CASE_A='0', PAITON_FN_R8_CKPTS='3')
_pr = subprocess.run([sys.executable, '-I', _probe], env=_penv, stdout=subprocess.PIPE,
                     stderr=subprocess.STDOUT, text=True)
_plast = ((_pr.stdout or '').strip().splitlines() or [''])[-1]
check(_pr.returncode == 0 and 'NOSNAP PASS' in (_pr.stdout or ''),
      'SNAP=0/CASE_A=0：快照函数一次都没被调用（%s）' % _plast)

# 16. C3：多会话 + 跨会话共享前缀（子进程 MULTI=1；本进程 MULTI=0 的 C1 行为由上面全部用例覆盖）
_probe3 = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'r8_c3_probe.py')
_env3 = dict(os.environ, PAITON_FN_R8_MULTI='1', PAITON_FN_R8_SNAP='0', PAITON_FN_R8_CASE_A='0')
_p3 = subprocess.run([sys.executable, '-I', _probe3], env=_env3, stdout=subprocess.PIPE,
                     stderr=subprocess.STDOUT, text=True)
_last3 = ((_p3.stdout or '').strip().splitlines() or [''])[-1]
check(_p3.returncode == 0 and 'C3 RESULT PASS' in (_p3.stdout or '')
      and 'PASS 跨层 LRU 预备' in (_p3.stdout or '') and 'PASS 跨层 LRU 日志字节数' in (_p3.stdout or '')
      and 'PASS rt6c 服务节点：node_plan 给 service_node=1' in (_p3.stdout or '')
      and 'PASS rt6c mbind：调用 libnuma.mbind' in (_p3.stdout or '')
      and 'PASS rt6 NVMe 读回：优先从平板切' in (_p3.stdout or '')
      and 'PASS rt6 写盘：fsync 后 posix_fadvise(DONTNEED)' in (_p3.stdout or '')
      and 'PASS rt6 关盘：_mbind_headroom/_disk_repin/_disk_writer 0 次调用' in (_p3.stdout or ''),
      'C3 多会话/共享前缀/跨层 LRU + rt6 三处自测（子进程 MULTI=1）：%s' % _last3)
check(not R8.MULTI and 'host_offload' not in R8.CORE.c,
      'MULTI=0（本进程）：仍是单停车，CORE 计数器没有 C3 键')
check(not R8.TIMING and R8.CORE.tim is None,
      'TIMING 默认关：没有计时表（CORE.tim=None），关着时不取时间、不打 R8TIMING')

# 16b) R14 rt5：单停车路径（MULTI 未设）初始化不碰预算/平板 —— 逐位不变的最直接证明。
_orig_bp = R8.budget_plan
_orig_alloc = R8._slab_mmap_alloc


def _no_budget(*a, **k):
    raise AssertionError('MULTI=0 时不应调用 vstra_budget.plan()')


def _no_slab(*a, **k):
    raise AssertionError('MULTI=0 时不应预分配平板')


R8.budget_plan, R8._slab_mmap_alloc = _no_budget, _no_slab
try:
    _c0 = R8.R8Core([], lambda n: None, lambda b: None, lambda: 0, multi=True)
    check(_c0.multi is False and _c0.arena is None and R8.SLAB_V2 in (True, False),
          'R14 rt5：MULTI 未设时 R8Core.multi=False、arena=None，初始化不调用预算/平板（单停车路径不变）')
finally:
    R8.budget_plan, R8._slab_mmap_alloc = _orig_bp, _orig_alloc
check(R8.HOST_PIN_REQ is None and R8.SLAB_V2,
      'R14 rt5 默认：HOST_PIN_GB=auto（REQ=None）、SLAB_V2=1')
check(R8.SLAB_OVERFLOW == 'evict' and R8.SLAB_KEEP_IN_SLAB,
      'R14 rt5b/rt6b 默认：平板满 evict（禁止平板外 pinned），=alloc 才回旧行为')
check(R8.SLAB_EARLY and R8.SEG32_GIB == 1.35,
      'R14 rt6c 默认：平板早预留开、单段 32K=1.35 GiB（可覆盖）')

# 16c) R14 rt6：NVMe 层三处修复的 API/默认（真实用例在 r8_c3_probe 的 rt6 段）
check(hasattr(R8, 'budget_headroom_node') and R8._mbind_node1 is R8._mbind_headroom,
      'R14 rt6：budget_headroom_node 存在、_mbind_node1 是 _mbind_headroom 的兼容别名')
check(R8.DISK_ON is False and not R8.HOST_GB,
      'R14 rt6 默认：DISK_ON=False（DISK_DIR 空）、HOST_GB=0（平板/HOST_GB 走预算 S）')
_np = R8.budget_headroom_node(vb=None) if R8._VBUDGET is not None else (None, 'no-budget')
check(_np[0] is None or isinstance(_np[0], int),
      'R14 rt6：budget_headroom_node 单节点/无模块 → 不绑（%s）' % (_np[1],))

# 17. R14 B2-W4：消息边界切刀 + 完整几何退避（子进程 MULTI=1 BOUNDARY=1 GEOBACK=1）
_probe4 = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'r8_b4_probe.py')
_p4 = subprocess.run([sys.executable, '-I', _probe4], env=dict(os.environ), stdout=subprocess.PIPE,
                     stderr=subprocess.STDOUT, text=True)
_last4 = ((_p4.stdout or '').strip().splitlines() or [''])[-1]
check(_p4.returncode == 0 and 'C3 RESULT PASS' in (_p4.stdout or '')
      and 'PASS 中段编辑：必须命中' in (_p4.stdout or '')
      and 'PASS 消息边界：第二个同前缀请求命中共享锚点' in (_p4.stdout or ''),
      'R14 B2-W4 消息边界/几何退避自测（子进程 BOUNDARY=1 GEOBACK=1）：%s' % _last4)
if _p4.returncode != 0:
    print('\n'.join((_p4.stdout or '').splitlines()[-12:]), flush=True)

print('计数：', CORE_SAVED.counters())
print('RESULT %s（%d 项失败）' % ('PASS' if not FAILS else 'FAIL', len(FAILS)))
sys.exit(1 if FAILS else 0)
