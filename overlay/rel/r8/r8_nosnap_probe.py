#!/usr/bin/env python3
"""SNAP=0 + CASE_A=0 专项探针（由 r8_selftest.py 用独立 env 起子进程跑）。

目的：证明在"放弃零重算快照"的配置下，任何快照函数都不会被调用。
做法：把 _cond_snap / _snap_nc_copy / _snap_alloc / _snap_read / _cond_kernel / _cond_tables /
cond_decide 全部换成"一被调用就抛异常"；然后走一遍真实的 R8Core 生命周期：
  入场（建检查点计划）→ worker 登记源块 → 在检查点位置拍检查点 → 结束停车
  → 同一提示词再入场（hit B）→ worker 恢复转交 → worker_snapshot / snap_points。
如果配置没生效（SNAP 或 CASE_A 仍开着），快照路径会被走到 → 探针失败。
退出码 0 且最后一行 "NOSNAP PASS" 才算过。
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r8_park as R8  # noqa: E402

FAILS = []


def check(cond, msg):
    print(('PASS ' if cond else 'FAIL ') + msg, flush=True)
    if not cond:
        FAILS.append(msg)


def boom(name):
    def _f(*a, **kw):
        raise AssertionError('快照函数被调用了：%s' % name)
    return _f


for _n in ('_cond_snap', '_snap_nc_copy', '_snap_alloc', '_snap_read', '_cond_kernel',
           '_cond_tables', 'cond_decide'):
    setattr(R8, _n, boom(_n))


class Blk:
    _n = 0

    def __init__(self):
        Blk._n += 1
        self.block_id = Blk._n
        self.ref_cnt = 0


class Pool:
    def __init__(self):
        self.free = [Blk() for _ in range(2000)]

    def get(self, n):
        if len(self.free) < n + 1:
            return None
        out, self.free = self.free[:n], self.free[n:]
        return out

    def put(self, blks):
        self.free.extend(blks)


POOL = Pool()
KINDS = [('state', None)] * 5 + [('attn', 16)]
C = R8.R8Core(KINDS, POOL.get, POOL.put, lambda: len(POOL.free))

check(R8.SNAP is False, 'SNAP=0 生效（R8.SNAP=%r）' % (R8.SNAP,))
check(R8.CASE_A is False, 'CASE_A=0 生效（R8.CASE_A=%r）' % (R8.CASE_A,))
check(R8.CKPTS == 3, 'CKPTS=3 生效（%r）' % (R8.CKPTS,))

P = [7] * 4990 + [R8.TURN_TOKEN] + [8] * 10   # 末尾有一个轮首：auto=end=5001、turn=4990（两个检查点 → 命中按 K<=c）
OUT = [501, 502, 248046]
rid = 'p1'
case, n, blocks = C.on_admit(rid, P, {})
check(case is None and n == 0 and blocks is None, '第一轮入场：没有停车可匹配')
pl = C.plans.get(rid)
check(pl is not None and pl.get('snap') is None, '计划存在且没有申请快照块（snap=None）')
check(pl is not None and len(pl['ckpts']) >= 1, '计划里有 %d 个检查点' % (len(pl['ckpts']) if pl else -1))

# worker 登记源块（每组一个首块；注意力组的块只在停车/转交时用）
src_ids = [[b.block_id] for b in POOL.get(len(KINDS))]
C.worker_new_req(rid, src_ids)
for ck in list(pl['ckpts']):
    C.worker_chunk_done(rid, ck['K'])
check(all(ck['captured'] for ck in pl['ckpts']), '所有检查点都已拍（%s）' % [ck['K'] for ck in pl['ckpts']])

attn_need = -(-(len(P) + len(OUT)) // 16) + 2


def pop_blocks():
    return [[POOL.get(1)[0]] for _ in range(5)] + [POOL.get(attn_need)]


parked = C.on_finish(rid, 'FINISHED_STOPPED', P, OUT, len(P) + len(OUT) - 1, 0, 0, pop_blocks, {})
pk = C.park
check(parked and pk is not None and pk.rid == rid, '第一轮结束：停车成功')
check(pk is not None and pk.snap is None, '停车不带快照（pk.snap=None）')
check(C.c.get('hit_S', 0) == 0, '计数：hit_S=0')

# 第二轮：原样重发 + 追加 → 应命中检查点（B），不碰快照
P2 = P + [701, 702, 703]
src2 = [[b.block_id] for b in POOL.get(len(KINDS))]
case2, n2, blocks2 = C.on_admit('p2', P2, {})
check(case2 == 'B' and n2 > 0, '第二轮命中 B（case=%r n=%r）' % (case2, n2))
check(C.c['hit_B'] == 1 and C.c.get('hit_S', 0) == 0, '计数：hit_B=1、hit_S=0')
ops = C.worker_new_req('p2', src2)
check(bool(ops) and len(ops) == 5, '恢复转交 %d 组' % (len(ops or ()),))
check(all(isinstance(b, int) for _, s, d in (ops or ()) for b in (s, d)),
      '恢复转交的源/目标都是整数下标（KVCacheBlock 已过 .block_id）')
check(C.worker_snapshot('p2') is None, 'worker_snapshot 返回 None（没有快照可拍）')
check(C.snap_points(pk) == [], 'snap_points 为空（停车没有快照）')

# 请求级 r8_snap=1 也不能绕过 SNAP=0（r8_s1.py 的 _do_shape_ckpt 给 T1 传的就是 r8_snap=1）
C3 = R8.R8Core(KINDS, POOL.get, POOL.put, lambda: len(POOL.free))
case3, _, _ = C3.on_admit('p3', [9] * 6000, {'r8_snap': 1})
pl3 = C3.plans.get('p3')
check(case3 is None and pl3 is not None and pl3.get('snap') is None,
      '请求级 r8_snap=1 在 SNAP=0 下被忽略（plan snap=None）')

print('NOSNAP %s（%d 项失败）' % ('PASS' if not FAILS else 'FAIL', len(FAILS)), flush=True)
sys.exit(0 if not FAILS else 1)
