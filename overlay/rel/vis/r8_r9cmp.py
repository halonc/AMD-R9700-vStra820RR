#!/usr/bin/env python3
"""R8 阶段 1：覆盖层改动后"R9 长度矩阵"复核（只用标准库；python3 -I 运行）。

读 r9_t.py lmtail 存下的原始响应（*_lm_L<L>_<k>.json），对每个长度 L：
  (i)  本次两遍（run1 vs run2）prompt logprob 逐位相同的位置数 / 总数
  (ii) 本次 run1 vs 参照目录 run1（R9 最终版 r9b F，同一文本同一 token 序列）逐位相同的位置数 / 总数

豁免规则（R15 修正，依据 docs/R15-FD分析_Fable_20261204.md §5.1）：
  L = 16384 + 尾巴。尾巴 <= 豁免上限时，第二步是单请求续算/解码步，走生产的
  R4_CONT_DEC_M 解码路径（或 <=64 行的整步解码路径），这条路径本来就不逐位可复现
  （R9 文档 + r15b1 的 B0 自身两遍也不一致）。因此只判 [1,16384) 逐位相同；
  被豁免的尾巴另打一行只记录的 |Δ| 统计（F 与 B0 并排），不进 PASS/FAIL。
  豁免上限 = max(64, 该组 CONT_DEC_M)：CONT_DEC_M 从 --cont-dec-m 或 --env-file 的
  启动/env 行读；读不到按 640（并在输出里注明）。--dec-tail-max 可直接指定上限
  （=64 即旧行为，用于复现 r14/r15 的 FAIL）。
  尾巴 > 上限的长度不豁免，要求全长逐位相同（例如 L=17100 尾巴 716 行 > 640，
  第二步走整层搬运的精确路径）。

用法：
  python3 -I r8_r9cmp.py --var DIR --ref DIR --lens 12450,...
  # 从组的 START/env 行读 CONT_DEC_M：
  python3 -I r8_r9cmp.py --var F-lmnat --ref B0-lmnat --lens 16500 \
      --env-file /var/lib/vstra/r15/results/r15b1/win.out
  # 复现旧 FAIL：
  python3 -I r8_r9cmp.py ... --lens 16500 --dec-tail-max 64

输出行都以 `R9CMP ` 开头；判定器只取 `R9CMP SUMMARY`，TAIL/INFO 行只记录。
"""
import argparse
import glob
import json
import os
import re
import sys

STEP = 16384
FALLBACK_CONT_DEC_M = 640
RE_CDM = [
    re.compile(r'PAITON_FN_R4_CONT_DEC_M=(\d+)'),
    re.compile(r'(?<![A-Za-z0-9_])CONT_DEC_M=(\d+)'),
]


def load(d, L, k):
    fs = sorted(glob.glob(os.path.join(d, '*_lm_L%d_%d.json' % (L, k))))
    if not fs:
        return None
    try:
        with open(fs[0], encoding='utf-8') as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def lp(j):
    """位置 -> {token_id(str): logprob}。"""
    rec, n = j['rec'], j['prompt_len']
    plp = rec.get('plp') or []
    off = n - len(plp)
    out = {}
    for i, e in enumerate(plp):
        if e:
            out[off + i] = {k: float(v['logprob']) for k, v in e.items()}
    return out


def cmp(a, b, hi=None):
    """逐位相同的位置数 / 可比位置数（按 top-k 词表元组严格相等）。"""
    pos = [p for p in a if p in b and (hi is None or p < hi)]
    ok = 0
    for p in pos:
        if set(a[p]) == set(b[p]) and all(a[p][k] == b[p][k] for k in a[p]):
            ok += 1
    return ok, len(pos)


def tailstat(a, b, lo, hi):
    """[lo,hi) 上每位置 max|Δlogprob| 的 n/exact/p50/p90/max（只记录）。"""
    ds = []
    exact = 0
    for p in range(lo, hi):
        if p not in a or p not in b:
            continue
        ka, kb = set(a[p]), set(b[p])
        if ka != kb:
            d = float('inf')                 # 词表不同：按不一致记，不进分位数
        else:
            d = max(abs(a[p][k] - b[p][k]) for k in ka)
            if d == 0:
                exact += 1
        ds.append(d)
    fin = sorted(x for x in ds if x != float('inf'))
    n = len(ds)
    if not fin:
        return {'n': n, 'exact': exact, 'p50': None, 'p90': None,
                'max': float('inf') if ds else None}
    return {'n': n, 'exact': exact,
            'p50': fin[len(fin) // 2],
            'p90': fin[int(0.9 * (len(fin) - 1))],
            'max': float('inf') if len(fin) != n else fin[-1]}


def fmt_tail(t):
    if not t or t['n'] == 0:
        return 'n=0'
    def f(x):
        return 'n/a' if x is None else '%.2e' % x
    return 'n=%d exact=%d p50=%s p90=%s max=%s' % (
        t['n'], t['exact'], f(t['p50']), f(t['p90']), f(t['max']))


def read_cont_dec_m(paths, group=None):
    """从启动/env 行里读 CONT_DEC_M。返回 (value, source) 或 (None, None)。

    给了 group 时只看以该组名开头的行（win.out 里多组混排时用）；否则取文件里
    最后一次出现（更推荐传该组自己的 dockercmd.txt）。
    """
    for path in paths:
        if not path or not os.path.isfile(path):
            continue
        try:
            with open(path, encoding='utf-8', errors='replace') as f:
                lines = f.readlines()
        except OSError:
            continue
        val = None
        for line in lines:
            if group and not re.match(r'\s*%s\b' % re.escape(group), line):
                continue
            for rx in RE_CDM:
                for m in rx.finditer(line):
                    val = int(m.group(1))
        if val is not None:
            return val, path
    return None, None


def effective_cap(a):
    if a.dec_tail_max is not None:
        return max(0, int(a.dec_tail_max)), '--dec-tail-max'
    if a.cont_dec_m is not None:
        return max(64, int(a.cont_dec_m)), '--cont-dec-m'
    val, src = read_cont_dec_m(a.env_file, a.env_group)
    if val is not None:
        return max(64, val), 'env:%s' % src
    return max(64, FALLBACK_CONT_DEC_M), 'fallback(640，未读到 CONT_DEC_M)'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--var', required=True)
    ap.add_argument('--ref', required=True)
    ap.add_argument('--lens', required=True)
    ap.add_argument('--cont-dec-m', type=int, default=None,
                    help='该组 PAITON_FN_R4_CONT_DEC_M（豁免上限 = max(64, N)）')
    ap.add_argument('--env-file', action='append', default=[],
                    help='从组启动/env 行里读 CONT_DEC_M，可重复（推荐传该组 dockercmd.txt）')
    ap.add_argument('--env-group', default='', help='只看以该组名开头的行（如 B0）')
    ap.add_argument('--dec-tail-max', type=int, default=None,
                    help='直接指定尾巴豁免上限（64 = 旧行为，复现 FAIL）')
    a = ap.parse_args()

    cap, src = effective_cap(a)
    print('R9CMP INFO dec_tail_max=%d source=%s（尾巴 <= 该值只判前 %d，尾巴统计只记录）'
          % (cap, src, STEP))
    bad = 0
    for L in [int(x) for x in a.lens.split(',')]:
        v1, v2, r1 = load(a.var, L, 1), load(a.var, L, 2), load(a.ref, L, 1)
        if v1 is None or v2 is None or r1 is None:
            print('R9CMP L=%d 缺文件（var1 %s var2 %s ref1 %s）→ FAIL'
                  % (L, v1 is not None, v2 is not None, r1 is not None))
            bad += 1
            continue
        A, B, R = lp(v1), lp(v2), lp(r1)
        rem = L % STEP
        tail = L > STEP and 0 < rem <= cap
        hi = STEP if tail else None
        e12, n12 = cmp(A, B, hi)
        e1r, n1r = cmp(A, R, hi)
        f12, m12 = cmp(A, B)
        f1r, m1r = cmp(A, R)
        ok = e12 == n12 and e1r == n1r and n12 > 0
        bad += 0 if ok else 1
        tag = ''
        if tail:
            tag = ' [尾巴 %d 行 <=%d：只判前 %d]' % (rem, cap, STEP)
        elif L > STEP:
            tag = ' [尾巴 %d 行 >%d：全长判]' % (rem, cap)
        print('R9CMP L=%d%s run1-vs-run2 %d/%d（全长 %d/%d）| run1-vs-ref %d/%d（全长 %d/%d）→ %s'
              % (L, tag, e12, n12, f12, m12, e1r, n1r, f1r, m1r,
                 'PASS' if ok else 'FAIL'))
        if L > STEP:
            # 只记录：被豁免（或 >64 行）尾巴的 |Δ| 统计，F 与 B0 并排
            r2 = load(a.ref, L, 2)
            tF12 = tailstat(A, B, STEP, L)
            tF1R = tailstat(A, R, STEP, L)
            tB012 = tailstat(R, lp(r2), STEP, L) if r2 is not None else None
            print('R9CMP TAIL L=%d rows=%d | F(run1-vs-run2) %s | F(run1)-vs-B0(run1) %s'
                  ' | B0(run1-vs-run2) %s%s'
                  % (L, L - STEP, fmt_tail(tF12), fmt_tail(tF1R), fmt_tail(tB012),
                     '' if r2 is not None else '（B0 run2 缺）'))
    print('R9CMP SUMMARY %s（FAIL %d）' % ('PASS' if not bad else 'FAIL', bad))
    return 0 if not bad else 1


if __name__ == '__main__':
    sys.exit(main())
