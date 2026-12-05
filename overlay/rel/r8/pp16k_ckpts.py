#!/usr/bin/env python3
"""C1 首轮 prefill 代价：同一容器内交错测 PP 16K，多检查点（r8_ckpts=3）vs 单检查点（r8_ckpts=1）。

每条请求：~ctx token 的冷提示词 + max_tokens=1（流式，测 TTFT），唯一 session 前缀保证不命中上一次停车。
r8_park=1 让检查点计划生效；r8_resume=0 不续算；r8_ckpts 按请求覆盖，不需要重启容器。
打印 [pp16] 行给 win_r11w3.sh 收集；判据：多检查点 TTFT p50 对单检查点慢 <= 3%。
"""
import argparse
import os
import statistics
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, '..', 'r8'))
import r8_s1  # noqa: E402


class _A:
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default='http://127.0.0.1:8080')
    ap.add_argument('--model', default='Qwen3.8-Flash-Next')
    ap.add_argument('--log', default='')
    ap.add_argument('--out', default='/tmp/pp16k_ckpts')
    ap.add_argument('--ctx', type=int, default=16384)
    ap.add_argument('--rounds', type=int, default=3)
    ap.add_argument('--warmup', type=int, default=2)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ca = _A(); ca.base, ca.model, ca.log, ca.out = a.base, a.model, a.log, a.out
    cli = r8_s1.Cli(ca)
    body = cli.tok(r8_s1.doc(cli, a.ctx + 200, 97))
    got = {1: [], 3: []}
    seq = 0
    total = a.warmup * 2 + a.rounds * 2
    for i in range(total):
        ck = (3, 1)[i % 2]
        warm = i < a.warmup * 2
        seq += 1
        ids = cli.tok('Session %s. ' % os.urandom(4).hex()) + body[:a.ctx]
        rec = cli.complete('pp16_%02d_ck%d' % (seq, ck), ids, 1, stream=True,
                           xargs={'r8_park': 1, 'r8_resume': 0, 'r8_ckpts': ck})
        ttft = rec.get('ttft')
        if ttft is None:
            print('[pp16] ckpts=%d seq=%d FAIL ttft=None wall=%.3f' % (ck, seq, rec.get('wall', -1)), flush=True)
            continue
        if warm:
            print('[pp16] WARM ckpts=%d seq=%d ttft=%.3fs wall=%.3fs' % (ck, seq, ttft, rec['wall']), flush=True)
            continue
        got[ck].append(ttft)
        print('[pp16] ckpts=%d seq=%d prompt=%d ttft=%.3fs wall=%.3fs' % (
            ck, seq, len(ids), ttft, rec['wall']), flush=True)
    m3 = statistics.median(got[3]) if got[3] else -1
    m1 = statistics.median(got[1]) if got[1] else -1
    ratio = (m3 / m1) if (m1 and m1 > 0) else -1
    ok = ratio > 0 and ratio <= 1.03
    print('[pp16] SUMMARY ctx=%d rounds=%d ckpts3_p50=%.4fs ckpts1_p50=%.4fs ratio=%.4f <=1.03 %s' % (
        a.ctx, a.rounds, m3, m1, ratio, 'PASS' if ok else 'FAIL'), flush=True)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
