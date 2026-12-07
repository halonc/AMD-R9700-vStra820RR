#!/usr/bin/env python3
"""R8 S1 窗口的客户端测试（在 the host 上对测试服务跑；只用标准库）。输出以 [s1] 开头，原始响应存 --out。

子命令：
  case   --ctx 8192 --suffix 30 [--variant A|B]   正确性：T1 → T2 续算（logprobs + prompt_logprobs，r8_resume=1）
                                                 → T2 冷算 ×2（r8_resume=0 r8_park=0 r8_split_at=n）→ T2 冷算不切块 ×1
         比较：生成的前 32 个 token 是否相同 + 逐 token |Δlogprob|；续算点 n 之后 prompt 位置的 |Δlogprob|
         （续算 vs 切块冷算 = 门槛；冷算 vs 冷算 = 噪声底；切块 vs 不切块 = 切块本身的影响）。
         variant A：T2 = T1 全部 token + 新用户轮（结束时若有在途步，模块会降级成 B，日志里看 hit A/B）
         variant B：T2 = T1 prompt + 改过结尾的助手段 + 新用户轮（客户端剥 thinking / 改结尾的情形）
  needle --ctx 32768                             32K 开头写一个事实，T2、T3 都续算，T3 问那个事实
  speed  --ctx 8192,32768,100000 --suffix 200    TTFT / 总时间：T2、T3 续算 vs 同 prompt 冷算（stream，测首 token）
  between --ctx 32768                            T1 → 无关短请求 → 回来 T2（看停车是保留还是被清掉）
  shape --kind resend --ctx 8192                 C1：T2 提示词与 T1 完全相同（多检查点应落到 turn，重算 <=16）
  shape --kind tailswap:<n> --ctx 32768 --rows 60 C1：换掉 T1 最后 n 个用户词元（20 落 uturn，2000 落 grid）
n（续算点）从容器日志的 "[r8] hit X req=... n=..." 行读（模式 r4b200kb16c 没有 --enable-prompt-tokens-details，
usage 里没有 cached_tokens）。
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.request

# think 结束标签。不在源码里写字面量：DeepSeek 系模型读到后在思考里原样抄出来会把自己的思考截断（见 work/r10/HANDOFF）。
TC = '<' + '/think>'

IM_START, IM_END = 248045, 248046
VARS = {                       # matrix / pp 的变体 → 续算请求（以及冷算对照）带的 vllm_xargs
    'dec': {},                                   # 默认（覆盖层 R4_CONT_DEC_M 自动：64 < 行数 <= X 走解码路径）
    'dec4k': {'r8_pfdec': 1},                    # 强制走解码路径（上限放宽到 4096 行，测曲线用）
    'old': {'r8_pfdec': 0, 'r8_pfrt': 0},        # 旧路径：> 64 行走 prefill（整层搬冷专家）
    'step64': {'r8_pfdec': 0, 'r8_resume_step': 64},   # 调度器分步：每步 <= 64 行
    'rstat': {'r8_rstat': 1},                    # 默认路径 + 路由统计（每层同步，时间不算数）
    'rstatold': {'r8_rstat': 1, 'r8_pfdec': 0},
    'rt': {'r8_pfrt': 1},                        # 强制"只搬路由到的冷专家"（上限 4096 行）
    'oldx': {'r8_pfdec': 0, 'r8_pfrt': 0},       # 旧路径（两个新开关都关）
}


def vram_mib():
    try:
        return int(open('/sys/class/drm/card1/device/mem_info_vram_used').read()) // 2 ** 20
    except (OSError, ValueError):
        return -1


class Cli:
    def __init__(self, a):
        self.base, self.model, self.log, self.out = a.base.rstrip('/'), a.model, a.log, a.out
        os.makedirs(self.out, exist_ok=True)
        self.seq = 0

    def post(self, path, body, timeout=3600):
        r = urllib.request.urlopen(urllib.request.Request(self.base + path, json.dumps(body).encode(),
                                                          {'Content-Type': 'application/json'}), timeout=timeout)
        return json.load(r)

    def tok(self, text):
        return self.post('/tokenize', {'model': self.model, 'prompt': text, 'add_special_tokens': False})['tokens']

    def chat_ids(self, messages, tools=None, think=False, effort=None):
        kw = {'enable_thinking': bool(think)}
        if effort:
            kw['reasoning_effort'] = effort
        body = {'model': self.model, 'messages': messages, 'add_generation_prompt': True, 'chat_template_kwargs': kw}
        if tools:
            body['tools'] = tools
        return self.post('/tokenize', body)['tokens']

    def detok(self, ids):
        return self.post('/detokenize', {'model': self.model, 'tokens': list(ids)})['prompt']

    def logpos(self):
        try:
            return os.path.getsize(self.log)
        except OSError:
            return 0

    def next_seq(self):
        self.seq += 1
        return self.seq

    def r8_lines(self, a, b=None):
        try:
            with open(self.log, 'rb') as f:
                f.seek(a)
                d = f.read((b or self.logpos()) - a).replace(b'\x00', b'').decode('utf-8', 'replace')
        except OSError:
            return []
        return [ln for ln in d.splitlines() if '[r8]' in ln or 'C3 NVMe' in ln]

    def complete(self, name, ids, max_tokens, xargs=None, plp=False, stream=False, extra=None):
        self.seq += 1
        body = {'model': self.model, 'prompt': ids, 'max_tokens': max_tokens, 'temperature': 0, 'logprobs': 1,
                'return_token_ids': True}
        if extra:
            body.update(extra)
        if plp:
            body['prompt_logprobs'] = 1
        if xargs:
            body['vllm_xargs'] = xargs
        p0, t0 = self.logpos(), time.time()
        if stream:
            body['stream'] = True
            body['stream_options'] = {'include_usage': True}
            body.pop('logprobs')
            usage = None
            req = urllib.request.Request(self.base + '/v1/completions', json.dumps(body).encode(),
                                         {'Content-Type': 'application/json'})
            ttft, text = None, ''
            with urllib.request.urlopen(req, timeout=3600) as r:
                for raw in r:
                    line = raw.decode('utf-8', 'replace').strip()
                    if not line.startswith('data:') or line == 'data: [DONE]':
                        continue
                    dd = json.loads(line[5:])
                    usage = dd.get('usage') or usage
                    ch = dd.get('choices') or [{}]
                    if ttft is None and ch[0].get('text'):
                        ttft = time.time() - t0
                    text += ch[0].get('text') or ''
            rec = {'name': name, 'ttft': ttft, 'wall': time.time() - t0, 'text': text, 'usage': usage}
        else:
            d = self.post('/v1/completions', body)
            ch = d['choices'][0]
            lp = ch.get('logprobs') or {}
            rec = {'name': name, 'wall': time.time() - t0, 'text': ch.get('text'),
                   'gen_ids': ch.get('token_ids'), 'gen_lp': lp.get('token_logprobs'), 'gen_tok': lp.get('tokens'),
                   'plp': ch.get('prompt_logprobs'), 'finish': ch.get('finish_reason'), 'usage': d.get('usage')}
        time.sleep(0.3)
        rec['vram'] = vram_mib()
        rec['r8'] = self.r8_lines(p0)
        m = [re.search(r'hit (\w) req=\S+ n=(\d+)', ln) for ln in rec['r8']]
        m = [x for x in m if x]
        rec['hit'] = (m[-1].group(1), int(m[-1].group(2))) if m else None
        with open(os.path.join(self.out, '%03d_%s.json' % (self.seq, name)), 'w') as f:
            json.dump({'prompt_len': len(ids), 'xargs': xargs, 'rec': rec}, f)
        print('[s1]   %-24s prompt=%6d wall=%.2fs%s hit=%s vram=%d %s' % (
            name, len(ids), rec['wall'], (' ttft=%.3fs' % rec['ttft']) if rec.get('ttft') is not None else '',
            rec['hit'], rec['vram'], ' | '.join(x.split('[r8] ', 1)[-1][:90] for x in rec['r8'][-2:])), flush=True)
        return rec


def doc(cli, n_tokens, seed):
    """确定性的长文：重复拼接本机上的一份文本流（与 cache_dbg 相同来源不必要；这里只要可重复）。"""
    base = ('Section %d. The committee reviewed item %d and recorded the outcome in the ledger. ' * 4)
    parts, k = [], 0
    while True:
        parts.append(base % ((seed + k), (seed * 7 + k) % 997, (seed + k + 1), k, (seed + k + 2), k + 1, seed + k + 3, k + 2))
        k += 1
        if k % 50 == 0 and len(cli.tok(''.join(parts))) >= n_tokens:
            break
    ids = cli.tok(''.join(parts))
    return cli.post('/detokenize', {'model': cli.model, 'tokens': ids[:n_tokens]})['prompt']


def plp_map(rec, ids):
    out = {}
    plp = rec.get('plp') or []
    off = len(ids) - len(plp)
    for i, e in enumerate(plp):
        p = off + i
        if e and str(ids[p]) in e:
            out[p] = float(e[str(ids[p])]['logprob'])
    return out


def cmp_gen(a, b, k=32):
    ga, gb = (a.get('gen_ids') or [])[:k], (b.get('gen_ids') or [])[:k]
    same = sum(1 for x, y in zip(ga, gb) if x == y)
    first = next((i for i, (x, y) in enumerate(zip(ga, gb)) if x != y), None)
    la, lb = a.get('gen_lp') or [], b.get('gen_lp') or []
    upto = first if first is not None else min(len(la), len(lb), k)
    d = [abs(la[i] - lb[i]) for i in range(upto)]
    return 'tokens same %d/%d first_diff=%s maxΔlp(same prefix)=%.2e' % (same, min(len(ga), len(gb)), first, max(d) if d else 0)


def cmp_plp(a, b, ids, lo):
    A, B = plp_map(a, ids), plp_map(b, ids)
    pos = [p for p in A if p in B and p >= lo]
    if not pos:
        return 'n/a', None
    d = sorted(abs(A[p] - B[p]) for p in pos)
    st = {'n': len(d), 'max': d[-1], 'mean': sum(d) / len(d), 'p50': d[len(d) // 2], 'p90': d[int(0.9 * (len(d) - 1))],
          'exact': sum(1 for x in d if x == 0), 'dnll': sum(B[p] - A[p] for p in pos) / len(pos),
          'nllA': -sum(A[p] for p in pos) / len(pos)}
    return ('n=%(n)d p50=%(p50).2e p90=%(p90).2e max=%(max).2e mean=%(mean).2e exact=%(exact)d '
            'ΔNLL(前-后)=%(dnll)+.3e NLL前=%(nllA).3f' % st), st


def turn1(cli, ctx, seed, tag, max_tokens=64, xargs=None):
    msgs = [{'role': 'system', 'content': 'You are a careful assistant.'},
            {'role': 'user', 'content': 'Session %s. Read this document.\n\n%s\n\nSummarize item %d in one sentence.' % (
                tag, doc(cli, ctx, seed), seed % 997)}]
    ids = cli.chat_ids(msgs)
    r = cli.complete(tag + '_T1', ids, max_tokens, xargs=xargs)
    return msgs, ids, r


def do_case(cli, a):
    rx = dict(VARS[a.rvar]) if a.rvar else (json.loads(a.rxargs) if a.rxargs else {})
    tag = 'c%d_s%d_%s_t%d%s%s_%s' % (a.ctx, a.rows or a.suffix, a.variant, a.t1_max, 'fb' if a.force_b else '',
                                     ('_' + a.vtag) if a.vtag else '', os.urandom(3).hex())
    print('[s1] CASE %s rxargs=%s' % (tag, rx), flush=True)
    msgs, ids1, r1 = turn1(cli, a.ctx, 11, tag, a.t1_max, {'r8_force_b': 1} if a.force_b else None)
    gen = list(r1.get('gen_ids') or cli.tok(r1.get('text') or ''))     # return_token_ids 不支持时退回重新切词（不保证逐 token 一致）
    newq = cli.tok('<|im_end|>\n<|im_start|>user\n' + ('Now answer more questions. ' * (a.suffix // 6 + 1)))[:a.suffix]
    tail = cli.tok('<|im_end|>\n<|im_start|>assistant\n<think>\n\n' + TC + '\n\n')
    if a.rows:                               # 续算段正好 a.rows 行（end 检查点：n = len(ids1)）
        # 2026-11-30：确认新用户轮的填充是自然文本（load_fill 在 main 里接上），并把用的是哪份文本打出来
        nf = len(FILL.get('ids') or [])
        print('[s1]   FILL 文本 %s：%d token（off=20000 n=6000）%s' % (
            a.filltext, nf, '已加载' if nf else '!!! 没加载到（文件不存在或太短）→ 回退到重复句，判别力下降'), flush=True)
        ids2 = exact_rows(cli, ids1, gen, a.rows)
    elif a.variant == 'A':
        body = gen if (gen and gen[-1] == IM_END) else gen + [IM_END]
        ids2 = ids1 + body[:-1] + newq + tail
    else:
        ids2 = ids1 + gen[:max(1, len(gen) - 6)] + cli.tok(' (edited).') + newq + tail
    if a.t1_max <= 1 and not a.rows:                       # 诊断：T1 只出 1 个 token（结束在 prefill 步、没有在途步）→ T2 = T1 + 那 1 个 token + 新轮
        ids2 = ids1 + gen[:1] + newq + tail
    # 冷算夹在续算前后（热集合随请求变化，冷算之间也不逐位相同）：cold0 在续算之前，预计 n = len(ids1)（end 模式）
    c_pre = cli.complete(tag + '_T2cold0', ids2, 32, xargs=dict(rx, r8_resume=0, r8_park=0, r8_split_at=len(ids1)), plp=True)
    rr = cli.complete(tag + '_T2resume', ids2, 32, xargs=dict(rx, r8_resume=1), plp=True)
    if not rr['hit']:
        print('[s1]   !!! 没有续算（hit=None）→ 本例不判', flush=True)
        return
    case, n = rr['hit']
    c1 = cli.complete(tag + '_T2cold1', ids2, 32, xargs=dict(rx, r8_resume=0, r8_park=0, r8_split_at=n), plp=True)
    c2 = cli.complete(tag + '_T2cold2', ids2, 32, xargs=dict(rx, r8_resume=0, r8_park=0, r8_split_at=n), plp=True)
    c0 = cli.complete(tag + '_T2coldnosplit', ids2, 32, xargs={'r8_resume': 0, 'r8_park': 0}, plp=True)
    if a.refvar:                             # 参照路径（例如 old）的同切块冷算：与 rt 的比较在下面按"相对噪声 + 生成"判
        cref = cli.complete(tag + '_T2coldref', ids2, 32, xargs=dict(VARS[a.refvar], r8_resume=0, r8_park=0, r8_split_at=n), plp=True)
    s_rc, m_rc = cmp_plp(rr, c1, ids2, n + 1)
    s_cc, m_cc = cmp_plp(c1, c2, ids2, n + 1)
    s_sp, _ = cmp_plp(c1, c0, ids2, n + 1)
    s_r0, m_r0 = cmp_plp(rr, c_pre, ids2, n + 1)
    s_01, m_01 = cmp_plp(c_pre, c1, ids2, n + 1)
    print('[s1]   %s n=%d | 生成 resume-vs-cold1 %s | cold1-vs-cold2 %s | resume-vs-cold0 %s | cold0-vs-cold1 %s' % (
        case, n, cmp_gen(rr, c1), cmp_gen(c1, c2), cmp_gen(rr, c_pre), cmp_gen(c_pre, c1)), flush=True)
    print('[s1]   prompt 位置 > n：resume-vs-cold0 %s | cold0-vs-cold1 %s' % (s_r0, s_01), flush=True)
    print('[s1]   prompt 位置 >= n：resume-vs-cold %s | cold-vs-cold %s | split-vs-nosplit %s' % (s_rc, s_cc, s_sp), flush=True)
    rows = len(ids2) - n
    # r8s1c：同一服务里冷算对冷算的 prompt logprob 本身就不逐位相同（非按层分段的续算段 p50 ~4e-3、max ~3），
    # 所以门槛改成"续算对冷算 不比 冷算对冷算 差"：p50、p90 都 <= 2 × max(冷算噪声, 1e-3)，且前 32 个生成 token 与冷算相同（冷算之间是相同的）。
    strict = m_rc is not None and m_rc['max'] <= 1e-3
    rel = (m_rc is not None and m_cc is not None and m_rc['p50'] <= 2 * max(m_cc['p50'], 1e-3)
           and m_rc['p90'] <= 2 * max(m_cc['p90'], 1e-3))
    # R8 阶段 1 生成一致性门槛（2026-11-30 事先定死，只比生成、不再只拿 1 对冷算）：
    #   冷算样本至少 3 个 —— cold0（续算前）、cold1、cold2（续算后），都用同一切块 r8_split_at（= n）；
    #   fd_cc_min = 冷算两两之间前 32 个生成 token 的首个分叉位置的最小值；
    #   fd_rc_max = 续算对每个冷算的首个分叉位置的最大值；
    #   gen_ok = (fd_rc_max >= fd_cc_min)，即"续算至少和冷算噪声一样晚才分叉"。
    # 分叉位置 = 第一个不同 token 的下标；前缀全同则取两者较短长度。
    g = lambda r: (r.get('gen_ids') or [])[:32]
    def fd(x, y):
        return next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y)))
    colds = [('cold0', c_pre)]
    if n != len(ids1):          # end 检查点下 cold0 的切块 len(ids1) 就是续算点 n；turn 检查点下不是
        print('[s1]   !!! cold0 的切块 %d 与续算点 %d 不同（turn 检查点）→ cold0 不参与冷算两两比较' % (len(ids1), n), flush=True)
        colds = []
    colds += [('cold1', c1), ('cold2', c2)]
    cc = [(x[0], y[0], fd(g(x[1]), g(y[1]))) for i, x in enumerate(colds) for y in colds[i + 1:]]
    rc = [(x[0], fd(g(rr), g(x[1]))) for x in colds]
    fd_cc_min = min([p[2] for p in cc] or [0])
    fd_rc_max = max([p[1] for p in rc] or [0])
    cc_gen_ok = g(c1) == g(c2)
    gen_ok = fd_rc_max >= fd_cc_min
    print('[s1]   生成分叉（前 32 token，切块 %d）：冷算两两 %s | 续算对各冷算 %s' % (
        n, ' '.join('%s-%s=%d' % p for p in cc), ' '.join('resume-%s=%d' % p for p in rc)), flush=True)
    print('[s1]   GATE %s %s（续算段 %d 行；逐位<=1e-3 %s；相对冷算噪声 %s；生成 fd_cc_min=%d fd_rc_max=%d %s；冷算之间生成相同 %s）' % (
        tag, 'PASS' if (strict or rel) and gen_ok else 'FAIL', rows, strict, rel, fd_cc_min, fd_rc_max, gen_ok, cc_gen_ok), flush=True)
    if a.refvar:
        # GATE-REF（2026-11-30 改）：rt 与旧路径在"计算顺序 / 批次 / 内核"上本来就相同，但暂存数据的转码路径不同
        # （旧路径本窗口 CPUTC=1 是 CPU 转码 + H2D，rt 是 GPU r4.transcode 分段直转），而且同一服务里两次冷算本身
        # 就不逐位相同（r8w3 cold1-vs-cold2 p50=2.44e-1、生成 first_diff=4），所以"逐位相同"这个门槛定错了。
        # 改成：续算-vs-参照冷算 的 logprob 噪声不超过 参照冷算的自噪声（cold1-vs-ref）的 2 倍，且生成分叉不早于
        # 冷算样本（含参照路径）两两之间的最小分叉。
        s_rr, m_rr = cmp_plp(rr, cref, ids2, n + 1)
        s_c1r, m_c1r = cmp_plp(c1, cref, ids2, n + 1)
        print('[s1]   参照路径 %s：resume-vs-ref %s | cold1-vs-ref %s | 生成 %s' % (a.refvar, s_rr, s_c1r, cmp_gen(rr, cref)), flush=True)
        strict_r = m_rr is not None and m_rr['max'] == 0
        rel_r = (m_rr is not None and m_c1r is not None
                 and m_rr['p50'] <= 2 * max(m_c1r['p50'], 1e-3) and m_rr['p90'] <= 2 * max(m_c1r['p90'], 1e-3))
        colds_r = colds + [('ref', cref)]
        cc_r = [(x[0], y[0], fd(g(x[1]), g(y[1]))) for i, x in enumerate(colds_r) for y in colds_r[i + 1:]]
        rc_r = [(x[0], fd(g(rr), g(x[1]))) for x in colds_r]
        fd_cc_min_r = min([p[2] for p in cc_r] or [0])
        fd_rc_max_r = max([p[1] for p in rc_r] or [0])
        gen_r = fd_rc_max_r >= fd_cc_min_r
        print('[s1]   GATE-REF %s %s（对比 %s 路径；严格逐位 %s；相对噪声 %s；生成分叉 冷算两两 %s | 续算 %s；'
              'fd_cc_min=%d fd_rc_max=%d %s）' % (
                  tag, 'PASS' if (strict_r or rel_r) and gen_r else 'FAIL', a.refvar, strict_r, rel_r,
                  ' '.join('%s-%s=%d' % p for p in cc_r), ' '.join('resume-%s=%d' % p for p in rc_r),
                  fd_cc_min_r, fd_rc_max_r, gen_r), flush=True)


FILL = {}


def load_fill(cli, path, off=20000, n=6000):
    """新用户轮的填充改用自然文本（默认 R9 用过的 fnx_experts.py.bak：代码 + 中文注释），logprob 不在极端尾部，判别力比重复句好。"""
    if path and os.path.exists(path):
        FILL['ids'] = cli.tok(open(path, encoding='utf-8', errors='replace').read())[off:off + n]


def exact_rows(cli, ids1, gen, rows):
    """T2 = T1 + 上一轮回答的前若干 token + 新用户轮（填充）+ 助手头，总共比 T1 多 rows 个 token。"""
    tail = cli.tok('<|im_end|>\n<|im_start|>assistant\n<think>\n\n' + TC + '\n\n')
    head = cli.tok('<|im_end|>\n<|im_start|>user\n')
    fill = FILL.get('ids') or cli.tok('Now answer more questions about the document, item by item, carefully. ' * (rows // 8 + 4))
    g = list(gen[:max(0, min(len(gen), rows - len(tail) - len(head) - 1))])
    if g and g[-1] == IM_END:
        g = g[:-1]
    k = rows - len(g) - len(head) - len(tail)
    if k < 0:                                # 很小的 rows：只放助手头的尾部
        return ids1 + tail[-rows:]
    return ids1 + g + head + fill[:k] + tail


def do_matrix(cli, a):
    """TTFT 矩阵：每个 (ctx, rows, 变体) 一轮新的 T1（force_b：只走情形 B），T2 = T1 + rows 个新 token，流式测 TTFT；
    每个 (ctx, rows) 再测一次同一提示词的冷算（r8_park=0 r8_resume=0，普通切块）。"""
    for ctx in [int(x) for x in a.ctx_list.split(',')]:
        for rows in [int(x) for x in a.rows_list.split(',')]:
            ids2 = None
            for v in a.variants.split(','):
                tag = 'mx%d_r%d_%s_%s' % (ctx, rows, v, os.urandom(2).hex())
                msgs, ids1, r1 = turn1(cli, ctx, 23, tag, a.t1_max, {'r8_force_b': 1})
                gen = list(r1.get('gen_ids') or [])
                ids2 = exact_rows(cli, ids1, gen, rows)
                r = cli.complete(tag + '_T2', ids2, 16, xargs=dict(VARS[v]), stream=True)
                print('[s1]   MATRIX ctx=%d rows=%d var=%s ttft=%.3f wall=%.2f T1wall=%.2f hit=%s vram=%d' % (
                    ctx, len(ids2) - len(ids1), v, r['ttft'] or -1, r['wall'], r1['wall'], r['hit'], r['vram']), flush=True)
            if a.cold and ids2 is not None:
                c = cli.complete('mx%d_r%d_cold' % (ctx, rows), ids2, 16, xargs={'r8_park': 0, 'r8_resume': 0}, stream=True)
                print('[s1]   MATRIX ctx=%d rows=%d var=cold ttft=%.3f wall=%.2f prompt=%d vram=%d' % (
                    ctx, rows, c['ttft'] or -1, c['wall'], len(ids2), c['vram']), flush=True)


def do_pp(cli, a):
    """首轮 prefill（PP16K 同一种提示词：pp_r4n.py 的填充文 + 随机 nonce），按变体交错：on = 模块默认（end 检查点），
    off = r8_park=0（模块不打计划、不停车），turn = r8_ckpt=1（最后一个 <|im_start|> 之前切一刀）。"""
    FILLER = ('* The quick brown fox jumps over the lazy dog. Pack my box with five dozen liquor jugs. '
              'How vexingly quick daft zebras jump. Sphinx of black quartz judge my vow. ')
    xa = {'on': None, 'off': {'r8_park': 0, 'r8_resume': 0}, 'turn': {'r8_ckpt': 1}, 'offturn': {'r8_park': 0}}
    for k in range(a.reps):
        for v in a.variants.split(','):
            nonce = 'Session %s.\n' % os.urandom(8).hex()
            reps = max(1, a.ctx * 4 // len(FILLER))
            txt = nonce + 'Read the following reference text, then answer.\n\n' + FILLER * reps + '\n\nQuestion: reply with exactly the word READY.'
            ids = cli.chat_ids([{'role': 'user', 'content': txt}])
            r = cli.complete('pp%d_%s_%d' % (a.ctx, v, k), ids, 1, xargs=xa[v])
            print('[s1]   PP ctx=%d var=%s rep=%d prompt=%d wall=%.3f pp=%.1f' % (a.ctx, v, k, len(ids), r['wall'], len(ids) / r['wall']), flush=True)


def do_cold1(cli, a):
    """一条冷提示词（不停车）的 TTFT，按变体：比如 16762 token = [16384] + 378 行尾步（ctx0 > 0 → 续算步规则）。"""
    base = cli.tok(doc(cli, a.ctx + 200, 77))
    for k in range(a.reps):
        for v in a.variants.split(','):
            ids = cli.tok('Session %s. ' % os.urandom(4).hex()) + base[:a.ctx]
            r = cli.complete('cold%d_%s_%d' % (a.ctx, v, k), ids, 8, xargs=dict(VARS[v], r8_park=0, r8_resume=0), stream=True)
            print('[s1]   COLD1 ctx=%d var=%s rep=%d prompt=%d ttft=%.3f wall=%.2f pp=%.0f' % (
                a.ctx, v, k, len(ids), r['ttft'] or -1, r['wall'], len(ids) / (r['ttft'] or 1)), flush=True)


def _fd(x, y):
    return next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y)))


def do_acase(cli, a):
    """阶段 2 情形 A 的正确性：同一段对话 T1 跑两遍（一遍带快照 → T2 走 A；一遍 r8_force_b → T2 走 B），
    T2 = 客户端按聊天模板回传（thinking 关、回答原样）的历史 + 新用户轮。比较 A / B / 冷算 ×2 的生成与 prompt logprob。
    门槛（事先定死）：GATE-A PASS ⇔ (1) A 命中且重算 = 新内容 + O(1)（<= 8）；(2) A 与 B 的前 32 个生成 token 相同，或首个分叉
    不早于 min(冷算1-冷算2, B-冷算1) 的分叉；(3) A 段（> n_A）的 |Δlogprob| A-vs-B 的 p50、p90 <= 2 × max(噪声, 1e-3)，
    噪声 = max(冷算1-冷算2, B-冷算1)。"""
    tag = 'ac%d_%s' % (a.ctx, os.urandom(3).hex())
    msgs = [{'role': 'system', 'content': 'You are a careful assistant.'},
            {'role': 'user', 'content': 'Session %s. Read this document.\n\n%s\n\nIn one short sentence, what does item %d record?' % (
                tag, doc(cli, a.ctx, 17), 17 * 7 % 997)}]
    ids1 = cli.chat_ids(msgs)
    r1a = cli.complete(tag + '_T1a', ids1, a.t1_max, xargs=({'r8_snap': a.snapv} if a.snapv >= 0 else None))   # -1 = 不带（服务默认）   # R10：--snapv 2 = 条件快照
    gen = list(r1a.get('gen_ids') or [])
    msgs2 = msgs + [{'role': 'assistant', 'content': r1a['text'] or ''},
                    {'role': 'user', 'content': ('Now give two more details about the ledger. ' * max(1, a.rows // 9))}]
    ids2 = cli.chat_ids(msgs2)
    base = ids1 + gen
    cp = common_prefix_l(ids2, base)
    new = len(ids2) - len(base)
    print('[s1]   ACASE %s snapv=%d T1 finish=%s gen=%d；回传历史逐 token：公共前缀 %d / T1+回答 %d（%s）；新内容 %d token' % (
        tag, a.snapv, r1a.get('finish'), len(gen), cp, len(base), '完全保留' if cp == len(base) else '在 %d 处分叉' % cp, new), flush=True)
    rA = cli.complete(tag + '_T2A', ids2, 32, xargs={'r8_resume': 1}, plp=True)
    r1b = cli.complete(tag + '_T1b', ids1, a.t1_max, xargs={'r8_force_b': 1})
    same_t1 = (r1b.get('gen_ids') or []) == gen
    rB = cli.complete(tag + '_T2B', ids2, 32, xargs={'r8_resume': 1}, plp=True)
    c1 = cli.complete(tag + '_T2cold1', ids2, 32, xargs={'r8_park': 0, 'r8_resume': 0}, plp=True)
    c2 = cli.complete(tag + '_T2cold2', ids2, 32, xargs={'r8_park': 0, 'r8_resume': 0}, plp=True)
    if a.diag and rA['hit']:
        # 诊断：同位置冷算。T2diag 用 r8_ckpts=1 + r8_diag_at=nA，在 nA 处拍一份冷算状态并打指纹；
        # T2A 的 restore 指纹在同一次请求的日志里。两边按 SNAP-DIAG 行比对。
        nA0 = rA['hit'][1]
        rd = cli.complete(tag + '_T2diag', ids2, 32,
                          xargs={'r8_resume': 0, 'r8_park': 1, 'r8_ckpts': 1, 'r8_diag_at': nA0}, plp=True)
        for ln in (rA.get('r8') or []) + (rd.get('r8') or []):
            if 'SNAP-DIAG' in ln:
                print('[s1]   %s' % ln.split('[r8] ', 1)[-1][:340], flush=True)
    if not rA['hit'] or not rB['hit']:
        print('[s1]   !!! ACASE 没有续算（A hit=%s B hit=%s）→ GATE-A %s FAIL' % (rA['hit'], rB['hit'], tag), flush=True)
        return
    nA, nB = rA['hit'][1], rB['hit'][1]
    lo = max(nA, nB) + 1
    s_ab, m_ab = cmp_plp(rA, rB, ids2, lo)
    s_cc, m_cc = cmp_plp(c1, c2, ids2, lo)
    s_bc, m_bc = cmp_plp(rB, c1, ids2, lo)
    s_ac, m_ac = cmp_plp(rA, c1, ids2, lo)
    g = lambda r: (r.get('gen_ids') or [])[:32]
    noise_fd = min(_fd(g(c1), g(c2)), _fd(g(rB), g(c1)))
    gen_ok = g(rA) == g(rB) or _fd(g(rA), g(rB)) >= noise_fd
    nz = lambda k: max([x[k] for x in (m_cc, m_bc) if x] or [0.0])
    plp_ok = m_ab is not None and m_ab['p50'] <= 2 * max(nz('p50'), 1e-3) and m_ab['p90'] <= 2 * max(nz('p90'), 1e-3)
    rec_A = len(ids2) - nA
    rc_ok = rec_A - new <= 8
    print('[s1]   ACASE %s A n=%d 重算 %d（新内容 %d，多 %d）| B n=%d 重算 %d | T1 两遍生成相同 %s' % (
        tag, nA, rec_A, new, rec_A - new, nB, len(ids2) - nB, same_t1), flush=True)
    print('[s1]   ACASE 生成 A-vs-B %s | B-vs-cold1 %s | cold1-vs-cold2 %s | A-vs-cold1 %s' % (
        cmp_gen(rA, rB), cmp_gen(rB, c1), cmp_gen(c1, c2), cmp_gen(rA, c1)), flush=True)
    print('[s1]   ACASE prompt 位置 >= %d：A-vs-B %s | B-vs-cold1 %s | cold1-vs-cold2 %s | A-vs-cold1 %s' % (
        lo, s_ab, s_bc, s_cc, s_ac), flush=True)
    print('[s1]   GATE-A %s %s（重算多 %d <= 8 %s；生成 %s；logprob %s）' % (
        tag, 'PASS' if (rc_ok and gen_ok and plp_ok) else 'FAIL', rec_A - new, rc_ok, gen_ok, plp_ok), flush=True)


def do_rtab(cli, a):
    """R10 问题 4（诊断组，不早停）：同一起点的 rt / oldx 续算交错。
    起点：T1（r8_force_b=1 → 只留 end 检查点 K = len(ids1)）每次续算前重跑一遍 —— prefill 逐位可复现（R9 LMTAIL exact-path、R9CMP
    run1-vs-run2 逐位相同），所以每次停车的检查点（递归态）与 [0,K) 的 KV 相同；T1 的首个生成 token 也要相同（T2[K] = 它）。
    T2 只构造一次（exact_rows，比 T1 多 a.rows 个 token），每次带 VARS[变体] + r8_resume=1 + prompt_logprobs 续算，要求 hit B n=K。
    结果判定（次判据，事先定死）：新内容位置上 rt-vs-oldx 的 |Δlogprob| p50/p90 <= 2 × oldx-vs-oldx；ΔNLL(rt − oldx) 95% CI 含 0。
    逐层判定（主判据）由 work/r10/r10_cdump.py 用覆盖层 R10-CDUMP 行做（本函数打印 RTAB-ORDER 行给它对齐）。"""
    tag = 'rt%d_%d_%s' % (a.ctx, a.rows, os.urandom(2).hex())
    order = a.order.split(',')
    msgs, ids1, r1 = turn1(cli, a.ctx, 11, tag, a.t1_max, {'r8_force_b': 1})
    gen = list(r1.get('gen_ids') or [])
    ids2 = exact_rows(cli, ids1, gen, a.rows)
    K = len(ids1)
    print('[s1]   RTAB-ORDER ctx0=%d m=%d order=%s tag=%s T2=%d' % (K, len(ids2) - K, a.order, tag, len(ids2)), flush=True)
    recs, ok_start = [], True
    for i, v in enumerate(order):
        if i:
            rr = cli.complete('%s_T1r%d' % (tag, i), ids1, a.t1_max, xargs={'r8_force_b': 1})
            g2 = list(rr.get('gen_ids') or [])
            if g2[:1] != gen[:1]:
                ok_start = False
            print('[s1]   RTAB T1 重跑 %d：首 token 相同 %s、生成前 %d 个相同 %s' % (i, g2[:1] == gen[:1], len(gen), g2 == gen), flush=True)
        r2 = cli.complete('%s_T2_%s_%d' % (tag, v, i), ids2, 8, xargs=dict(VARS[v], r8_resume=1), plp=True)
        hit_ok = r2['hit'] == ('B', K)
        ok_start &= hit_ok
        print('[s1]   RTAB %s #%d %s hit=%s（要 B n=%d：%s）续算墙钟 %.3f s（含 prompt logprobs）' % (
            tag, i, v, r2['hit'], K, hit_ok, r2['wall']), flush=True)
        recs.append((v, r2))
    maps = [(v, plp_map(r, ids2)) for v, r in recs]
    pos = [p for p in range(K + 1, len(ids2)) if all(p in m for _, m in maps)]

    def pooled(sel):
        d = sorted(abs(x[p] - y[p]) for (vx, x), (vy, y) in sel for p in pos)
        return (d[len(d) // 2], d[int(0.9 * (len(d) - 1))], len(d)) if d else (float('nan'),) * 2 + (0,)
    idx = list(range(len(maps)))
    same_o = [(maps[i], maps[j]) for i in idx for j in idx if i < j and maps[i][0] == maps[j][0] == 'oldx']
    same_r = [(maps[i], maps[j]) for i in idx for j in idx if i < j and maps[i][0] == maps[j][0] == 'rt']
    cross = [(maps[i], maps[j]) for i in idx for j in idx if maps[i][0] == 'rt' and maps[j][0] == 'oldx']
    so, sr, cr = pooled(same_o), pooled(same_r), pooled(cross)
    ro = [m for v, m in maps if v == 'rt']
    oo = [m for v, m in maps if v == 'oldx']
    dn = [(-sum(m[p] for m in ro) / max(1, len(ro))) - (-sum(m[p] for m in oo) / max(1, len(oo))) for p in pos] if ro and oo else []
    if dn:
        mu = sum(dn) / len(dn)
        sd = (sum((x - mu) ** 2 for x in dn) / max(1, len(dn) - 1)) ** 0.5
        lo_, hi_ = mu - 1.96 * sd / len(dn) ** 0.5, mu + 1.96 * sd / len(dn) ** 0.5
    else:
        mu = lo_ = hi_ = float('nan')
    tt = {v: sorted(r['wall'] for vv, r in recs if vv == v) for v in set(order)}
    print('[s1]   RTAB-LP %s 位置 %d 个 | oldx-oldx p50=%.2e p90=%.2e (n=%d) | rt-rt p50=%.2e p90=%.2e | rt-oldx p50=%.2e p90=%.2e | '
          'ΔNLL(rt−oldx)=%+.3e 95%%CI [%+.3e, %+.3e] | 续算墙钟 %s' % (
              tag, len(pos), so[0], so[1], so[2], sr[0], sr[1], cr[0], cr[1], mu, lo_, hi_,
              ' '.join('%s=%s' % (k, '/'.join('%.3f' % x for x in v)) for k, v in sorted(tt.items()))), flush=True)
    okp = cr[0] <= 2 * max(so[0], 1e-6) and cr[1] <= 2 * max(so[1], 1e-6)
    okn = lo_ <= 0 <= hi_
    print('[s1]   RTAB-OUT %s %s（同起点 %s；|Δlp| p50/p90 <= 2× oldx-oldx %s；ΔNLL CI 含 0 %s）' % (
        tag, 'PASS' if (ok_start and okp and okn) else 'FAIL', ok_start, okp, okn), flush=True)


def do_rtbit(cli, a):
    """R11 B1（问题 4 终判，事先定死）：rt 与旧路径（oldx）是否逐位相同。
    同一个提示词（T1 消息的 ids1 + exact_rows 补 a.rows 行，不发 T1、不停车），同一个 r8_split_at=K=len(ids1)、r8_resume=0、r8_park=0，
    按 a.bitorder（默认 oldx,rt,oldx,rt）各冷算一次；两种变体只差 r8_pfrt（0 / 1），r8_pfdec 都 = 0。带 prompt_logprobs。
    打印 RTBIT-ORDER（r10_cdump.py --bit 按它对齐 R10-CDUMP 块），比较 K 之后各位置（p > K）的 prompt logprob 是否逐位相同。
    判据：前提 = oldx-oldx 全同（且逐层全 0，由 r10_cdump 判）；PASS = rt-oldx 全同（且逐层全 0）。"""
    tag = 'rb%d_%d_%s' % (a.ctx, a.rows, os.urandom(2).hex())
    order = a.bitorder.split(',')
    msgs = [{'role': 'system', 'content': 'You are a careful assistant.'},
            {'role': 'user', 'content': 'Session %s. Read this document.\n\n%s\n\nSummarize item %d in one sentence.' % (
                tag, doc(cli, a.ctx, 11), 11 % 997)}]
    ids1 = cli.chat_ids(msgs)
    ids2 = exact_rows(cli, ids1, [], a.rows)
    K = len(ids1)
    print('[s1]   RTBIT-ORDER ctx0=%d m=%d order=%s tag=%s T2=%d' % (K, len(ids2) - K, a.bitorder, tag, len(ids2)), flush=True)
    recs = []
    for i, v in enumerate(order):
        xa = {'r8_pfdec': 0, 'r8_pfrt': 1 if v == 'rt' else 0, 'r8_resume': 0, 'r8_park': 0, 'r8_split_at': K}
        r = cli.complete('%s_%s_%d' % (tag, v, i), ids2, 8, xargs=xa, plp=True)
        if r['hit']:
            print('[s1]   !!! RTBIT %s #%d 意外命中停车 %s（应为冷算）' % (tag, i, r['hit']), flush=True)
        recs.append((v, r))
    maps = [(v, plp_map(r, ids2)) for v, r in recs]
    pos = [p for p in range(K + 1, len(ids2)) if all(p in m for _, m in maps)]
    idx = range(len(maps))

    def grp(sel):
        pr = [(maps[i][1], maps[j][1]) for i, j in sel]
        same = sum(1 for x, y in pr for p in pos if x[p] == y[p])
        mx = max([abs(x[p] - y[p]) for x, y in pr for p in pos] or [0.0])
        gs = sum(1 for i, j in sel if (recs[i][1].get('gen_ids') or []) == (recs[j][1].get('gen_ids') or []))
        return same, len(pr) * len(pos), mx, gs, len(pr)
    oo = grp([(i, j) for i in idx for j in idx if i < j and order[i] == order[j] == 'oldx'])
    rr = grp([(i, j) for i in idx for j in idx if i < j and order[i] == order[j] == 'rt'])
    ro = grp([(i, j) for i in idx for j in idx if order[i] == 'rt' and order[j] == 'oldx'])
    print('[s1]   RTBIT-LP %s 位置 %d 个（p > K=%d）| oldx-oldx 相同 %d/%d max|Δ|=%.3e | rt-rt 相同 %d/%d max|Δ|=%.3e | '
          'rt-oldx 相同 %d/%d max|Δ|=%.3e | 生成 8 token 相同（对数）oldx-oldx %d/%d rt-rt %d/%d rt-oldx %d/%d | 墙钟 %s' % (
              tag, len(pos), K, oo[0], oo[1], oo[2], rr[0], rr[1], rr[2], ro[0], ro[1], ro[2],
              oo[3], oo[4], rr[3], rr[4], ro[3], ro[4], ' '.join('%s=%.2f' % (v, r['wall']) for v, r in recs)), flush=True)
    pre = bool(pos) and oo[1] > 0 and oo[0] == oo[1]
    ok = bool(pos) and ro[1] > 0 and ro[0] == ro[1]
    print('[s1]   RTBIT-LPOUT %s 前提（oldx-oldx logprob 全同）%s；rt-oldx logprob 全同 %s → logprob 部分 %s（逐层部分见 r10_cdump.py --bit）' % (
        tag, pre, ok, ('PASS' if ok else 'FAIL') if pre else '无效（前提不成立）'), flush=True)


def common_prefix_l(a, b):
    n = min(len(a), len(b))
    return next((i for i in range(n) if a[i] != b[i]), n)


def _pct(x, q):
    if not x:
        return -1.0
    y = sorted(x)
    return y[min(len(y) - 1, max(0, int(round(q * (len(y) - 1)))))]


def _stream_gaps(cli, ids, max_tokens, xargs, out_name):
    """流式请求，返回每个 SSE 事件（≈一个解码步）的到达时刻。只给 R10 的每步墙钟用。"""
    body = {'model': cli.model, 'prompt': ids, 'max_tokens': max_tokens, 'temperature': 0,
            'ignore_eos': True, 'stream': True, 'stream_options': {'include_usage': True},
            'return_token_ids': True, 'vllm_xargs': xargs}
    req = urllib.request.Request(cli.base + '/v1/completions', json.dumps(body).encode(),
                                 {'Content-Type': 'application/json'})
    t0, times, text, usage, ttft = time.time(), [], '', None, None
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode('utf-8', 'replace').strip()
            if not line.startswith('data:') or line == 'data: [DONE]':
                continue
            now = time.time()
            dd = json.loads(line[5:])
            usage = dd.get('usage') or usage
            ch = dd.get('choices') or [{}]
            tx = ch[0].get('text') or ''
            if tx:
                if ttft is None:
                    ttft = now - t0
                times.append(now)
                text += tx
    time.sleep(0.2)
    nt = (usage or {}).get('completion_tokens') or 0
    return {'times': times, 'ttft': ttft, 'wall': time.time() - t0, 'nt': nt, 'text': text,
            'name': out_name, 'ids': ids, 'xargs': xargs}


def _gap_stats(times, skip):
    g = [1e3 * (times[i + 1] - times[i]) for i in range(min(skip, max(0, len(times) - 2)), len(times) - 1)]
    return g, _pct(g, 0.5), _pct(g, 0.1), _pct(g, 0.9)


def do_stepbench(cli, a):
    """R10 问题 1/2：单流解码的**每步墙钟**。一条请求流式生成 a.rows 个 token（ignore_eos、greedy），
    每个 SSE 事件约等于一个解码步；取去掉前 a.skip 步之后的步间隔 p50/p10/p90（ms）。
    --modes：on（模块钩子全开）/ off（本请求 r8_hookoff=1，钩子整步旁路）/ snap（r8_snap=1）/ nosnap（r8_snap=0）。
    同时把容器日志里本轮新增的 `[ts] graph 内时间戳` 行（R4_TS=1 时才有）原样打印，作为引擎侧 GPU 跨度的对照。"""
    base = cli.tok(doc(cli, a.ctx + 200, 93))
    for k in range(a.reps):
        for mode in a.modes.split(','):
            ids = cli.tok('Session %s. ' % os.urandom(4).hex()) + base[:a.ctx]
            xa = {'r8_park': 0, 'r8_resume': 0}
            if mode == 'off':
                xa['r8_hookoff'] = 1
            elif mode == 'snap':
                xa = {'r8_snap': 1}
            elif mode == 'nosnap':
                xa = {'r8_snap': 0}
            elif mode == 'cond':
                xa = {'r8_snap': 2}                         # R10 问题 2：条件快照
            elif mode == 'dflt':
                xa = {}                                     # R10：全用服务默认（模块默认快照模式）
            p0 = cli.logpos()
            name = 'step_%s_%d' % (mode, k)
            rec = _stream_gaps(cli, ids, a.rows, xa, name)
            g, p50, p10, p90 = _gap_stats(rec['times'], a.skip)
            dt = rec['wall'] - (rec['ttft'] or 0)
            tps = (rec['nt'] - 1) / dt if dt > 0 and rec['nt'] > 1 else -1
            print('[s1]   STEPBENCH ctx=%d mode=%s rep=%d prompt=%d gen=%d steps=%d skip=%d '
                  'gap_p50=%.2fms p10=%.2f p90=%.2f ttft=%.2f tok/s=%.1f' % (
                      a.ctx, mode, k, len(ids), rec['nt'], len(g) + 1, a.skip, p50, p10, p90,
                      rec['ttft'] or -1, tps), flush=True)
            try:
                with open(cli.log, 'rb') as f:
                    f.seek(p0)
                    d = f.read().replace(b'\x00', b'').decode('utf-8', 'replace')
            except OSError:
                d = ''
            for ln in d.splitlines():
                if '[ts] graph 内时间戳' in ln:
                    print('[s1]     TS %s' % ln.split('[ts] ', 1)[-1][:200], flush=True)
            json.dump({'mode': mode, 'rep': k, 'ctx': a.ctx, 'xargs': xa, 'gaps_ms': g, 'text': rec['text'],
                       'rec': {k2: rec[k2] for k2 in ('ttft', 'wall', 'nt')}},
                      open(os.path.join(cli.out, '%03d_%s.json' % (cli.next_seq(), name)), 'w'))


def do_snapcost(cli, a):
    """快照的解码代价：同一条 ctx 长的提示词，生成 a.rows 个 token（ignore_eos），r8_snap=1 / 0 交错 a.reps 遍。
    R10 起加打每步墙钟（事件间隔 p50）：旧接口是 tok/s，离散 ±15%，判不了 1%。"""
    base = cli.tok(doc(cli, a.ctx + 200, 91))
    for k in range(a.reps):
        for sn in (1, 0):
            ids = cli.tok('Session %s. ' % os.urandom(4).hex()) + base[:a.ctx]
            rec = _stream_gaps(cli, ids, a.rows, {'r8_snap': sn}, 'snapcost_s%d_%d' % (sn, k))
            nt = rec['nt']
            dt = rec['wall'] - (rec['ttft'] or 0)
            g, p50, p10, p90 = _gap_stats(rec['times'], a.skip)
            print('[s1]   SNAPCOST ctx=%d snap=%d rep=%d gen=%d steps=%d ttft=%.2f decode=%.1f tok/s '
                  'gap_p50=%.2fms p10=%.2f p90=%.2f' % (
                      a.ctx, sn, k, nt, len(g) + 1, rec['ttft'] or -1,
                      (nt - 1) / dt if dt > 0 and nt > 1 else -1, p50, p10, p90), flush=True)
            json.dump({'snap': sn, 'rep': k, 'ctx': a.ctx, 'gaps_ms': g,
                       'rec': {k2: rec[k2] for k2 in ('ttft', 'wall', 'nt')}},
                      open(os.path.join(cli.out, '%03d_snapcost_s%d_%d.json' % (cli.next_seq(), sn, k)), 'w'))


TOOLS = [{'type': 'function', 'function': {
    'name': 'read_file', 'description': 'Read a text file from the workspace and return its contents.',
    'parameters': {'type': 'object', 'properties': {'path': {'type': 'string', 'description': 'file path'}},
                   'required': ['path']}}}]


def _err_detail(e):
    """HTTPError 带响应体（vLLM 的 400 原因在 body 里）；其它异常只 repr。"""
    try:
        body = e.read().decode('utf-8', 'replace').strip().replace('\n', ' ')
    except Exception:                                               # noqa: BLE001
        body = ''
    return '%r%s' % (e, (' body=' + body[:600]) if body else '')


def _parse_tool_xml(text):
    m = re.search(r'<tool_call>\s*<function=([^>\s]+)>(.*?)</function>\s*</tool_call>', text, re.S)
    if not m:
        return None, text
    args = {k: v.strip('\n') for k, v in re.findall(r'<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>', m.group(2), re.S)}
    # vLLM parse_chat_messages 对 assistant.tool_calls[].function.arguments 调 json.loads，
    # 必须是 JSON 字符串（dict 会 400）；模板渲染前 vLLM 再转回 dict。R14 W17P 修。
    return {'id': 'call_0', 'type': 'function',
            'function': {'name': m.group(1), 'arguments': json.dumps(args, ensure_ascii=False)}}, text[:m.start()].strip()


def _do_shape_ckpt(cli, a, kind):
    """C1 新形态：resend（T2 提示词与 T1 完全相同）/ tailswap:<n>（换掉 T1 最后 n 个用户词元）。
    T1 提示词 = 长文档 + 一个假 assistant 轮 + 最后一轮用户消息（长度由 --rows 控制），这样最后一个
    <|im_start|> 是助手头、前一个是最后一轮用户起点；多检查点分别覆盖 resend 与 tailswap。
    T2 只发提示词（不追加新轮），比较续算 vs 冷算的生成与 prompt logprob。"""
    if kind == 'resend':
        nswap = 0
    else:
        tail = kind.split(':', 1)[1] if ':' in kind else kind[len('tailswap'):]
        nswap = int(tail or 0)
    tag = 'sh_%s%d_%d_%s' % (kind.replace(':', ''), a.ctx, a.rows, os.urandom(2).hex())
    body = doc(cli, a.ctx, 29)
    first_user = 'Session %s. Read this document.\n\n%s\n\nSay OK.' % (tag, body)
    fill = 'Line %d: the committee reviewed the ledger and recorded the outcome. '
    final_user = ''.join(fill % i for i in range(max(1, a.rows // 13 + 1)))
    msgs = [{'role': 'system', 'content': 'You are a careful assistant.'},
            {'role': 'user', 'content': first_user},
            {'role': 'assistant', 'content': 'OK'},
            {'role': 'user', 'content': final_user}]
    ids1 = cli.chat_ids(msgs, think=False)
    x1 = {'r8_ckpt': 1} if a.turn == 1 else ({'r8_ckpt': 0} if a.turn == 2 else {})
    x1['r8_snap'] = 1
    r1 = cli.complete(tag + '_T1', ids1, a.t1_max, xargs=x1)
    gen = list(r1.get('gen_ids') or [])
    base = ids1 + gen
    if kind == 'resend':
        ids2 = list(ids1)
    else:
        last_turn = max((i for i, t in enumerate(ids1) if t == IM_START), default=0)
        if last_turn <= 0:
            print('[s1]   SHAPEC1 %s !!! 提示词里没有 <|im_start|>，无法 tailswap' % tag, flush=True)
            return
        nswap = min(nswap, max(1, last_turn))
        cut = last_turn - nswap
        repl = [(x * 37 + 11) % 200000 + 10 for x in ids1[cut:last_turn]]
        repl = [x + 1 if x in (IM_START, IM_END) else x for x in repl]
        ids2 = ids1[:cut] + repl + ids1[last_turn:]
    cp = common_prefix_l(ids2, base)
    r2 = cli.complete(tag + '_T2', ids2, 16, xargs={'r8_resume': 1}, plp=True)
    rc = cli.complete(tag + '_T2cold', ids2, 16, xargs={'r8_park': 0, 'r8_resume': 0}, plp=True)
    rc2 = cli.complete(tag + '_T2cold2', ids2, 16, xargs={'r8_park': 0, 'r8_resume': 0}, plp=True)
    # C3 排查（2026-12-02）：同提示词再续算一次，尾段强制走 prefill（r8_pfdec=0），区分 P4。
    rp = None
    if a.diagc1:
        rp = cli.complete(tag + '_T2pfdec0', ids2, 16,
                          xargs={'r8_resume': 1, 'r8_pfdec': 0}, plp=True)
    n = r2['hit'][1] if r2['hit'] else 0
    rec = len(ids2) - n if n else len(ids2)
    limit = 16 if kind == 'resend' else ((64 if nswap <= 64 else 4096) + nswap)
    g2 = (r2.get('gen_ids') or [])[:16]
    gc = ((rc.get('gen_ids') or [])[:16], (rc2.get('gen_ids') or [])[:16])
    gen_ok = bool(g2) and any(g2 == x for x in gc)
    lo = (n + 1) if n else len(ids2)
    s_lp, _m_lp = cmp_plp(r2, rc, ids2, lo)
    s_cc, _m_cc = cmp_plp(rc, rc2, ids2, lo)
    # R12 §8.3 + §9.1：逐次只硬判"命中 B + 重算 <= 限额"；生成（6 次里 <=1 次不一致）与 logprob
    # 都并入 C1POOL 合并判（do_c3pool）。冷算两次（cold、cold2），把"续算 vs cold"写进 C 组，
    # "cold vs cold2"写进同一轮的 N_C（同提示词自噪声），C1POOL 用它作参照（§9.1）。
    d_res = _plp_delta(r2, rc, ids2, lo)
    d_cc = _plp_delta(rc, rc2, ids2, lo)
    _pool_add(cli, 'C', tag, d_res, d_cc, gen=gen_ok)
    hit_ok = bool(r2['hit']) and r2['hit'][0] == 'B' and n > 0
    ks = []
    for ln in (r1.get('r8') or []):
        m = re.search(r'\] plan req=\S+ Ks=\[([^\]]*)\]', ln)
        if m:
            ks = m.group(1)
    gate = hit_ok and rec <= limit
    # C3 排查：逐位置差存 JSON（默认续算 vs cold、pfdec0 续算 vs cold、cold vs cold2），给 c3_diag 用。
    if a.diagc1 and rp is not None:
        d_pf = _plp_delta(rp, rc, ids2, lo)
        gp = (rp.get('gen_ids') or [])[:16]
        gen_pf = bool(gp) and any(gp == x for x in gc)
        dj = {'tag': tag, 'kind': kind, 'ctx': a.ctx, 'rows': a.rows, 'nswap': nswap,
              'prompt': len(ids2), 'n': n, 'cp': cp, 'hit': list(r2['hit']) if r2['hit'] else None,
              'limit': limit, 'recompute': rec, 'gate': bool(gate),
              'gen_resume': bool(gen_ok), 'gen_pfdec0': bool(gen_pf),
              'resume_vs_cold': d_res, 'pfdec0_vs_cold': d_pf, 'cold_vs_cold2': d_cc}
        path = os.path.join(cli.out, 'diagc1.json')
        try:
            with open(path) as f:
                data = json.load(f)
            if not isinstance(data, list):
                data = []
        except (OSError, ValueError):
            data = []
        data.append(dj)
        with open(path, 'w') as f:
            json.dump(data, f)
        print('[s1]   DIAGC1 kind=%s prompt=%d n=%d resume_p50=%.3e pfdec0_p50=%.3e cold_p50=%.3e '
              'gen_resume=%s gen_pfdec0=%s' % (
                  kind, len(ids2), n, _p50d([x['d'] for x in d_res]),
                  _p50d([x['d'] for x in d_pf]), _p50d([x['d'] for x in d_cc]),
                  gen_ok, gen_pf), flush=True)
    # GATE-C1 放在行首附近：窗口的 cut -c1-520 截掉行尾时，判定仍能读到（c3r12s2ef1 的教训）。
    print('[s1]   SHAPEC1 kind=%s GATE-C1 %s ctx=%d rows=%d nswap=%d T1 finish=%s gen=%d planKs=[%s] | '
          '公共前缀 %d / T1+生成 %d | hit=%s n=%d 重算 %d（限 %d）| 生成 %s | logprob %s | 冷算自噪声 %s（并入 C1POOL）' % (
              kind, 'PASS' if gate else 'FAIL', a.ctx, a.rows, nswap, r1.get('finish'), len(gen), ks, cp, len(base),
              r2['hit'], n, rec, limit, cmp_gen(r2, rc, 16), s_lp, s_cc), flush=True)
    # 短行再打一次，c3_judge 用它（不依赖 SHAPEC1 长行是否被窗口截断）。
    print('[s1]   GATE-C1 %s %s' % (kind, 'PASS' if gate else 'FAIL'), flush=True)


def _fixed_tool_call():
    """合法的 OpenAI tool_call：arguments 必须是 JSON 字符串（vLLM 会 json.loads）。"""
    return {'id': 'call_0', 'type': 'function',
            'function': {'name': 'read_file',
                         'arguments': json.dumps({'path': 'notes/item.txt'}, ensure_ascii=False)}}


def _tooledit_tail(rows):
    """工具结果形态的前三条消息（assistant tool_calls + tool 结果 + 新 user）。

    单独抽出来给本机自测（work/r14/w17_tooledit_selftest.py）直接校验：
    dict arguments 会被 vLLM 判 400（第 15 窗口的 SHAPEB tooledit 失败）。"""
    n = max(1, int(rows or 0) // 13 + 1)
    return [
        {'role': 'assistant', 'content': '', 'tool_calls': [_fixed_tool_call()]},
        {'role': 'tool', 'tool_call_id': 'call_0',
         'content': ''.join('Line %d: tool output line.\n' % i for i in range(n))},
        {'role': 'user', 'content': 'Summarize the tool output in one sentence.'}]


def _do_shape_multi(cli, a, kind):
    """R14 B2-W4：多轮追加 / 中段编辑 / 工具结果改写（供判据第 4 节第 1–3 条用）。

    每轮把上一轮的生成文本作为 assistant 回复回传（multiturn/tooledit），再接一条新 user；
    midedit 在最后一轮改写倒数第 2 条消息（上一轮 assistant 回复）；tooledit 改的是 tool 结果。
    每轮打印 SHAPEB：提示词长度、与上一轮提示词+生成的公共前缀、命中位置 n、重算词元、首字。
    另跑一次冷算（r8_park=0）做生成/logprob 合并判的参照。"""
    rounds = max(2, int(a.rounds or 2))
    tools = TOOLS if kind == 'tooledit' else None
    tag = 'sh_%s%d_%d_%s' % (kind, a.ctx, a.rows, os.urandom(2).hex())
    body = doc(cli, a.ctx, 29)
    msgs = [{'role': 'system', 'content': 'You are a careful assistant.\n\n' + body},
            {'role': 'user', 'content': 'Session %s. Read the document and answer briefly.' % tag}]
    if kind == 'tooledit':
        # 固定一条工具调用 + 工具结果，最后一轮改写工具结果（倒数第 2 条消息）。
        # arguments 必须是 JSON 字符串（vLLM 会 json.loads；R14 W17P：dict → HTTP 400）。
        msgs.extend(_tooledit_tail(a.rows))
    prev_ids, prev_gen, prev_text = None, [], ''
    for r in range(rounds):
        if r > 0:
            if kind == 'tooledit':
                msgs.append({'role': 'user', 'content': 'Continue from the tool output (turn %d).' % r})
            else:
                am = {'role': 'assistant', 'content': prev_text}
                msgs.append(am)
                msgs.append({'role': 'user', 'content': 'Continue the conversation (turn %d).' % r})
        if kind in ('midedit', 'tooledit') and r == rounds - 1 and len(msgs) >= 2:
            # 改倒数第 2 条消息：multiturn 是上一轮 assistant 回复；tooledit 是 tool 结果。
            j = -2 if kind == 'midedit' else next((i for i in range(len(msgs) - 1, -1, -1)
                                                   if msgs[i].get('role') == 'tool'), -2)
            c = msgs[j].get('content') or ''
            msgs[j]['content'] = c + ' [revised-%s]' % tag
        try:
            ids = cli.chat_ids(msgs, tools=tools, think=False)
        except Exception as e:                                      # noqa: BLE001
            print('[s1]   SHAPEB %s !!! 聊天模板渲染失败 %s' % (tag, _err_detail(e)), flush=True)
            return
        xa = {'r8_resume': 1} if r > 0 else {}
        rec = cli.complete('%s_R%d' % (tag, r), ids, max(8, min(a.t1_max or 24, 32)), xargs=xa, plp=True)
        gen = list(rec.get('gen_ids') or [])
        base = (prev_ids + prev_gen) if prev_ids is not None else []
        cp = common_prefix_l(ids, base) if base else 0
        n = rec['hit'][1] if rec['hit'] else 0
        rc = len(ids) - n if n else len(ids)
        first = gen[0] if gen else None
        bounds = sorted({i for i, t in enumerate(ids) if t == IM_START}
                        | {len(ids)} | {16384 * j for j in range(1, len(ids) // 16384 + 1)})
        gen_ok, lp = 'n/a', 'n/a'
        if a.cold and r > 0:
            cold = cli.complete('%s_R%d_cold' % (tag, r), ids, max(8, min(a.t1_max or 24, 32)),
                                xargs={'r8_park': 0, 'r8_resume': 0}, plp=True)
            g2 = list(cold.get('gen_ids') or [])
            gen_ok = '1' if (gen and g2 and gen[:8] == g2[:8]) else '0'
            lp, _ = cmp_plp(rec, cold, ids, (n + 1) if n else len(ids))
        print('[s1]   SHAPEB kind=%s round=%d prompt=%d prev=%d cp=%d hit=%s n=%d 重算=%d 首字=%s '
              'gen=%s msg=%d bounds=%s logprob=%s' % (
                  kind, r, len(ids), len(base), cp, rec['hit'], n, rc, first, gen_ok,
                  sum(1 for t in ids if t == IM_START), ','.join(str(x) for x in bounds), lp), flush=True)
        prev_ids, prev_gen, prev_text = list(ids), gen, rec.get('text') or ''
        if kind == 'tooledit' and r == 0:
            # 工具调用轮之后，把固定的 user 问题作为下一轮入口（消息已在 msgs 里）。
            pass


def do_shape(cli, a):
    """阶段 2 真实轮次形状（经 /tokenize 的聊天模板 = 客户端发聊天请求时服务端用的同一份 token；续算用 /v1/completions 流式测 TTFT）。
    kind: text（thinking 关、回答原样）/ think（thinking 开，客户端去掉 reasoning）/ thinkkeep（thinking 开，回传 reasoning_content）/
          tool（带 tools，模型发工具调用 → 客户端按结构化 tool_calls 回传 + tool 结果 a.rows token）/ toolc（工具调用按原文 content 回传）/
          resend（T2 与 T1 提示词相同）/ tailswap:<n>（换掉最后 n 个用户词元）——后两者走 _do_shape_ckpt（C1）。
    打印：回传历史与"T1 + 生成"的逐 token 公共前缀、命中情形与 n、重算 token 数、TTFT 续算 vs 冷算。"""
    kind = a.kind
    if kind in ('multiturn', 'midedit', 'tooledit'):
        return _do_shape_multi(cli, a, kind)
    if kind == 'resend' or kind.startswith('tailswap'):
        return _do_shape_ckpt(cli, a, kind)
    tag = 'sh_%s%d_%d_%s' % (kind, a.ctx, a.rows, os.urandom(2).hex())
    think = kind.startswith('think')
    tools = TOOLS if kind.startswith('tool') else None
    q = ('Use the read_file tool to open notes/item%d.txt, then summarize it.' % (a.ctx % 97)) if tools else \
        'In one short sentence, what does item %d record?' % (17 * 7 % 997)
    msgs = [{'role': 'system', 'content': 'You are a careful assistant.'},
            {'role': 'user', 'content': 'Session %s. Read this document.\n\n%s\n\n%s' % (tag, doc(cli, a.ctx, 29), q)}]
    ids1 = cli.chat_ids(msgs, tools=tools, think=think, effort='low' if think else None)
    x1 = {'r8_ckpt': 1} if a.turn == 1 else ({'r8_ckpt': 0} if a.turn == 2 else {})   # 1 强制 turn / 2 强制 end / 0 服务默认
    x1['r8_snap'] = 1                                       # 阶段 2：T1 带快照（情形 A 的候选）
    r1 = cli.complete(tag + '_T1', ids1, a.t1_max if not think else max(a.t1_max, 768), xargs=x1)
    gen = list(r1.get('gen_ids') or [])
    text = r1['text'] or ''
    am = {'role': 'assistant', 'content': text}
    if think:
        rs, _, ans = text.partition(TC)
        am = {'role': 'assistant', 'content': ans.strip()}
        if kind == 'thinkkeep':
            am['reasoning_content'] = rs.strip()
    if kind == 'tool':
        tc, pre = _parse_tool_xml(text)
        if tc is not None:
            am = {'role': 'assistant', 'content': pre, 'tool_calls': [tc]}
    fill = ('Line %d: the committee reviewed the ledger and recorded the outcome. ' * 1)
    if tools:
        body = ''.join(fill % i for i in range(a.rows // 13 + 1))
        nxt = [am, {'role': 'tool', 'content': body}]
    else:
        nxt = [am, {'role': 'user', 'content': ''.join(fill % i for i in range(a.rows // 13 + 1))}]
    try:
        ids2 = cli.chat_ids(msgs + nxt, tools=tools, think=think, effort='low' if think else None)
    except Exception as e:                                  # noqa: BLE001
        print('[s1]   SHAPE %s !!! 聊天模板渲染失败 %s' % (tag, _err_detail(e)), flush=True)
        return
    base = ids1 + gen
    cp = common_prefix_l(ids2, base)
    r2 = cli.complete(tag + '_T2', ids2, 16, stream=True)
    c2 = cli.complete(tag + '_T2cold', ids2, 16, xargs={'r8_park': 0, 'r8_resume': 0}, stream=True)
    n = r2['hit'][1] if r2['hit'] else 0
    newc = len(ids2) - len(base)
    # R10 问题 3：r8w4 把 turnckpt=2（= r8_ckpt=0 = end）误读成 turn。这里打印实际模式与服务端 plan 行的 K，以及分叉点前后的 token。
    ck = {1: 'turn', 2: 'end'}.get(a.turn, 'auto')
    Ks = [m.group(1) for ln in (r1.get('r8') or []) for m in [re.search(r'\] plan req=\S+ Ks=\[([^\]]*)\]', ln)] if m]
    print('[s1]   SHAPEDIAG kind=%s ckpt=%s planKs=%s P1=%d 公共前缀=%d（P1-公共=%d）回传[%d:%d]=%s 原[%d:%d]=%s' % (
        kind, ck, Ks[-1] if Ks else None, len(ids1), cp, len(ids1) - cp, max(0, cp - 2), cp + 4, ids2[max(0, cp - 2):cp + 4],
        max(0, cp - 2), cp + 4, base[max(0, cp - 2):cp + 4]), flush=True)
    print('[s1]   SHAPE kind=%s ctx=%d rows=%d ckpt=%s turnckpt=%d T1 finish=%s gen=%d toolcall=%s | 回传：公共前缀 %d / T1+生成 %d（T1 提示 %d）| '
          '新内容 %d | hit=%s 重算 %d（比新内容多 %d）| TTFT 续算 %.3f s / 冷算 %.3f s（×%.1f）' % (
              kind, a.ctx, a.rows, ck, a.turn, r1.get('finish'), len(gen), '<tool_call>' in text, cp, len(base), len(ids1),
              newc, r2['hit'], len(ids2) - n if n else len(ids2), (len(ids2) - n - newc) if n else -1,
              r2['ttft'] or -1, c2['ttft'] or -1, (c2['ttft'] or 0) / (r2['ttft'] or 1)), flush=True)


def _gen_tie(ra, rb, max_tokens=16):
    """两份生成序列 token 号不同、但解码文本等价（忽略大小写与首尾空白）→ 近并列，不算生成不一致。

    2026-12-02 c3s3 冒烟 shared：首 token 'item'(1163) vs 'Item'(1192)，logprob -0.714 vs -0.669（Δ=0.045），
    两份同形状冷算都取 'Item'；差异来自"恢复共享锚点 KV 后 38 行 prefill"的批形状噪声，不是串话。
    只接受 1～2 个不同位点、这些位点的文本忽略大小写相同、且其余位点 token 号全同；否则返回 None。
    """
    ga = list((ra.get('gen_ids') or [])[:max_tokens])
    gb = list((rb.get('gen_ids') or [])[:max_tokens])
    ta = list((ra.get('gen_tok') or [])[:max_tokens])
    tb = list((rb.get('gen_tok') or [])[:max_tokens])
    if not ga or len(ga) != len(gb) or len(ta) < len(ga) or len(tb) < len(gb):
        return None
    diff = [i for i, (x, y) in enumerate(zip(ga, gb)) if x != y]
    if not diff or len(diff) > 2:
        return None
    for i in diff:
        if ta[i].strip().lower() != tb[i].strip().lower():
            return None
    return [(i, ga[i], ta[i], gb[i], tb[i]) for i in diff]


POOL = {'H': [], 'V': [], 'N': [], 'S': [], 'C': []}   # 逐位置 |Δlogprob|（R12 §2.3 / §8.3 合并判用）


def _p50d(xs):
    xs = sorted(xs)
    return xs[int(0.5 * (len(xs) - 1))] if xs else -1.0


def _plp_delta(a, b, ids, lo):
    """逐位置 |Δlogprob|（位置 >= lo）：a=前、b=后。写进 JSON 供 R12 合并判，不再逐轮判 logprob。"""
    A, B = plp_map(a, ids), plp_map(b, ids)
    return [{'p': p, 'a': A[p], 'b': B[p], 'd': abs(A[p] - B[p])}
            for p in sorted(A) if p in B and p >= lo]


def _pool_file(cli):
    return os.path.join(cli.out, 'c3pool.json')


def _pool_add(cli, group, tag, d_res, d_cold, gen=None):
    """把本轮两组逐位置差值写进 <out>/c3pool.json；group=H（multi 换回）/ V（vram 显存续算）/ S（shared）/
    C（C1 的 resend·tailswap20 续算 vs cold，R12 §8.3）。d_cold 对 H/V/S 是 cold vs cold2（进 N 组），
    对 C 是同提示词的 cold vs cold2（进 N_C 组，R12 §9.1 作 C1POOL 的参照）。
    gen = 本轮生成是否与 cold/cold2 一致（R12 §6 的 C3GEN 合并判、§8.3 的 C1POOL 合并判用；None = 未判）。"""
    for x in d_res:
        POOL[group].append(x['d'])
    for x in d_cold:
        POOL['N'].append(x['d'])
    path = _pool_file(cli)
    try:
        with open(path) as f:
            data = json.load(f)
    except (OSError, ValueError):
        data = {'rounds': []}
    rec = {'group': group, 'tag': tag, 'resume_vs_cold': d_res, 'cold_vs_cold2': d_cold}
    if gen is not None:
        rec['gen'] = bool(gen)
    data['rounds'].append(rec)
    with open(path, 'w') as f:
        json.dump(data, f)


def _c3_gate(cli, tag, ids, r_res, cut, max_tokens=16, group='H'):
    """R12 口径：每轮只判"生成"（2.2 第 2 条），logprob 不再逐轮判，改为把逐位置差值存 JSON、合并判（2.3）。

    冷算基线必须与续算用同一切块（r8_split_at=cut，与 GATE-C1 的 cold1 一致）：不然续算的 50 行一段
    与冷算的一整段 batch 形状不同，logprob 会差 1e-2～1e0（2026-12-01 c3s1 冒烟）。
    冷算跑两遍（cold、cold2）：生成与任一相同即 PASS；唯一放宽是 `_gen_tie`（不同位点 <=2 且解码文本忽略
    大小写相同，例如 c3s3 的 'item'/'Item'）。生成结果（gen）随本轮一起写进 c3pool.json，供 R12 §6 的
    C3GEN 合并判使用；单轮不一致不再在这里判 FAIL（由调用方决定，见 _multi_run / do_shared）。
    返回 (gen_ok, lp 文本, cold)；组 H/V/S 的 resume-vs-cold 与两组的 cold-vs-cold2 都写进 c3pool.json。
    """
    xc = {'r8_park': 0, 'r8_resume': 0, 'r8_split_at': int(cut or len(ids))}
    lo = (cut + 1) if cut else len(ids)
    cold = cli.complete(tag + '_cold', ids, max_tokens, xargs=dict(xc), plp=True)
    cold2 = cli.complete(tag + '_cold2', ids, max_tokens, xargs=dict(xc), plp=True)
    s_lp, m_lp = cmp_plp(r_res, cold, ids, lo)
    s_cc, m_cc = cmp_plp(cold, cold2, ids, lo)
    gr = (r_res.get('gen_ids') or [])[:max_tokens]
    gc = ((cold.get('gen_ids') or [])[:max_tokens], (cold2.get('gen_ids') or [])[:max_tokens])
    gen_ok = bool(gr) and any(gr == x for x in gc)
    tie = ''
    if not gen_ok:                                # 近并列：文本等价，token 号不同
        for c in (cold, cold2):
            d = _gen_tie(r_res, c, max_tokens)
            if d:
                gen_ok = True
                tie = ' | 生成近并列 %s' % '，'.join('%r/%r@%d' % (x[2], x[4], x[0]) for x in d)
                break
    _pool_add(cli, group, tag, _plp_delta(r_res, cold, ids, lo), _plp_delta(cold, cold2, ids, lo), gen=gen_ok)
    return gen_ok, ('%s | 冷算自噪声 %s%s' % (s_lp, s_cc, tie)), cold


def _multi_run(cli, a, n_sess, group, gate_name, title, judge_gen=True):
    """C3 多段会话轮流续聊（n_sess 段 × a.rounds 轮）。R12 §6：逐轮硬门槛只剩命中与重算
    （hit=('B',n)、重算−新内容 ≤ 8，2.2 第 1 条）与搬运校验（第 3 条）；生成不一致单轮不再判 FAIL，
    该轮打 `PASS（生成不一致，计入 C3GEN）` 并计数，由 do_c3pool 的合并判 C3GEN 统一判比例。
    logprob 只进合并判（2.3）。对照组 vram（judge_gen=False）同样只判命中与重算，生成不一致
    只记录（`VRAM 对照 生成不一致 round=…（不判）`）并计数 vram_gen_mismatch。"""
    tag0 = '%s_%s' % (title, os.urandom(2).hex())
    S = []
    for i in range(n_sess):
        t = '%s_s%d' % (tag0, i)
        msgs, ids1, r1 = turn1(cli, a.ctx, 300 + i, t, a.t1_max)
        S.append({'i': i, 'tag': t, 'msgs': msgs, 'ids': ids1, 'text': r1['text'] or ''})
        print('[s1]   %s 段 %d 建立：prompt=%d gen=%d' % (
            title.upper(), i, len(ids1), len(r1.get('gen_ids') or [])), flush=True)
    bad = 0
    vgm = 0                                       # 对照组生成不一致计数（只记录，不判）
    gmis = 0                                      # 被测组生成不一致计数（计入 C3GEN 合并判）
    nround = 0                                    # 被测组已判轮数（有命中的轮）
    for r in range(1, a.rounds + 1):
        for s in S:
            tag = '%s_r%d' % (s['tag'], r)
            prev = list(s['ids'])
            s['msgs'] = s['msgs'] + [{'role': 'assistant', 'content': s['text']},
                                     {'role': 'user', 'content': 'Continue. ' * max(1, a.suffix // 3)}]
            ids2 = cli.chat_ids(s['msgs'])
            stream = bool(getattr(a, 'stream', 0))
            rr = cli.complete(tag, ids2, 16, xargs={'r8_resume': 1, 'r8_ckpts': 1},
                              plp=not stream, stream=stream)
            new = len(ids2) - len(prev)
            n = rr['hit'][1] if rr['hit'] else 0
            rec = len(ids2) - n if n else len(ids2)
            extra = rec - new
            hit_ok = bool(rr['hit']) and rr['hit'][0] == 'B' and extra <= 8
            gen_ok = False
            s_lp = 'n/a'
            if rr['hit'] and not stream:                 # 流式没有 prompt_logprobs，不判生成
                gen_ok, s_lp, _c = _c3_gate(cli, tag, ids2, rr, n, group=group)
                if judge_gen:
                    nround += 1
            # R12 §6：命中与重算是逐轮硬判；生成不一致单轮不判 FAIL。
            bad += 0 if hit_ok else 1
            if not hit_ok:
                st = 'FAIL'
            elif gen_ok:
                st = 'PASS'
            elif judge_gen:
                gmis += 1
                st = 'PASS（生成不一致，计入 C3GEN）'
            else:
                vgm += 1
                st = 'PASS（生成不判）'
            # R14 B2-W3：NVMe 窗口要按轮核对「从盘命中」与首字。nvme 取本请求新增的 [r8] 日志里的
            # `C3 NVMe 读回 … 校验=ok`（读回发生在 hit 之前），ttft 只有流式才有（非流式打 '-'）。
            nvme = 1 if any('C3 NVMe 读回' in x and '校验=ok' in x
                            for x in (rr.get('r8') or [])) else 0
            ttft = rr.get('ttft')
            print('[s1]   %s sess=%d round=%d hit=%s n=%d 重算 %d（新内容 %d，多 %d）| 生成 %s | logprob %s'
                  ' | ttft=%s nvme=%d | %s' % (
                      title.upper(), s['i'], r, rr['hit'], n, rec, new, extra, gen_ok, s_lp,
                      ('%.3f' % ttft) if ttft is not None else '-', nvme, st), flush=True)
            if not judge_gen and rr['hit'] and not gen_ok:
                print('[s1]   %s 对照 生成不一致 round=%d（不判）' % (title.upper(), r), flush=True)
            s['ids'], s['text'] = ids2, rr['text'] or ''
    if judge_gen:
        tail = '；生成不一致 %d/%d（C3GEN 合并判）' % (gmis, nround)
    else:
        tail = '；vram_gen_mismatch=%d' % vgm
    print('[s1]   %s %s %s（%d 段 × %d 轮；命中/重算未过 %d%s）' % (
        gate_name, tag0, 'PASS' if bad == 0 else 'FAIL', n_sess, a.rounds, bad, tail), flush=True)


def do_multi(cli, a):
    """R12 §2.1 multi：32K，3 段 × 4 轮，段间交替（每次命中都必须从主机换回）；逐轮硬门槛全判。"""
    _multi_run(cli, a, max(2, a.sessions), 'H', 'GATE-C3multi', 'multi')


def do_fill(cli, a):
    """C3 排查加载步：建立 a.sessions 段互不相同的 32K 会话（每段一次 T1，随后停车）。
    X/Y 先用 multi 3 段 × 1 轮，再用 fill 补到主机预算 ≥80%；Z 用 fill 1 段。
    不做续算、不判门槛，只把会话停在 VRAM/主机里（模块自己按 MULTI_VRAM 下放）。"""
    tag0 = 'fill_%s' % os.urandom(2).hex()
    for i in range(max(1, a.sessions)):
        t = '%s_s%d' % (tag0, i)
        msgs, ids1, r1 = turn1(cli, a.ctx, 1200 + i, t, a.t1_max)
        print('[s1]   FILL i=%d prompt=%d gen=%d hit=%s' % (
            i, len(ids1), len(r1.get('gen_ids') or []), r1['hit']), flush=True)
    print('[s1]   FILL DONE n=%d ctx=%d' % (max(1, a.sessions), a.ctx), flush=True)


def do_vram(cli, a):
    """R12 §2.1 vram（对照）：32K，1 段 × 4 轮，不切换（每次命中都是 KV 留在显存的 C1 路径）。
    R12 §5：只判命中与重算（hit B、重算−新内容 ≤8）；生成不一致只记录、计数 vram_gen_mismatch，
    不判、不终止窗口。logprob 仍进 V/N 组，由 c3pool 合并判。"""
    _multi_run(cli, a, 1, 'V', 'GATE-C3vram', 'vram', judge_gen=False)


def _plan_ks(rec):
    """从 r8 日志的 plan 行取出 Ks=[('auto', 32818), …]（多条 plan 取最后一条）。"""
    out = []
    for ln in rec.get('r8') or []:
        if 'plan req=' not in ln:
            continue
        m = re.search(r'Ks=\[(.*?)\]', ln)
        if m:
            out = [(x[0], int(x[1])) for x in re.findall(r"\('([^']+)', (\d+)\)", m.group(1))]
    return out


def do_shared(cli, a):
    """R12 §3.1 shared16 / shared32：3 个不同会话共用同一段 >=16K/32K 开头、各自不同的问题。
    段 0 停车时 plan 行必须含 shared@ctx（只落在 NAT_MAX=16384 的倍数或末尾 <=64 行，不许额外切刀）；
    段 1、2 必须命中该共享锚点（n >= ctx 且 n <= 公共前缀、公共前缀 - n <= 64）。logprob 进 S 组。"""
    tag0 = 'sh3_%s' % os.urandom(2).hex()
    need = max(16384, a.ctx)                       # shared16 -> 16384；shared32 -> 32768
    gate_name = 'GATE-C3shared%d' % (16 if need == 16384 else 32)
    opening = doc(cli, a.ctx, 71)                  # --ctx = 共享开头长度（窗口用 16384 / 32768）
    ids_all, recs = [], []
    for i in range(max(2, a.sessions)):
        t = '%s_s%d' % (tag0, i)
        msgs = [{'role': 'system', 'content': 'You are a careful assistant.'},
                {'role': 'user', 'content': '%s\n\nQuestion %d: name one item from the document and say OK.' % (opening, i)}]
        ids = cli.chat_ids(msgs, think=False)
        ids_all.append(ids)
        if i == 0:
            r = cli.complete(t, ids, a.t1_max, xargs={'r8_snap': 0})
            ks = _plan_ks(r)
            has_sh = any(nm == 'shared@%d' % need for nm, _k in ks)
            # 免切检查：共享锚点只许落在 16384 的倍数，或末尾 <=64 行；其余位置只能是 C1 的 auto/turn/grid/tail/uturn
            P = len(ids)
            badk = [(nm, k) for nm, k in ks
                    if nm.startswith('shared@') and not (k % 16384 == 0 or (P - k) <= 64)]
            print('[s1]   SHARED3 段 0 建立：prompt=%d | Ks=%s | 共享锚点 %s、越界 %s' % (
                P, ks, has_sh, badk or '无'), flush=True)
            if not has_sh or badk:
                print('[s1]   SHARED3 段 0 没有 %s 的共享锚点或被切到非免切位置（本例 FAIL）' % ('shared@%d' % need), flush=True)
            first_len = P
            recs.append(has_sh and not badk)
            continue
        rr = cli.complete(t, ids, 16, xargs={'r8_resume': 1, 'r8_ckpts': 1}, plp=True)
        n = rr['hit'][1] if rr['hit'] else 0
        cp = common_prefix_l(ids, ids_all[0])
        hit_ok = (bool(rr['hit']) and rr['hit'][0] == 'B' and n >= need and n <= cp
                  and cp - n <= 64)
        gen_ok = False
        s_lp = 'n/a'
        if rr['hit']:
            gen_ok, s_lp, _c = _c3_gate(cli, t, ids, rr, n, group='S')
        # R12 §6：命中与重算逐轮硬判；生成不一致单轮不判 FAIL，计入 C3GEN（shared16/32 合并）。
        gate = hit_ok
        recs.append(gate)
        if not hit_ok:
            st = 'FAIL'
        elif gen_ok:
            st = 'PASS'
        else:
            st = 'PASS（生成不一致，计入 C3GEN）'
        print('[s1]   SHARED3 sess=%d 公共前缀 %d（段 0 提示 %d）| hit=%s n=%d 重算 %d（前缀后 %d，多 %d）| 生成 %s | logprob %s | %s' % (
            i, cp, first_len, rr['hit'], n, len(ids) - n if n else len(ids), len(ids) - cp,
            (len(ids) - n) - (len(ids) - cp) if n else -1, gen_ok, s_lp, st), flush=True)
    print('[s1]   %s %s %s（%d 段共享同一开头；第二个起命中）' % (
        gate_name, tag0, 'PASS' if recs and all(recs) else 'FAIL', len(recs) + 1), flush=True)


def do_firstcost(cli, a):
    """R12 §3.1 首轮成本：ctx 长度的全新提示词（各自独一无二），每轮测首字时间（TTFT）。
    共享开 / 关做不到按请求切换，由窗口在 A 组（SHARED_SLOTS=3）与 B.2（=0）各跑一遍，
    判断按"第几次运行"对齐、取中位数比（<= 1.03）。"""
    ctx = a.ctx
    ts = []
    # 先打 START：即使后面单次请求出错，窗口里也能看到这个子命令确实跑了（c3r12s2ef1 的教训）。
    print('[s1]   FIRSTCOST START scfg=%s ctx=%d reps=%d' % (a.scfg, ctx, max(1, a.reps)), flush=True)
    for rep in range(max(1, a.reps)):
        seed = 900 + rep
        nonce = 'c3fc_%d_%d' % (ctx, rep)          # 两个容器用同一提示词，便于按 rep 对齐
        try:
            msgs = [{'role': 'system', 'content': 'You are a careful assistant.'},
                    {'role': 'user', 'content': 'Run %s.\n\n%s\n\nSummarize item %d in one sentence.' % (
                        nonce, doc(cli, ctx, seed), seed % 997)}]
            ids = cli.chat_ids(msgs)
            r = cli.complete('%s_fc%d' % (nonce, rep), ids, 1, xargs={'r8_park': 0}, stream=True)
            ttft = r.get('ttft')
            ttft = -1.0 if ttft is None else float(ttft)
            plen = len(ids)
        except Exception as e:                      # noqa: BLE001
            print('[s1]   FIRSTCOST scfg=%s ctx=%d rep=%d prompt=-1 ttft=-1.000 ERROR %r' % (
                a.scfg, ctx, rep, e), flush=True)
            ts.append(-1)
            continue
        ts.append(ttft)
        print('[s1]   FIRSTCOST scfg=%s ctx=%d rep=%d prompt=%d ttft=%.3f' % (
            a.scfg, ctx, rep, plen, ttft), flush=True)
    ok = [x for x in ts if x >= 0]
    med = sorted(ok)[len(ok) // 2] if ok else -1
    print('[s1]   FIRSTCOST TSUM scfg=%s ctx=%d med=%.3f n=%d' % (a.scfg, ctx, med, len(ok)), flush=True)


def do_c3pool(cli, a):
    """R12 §2.3 合并判：把 c3pool.json 里同一窗口所有轮的逐位置 |Δlogprob| 汇成 H/V/N/S 四组。
    H = multi 续算 vs cold（主机换回）；V = vram 续算 vs cold（C1 显存路径）；N = 全部 cold vs cold2；
    S = shared 续算 vs cold。门槛：H.p50/p90 <= 1.5×max(V,N)，S 同。

    R12 §6 另判 C3GEN：被测用例（multi；第二步把 shared16 与 shared32 合并）单轮生成不一致数 G
    占总轮数 N 不超过 floor(0.25N)。打印 `C3GEN multi 不一致 G/N 门槛 <=… PASS|FAIL（vram 对照 g/n）`，
    第二步再打一行 `C3GEN shared …`。vram 对照的 g/n 只报不判。

    R12 §8.3 + §9.1 另判 C1POOL：C 组（resend 32K、tailswap20 32K 各 3 次）的续算 vs cold 逐位置 |Δlogprob|
    汇成 C，参照改用同一批 C1 提示词自己 cold vs cold2 的噪声 N_C：
    C.p50/p90 <= 1.5×N_C.p50/p90；6 次里生成与冷算不一致 <= 1 次。
    打印 `C1POOL C p50/p90=… N_C p50/p90=… 门槛 … PASS|FAIL（nC=…；nN_C=…；生成不一致 g/6）`。"""
    try:
        with open(_pool_file(cli)) as f:
            data = json.load(f)
    except (OSError, ValueError):
        print('[s1]   C3POOL 缺 c3pool.json（没有 multi/vram 的逐位置数据）FAIL', flush=True)
        print('[s1]   C3GEN multi 不一致 缺/缺 门槛 n/a FAIL（vram 对照 缺）', flush=True)
        return

    def pct(xs, q):
        xs = sorted(xs)
        if not xs:
            return None
        return xs[int(q * (len(xs) - 1))]

    def gst(grp):
        """该组"有生成判定"的轮：(不一致 G, 总轮数 N)。"""
        rs = [r for r in (data.get('rounds') or []) if r.get('group') == grp and 'gen' in r]
        return sum(1 for r in rs if not r['gen']), len(rs)

    gv, nv = gst('V')
    vtxt = ('%d/%d' % (gv, nv)) if nv else '缺'

    def gen_line(grp, label):
        gg, nn = gst(grp)
        if not nn:
            return '[s1]   C3GEN %s 不一致 缺/缺 门槛 n/a FAIL（vram 对照 %s）' % (label, vtxt)
        thr = int(0.25 * nn)                       # floor(0.25N)
        return '[s1]   C3GEN %s 不一致 %d/%d 门槛 <=%d %s（vram 对照 %s）' % (
            label, gg, nn, thr, 'PASS' if gg <= thr else 'FAIL', vtxt)

    gen_lines = [gen_line('H', 'multi')]
    if any(r.get('group') == 'S' and 'gen' in r for r in (data.get('rounds') or [])):
        gen_lines.append(gen_line('S', 'shared'))

    g = {'H': [], 'V': [], 'N': [], 'S': [], 'C': [], 'NC': []}
    for r in data.get('rounds') or []:
        grp = r.get('group')
        if grp not in ('H', 'V', 'S', 'C'):
            continue
        g[grp].extend(x['d'] for x in (r.get('resume_vs_cold') or []))
        # C 的 cold vs cold2 是同提示词自噪声 N_C（§9.1），不能混进 multi/vram 的 N。
        g['NC' if grp == 'C' else 'N'].extend(x['d'] for x in (r.get('cold_vs_cold2') or []))
    stats = {k: (pct(v, 0.5), pct(v, 0.9), len(v)) for k, v in g.items()}
    fmt = lambda k: ('%s p50/p90=%.2e/%.2e' % (k, stats[k][0], stats[k][1])) if stats[k][2] else ('%s 缺' % k)
    t50 = t90 = None
    if not g['H'] or not g['V'] or not g['N']:
        print('[s1]   C3POOL %s %s %s 门槛 n/a FAIL（H/V/N 缺组）' % (fmt('H'), fmt('V'), fmt('N')), flush=True)
    else:
        t50, t90 = 1.5 * max(stats['V'][0], stats['N'][0]), 1.5 * max(stats['V'][1], stats['N'][1])
        ok = stats['H'][0] <= t50 and stats['H'][1] <= t90
        print('[s1]   C3POOL %s %s %s 门槛 p50<=%.2e p90<=%.2e %s（%s）' % (
            fmt('H'), fmt('V'), fmt('N'), t50, t90, 'PASS' if ok else 'FAIL',
            '；'.join('n%s=%d' % (k, stats[k][2]) for k in ('H', 'V', 'N'))), flush=True)
        if g['S']:
            s50, s90 = stats['S'][0], stats['S'][1]
            ok_s = s50 <= t50 and s90 <= t90
            print('[s1]   C3POOLS S p50/p90=%.2e/%.2e 门槛 p50<=%.2e p90<=%.2e %s（nS=%d）' % (
                s50, s90, t50, t90, 'PASS' if ok_s else 'FAIL', len(g['S'])), flush=True)
    # R12 §8.3 + §9.1：C1 合并判（C 组 = resend/tailswap20 续算 vs cold 的逐位置 |Δlogprob|）。
    # 参照 = 同一批 C1 提示词 cold vs cold2 的噪声 N_C（不再用 multi/vram 的 V、N）；
    # 生成不一致 <= floor(0.25 × 次数)（6 次 → 1 次）。
    gc1, nc1 = gst('C')
    if not g['C'] or nc1 == 0:
        print('[s1]   C1POOL C 缺（没有 C1 逐位置数据）FAIL', flush=True)
    elif stats['C'][2] == 0 or not g['NC']:
        print('[s1]   C1POOL C p50/p90=%.2e/%.2e N_C 缺 门槛 n/a FAIL（nC=%d；生成不一致 %d/%d）' % (
            stats['C'][0] or 0.0, stats['C'][1] or 0.0, stats['C'][2], gc1, nc1), flush=True)
    else:
        t50c, t90c = 1.5 * stats['NC'][0], 1.5 * stats['NC'][1]
        okc = stats['C'][0] <= t50c and stats['C'][1] <= t90c
        print('[s1]   C1POOL C p50/p90=%.2e/%.2e N_C p50/p90=%.2e/%.2e 门槛 p50<=%.2e p90<=%.2e %s'
              '（nC=%d；nN_C=%d；生成不一致 %d/%d）' % (
                  stats['C'][0], stats['C'][1], stats['NC'][0], stats['NC'][1],
                  t50c, t90c, 'PASS' if okc else 'FAIL',
                  stats['C'][2], stats['NC'][2], gc1, nc1), flush=True)
    for ln in gen_lines:
        print(ln, flush=True)


def do_evictc3(cli, a):
    """C3 淘汰：一段 32K 会话停车后，用若干互不相同的 32K 会话把主机预算挤爆（窗口里把
    PAITON_FN_R8_HOST_PIN_GB 设小）；再回到第一段：必须正确冷算（已被淘汰 → hit=None），
    生成与同一提示词冷算对照相同。R12 §8.2：淘汰行必须是**段 0 的 sid**（跨层 LRU 先淘汰最久没用的），
    且该行释放字节 > 0；日志里出现 host_refuse 不算淘汰证据。"""
    tag = 'ev3_%s' % os.urandom(2).hex()
    msgs, ids1, r1 = turn1(cli, a.ctx, 777, tag, a.t1_max)
    sid0 = None                                    # 段 0 的 sid（park 行「多会话 sid=N」；取不到就退到 offload 行）
    for ln in (r1.get('r8') or []):
        m = re.search(r'多会话 sid=(\d+)', ln) or re.search(r'C3 offload sid=(\d+)', ln)
        if m:
            sid0 = int(m.group(1))
            break
    print('[s1]   EVICTC3 段 0 建立：prompt=%d gen=%d sid=%s' % (
        len(ids1), len(r1.get('gen_ids') or []), sid0), flush=True)

    def _ev(rec):
        """真正的淘汰/拒绝证据。'miss' 只是冷算（没停车/没命中），不能当淘汰证据（R12 §7）。"""
        return [x for x in (rec.get('r8') or [])
                if 'C3 淘汰' in x or 'C3 host_refuse' in x or 'C3 evict' in x]

    ev = []
    for i in range(max(1, a.fills)):
        t = '%s_f%d' % (tag, i)
        m2, i2, r2 = turn1(cli, a.ctx, 800 + i, t, 8)
        ev += _ev(r2)
        print('[s1]   EVICTC3 填充 %d：prompt=%d hit=%s' % (i, len(i2), r2['hit']), flush=True)
    msgs = msgs + [{'role': 'assistant', 'content': r1['text'] or ''},
                   {'role': 'user', 'content': 'One more detail please. ' * max(1, a.suffix // 8)}]
    ids2 = cli.chat_ids(msgs)
    rr = cli.complete(tag + '_back', ids2, 24, xargs={'r8_resume': 1}, plp=True)
    ev += _ev(rr)
    cold = cli.complete(tag + '_cold', ids2, 24, xargs={'r8_park': 0, 'r8_resume': 0}, plp=True)
    gen_same = (rr.get('gen_ids') or [])[:24] == (cold.get('gen_ids') or [])[:24]
    hit = rr['hit']
    cold_path = hit is None
    # R12 §8.2：淘汰行必须是段 0 的 sid（跨层 LRU 先淘汰最久没用的段 0），且释放字节 > 0；
    # 回来 hit=None，生成同冷算。四条都满足才 PASS。
    EV = re.compile(r'C3 淘汰 sid=(\d+)（([^）]*)）：释放 (\d+) 块、主机 (\d+) 字节')
    evs = [EV.search(x) for x in ev]
    evs = [(int(m.group(1)), int(m.group(4)), m.group(2)) for m in evs if m]
    sid_hit = bool(sid0 is not None and any(s == sid0 for s, _b, _r in evs))
    ev_bytes = max([b for s, b, _r in evs if s == sid0] or [0])
    ev_ok = sid_hit and ev_bytes > 0
    gate = gen_same and cold_path and ev_ok
    why = []
    if not cold_path:
        why.append('回来仍命中（hit=%s，要 None）' % (hit,))
    if not ev:
        why.append('无淘汰/拒绝日志行')
    elif sid0 is None:
        why.append('取不到段 0 的 sid')
    elif not sid_hit:
        why.append('淘汰的不是段 0（段 0 sid=%s；淘汰 %s）' % (
            sid0, [(s, r) for s, _b, r in evs] or '无淘汰行'))
    elif ev_bytes <= 0:
        why.append('段 0 的淘汰行释放字节 = %d（要 > 0）' % ev_bytes)
    if not gen_same:
        why.append('生成与冷算不同')
    print('[s1]   EVICTC3 回来 hit=%s（%s）| 生成与冷算对照 %s | 淘汰/拒绝日志 %d 行 | 段 0 sid=%s 淘汰 %s 主机字节 %d | %s' % (
        hit, '已淘汰→冷算' if cold_path else '仍命中', gen_same, len(ev), sid0,
        '是' if sid_hit else '否', ev_bytes, 'PASS' if gate else 'FAIL'), flush=True)
    print('[s1]   GATE-C3evict %s %s（fills=%d；hit=%s；生成同冷算 %s；淘汰/拒绝日志 %d 行；段 0 sid=%s；淘汰段 0 %s；释放字节 %d；%s）' % (
        tag, 'PASS' if gate else 'FAIL', a.fills, hit, gen_same, len(ev), sid0, sid_hit, ev_bytes,
        '；'.join(why) if why else 'ok'), flush=True)


def do_evict(cli, a):
    """停车 ctx（a.ctx）→ 无关的同长度请求（需要 KV 池）→ 回到第一段对话：应当冷算、正确、无错误。对照 = 同一 T2 冷算。"""
    tag = 'ev%d_%s' % (a.ctx, os.urandom(2).hex())
    msgs, ids1, r1 = turn1(cli, a.ctx, 37, tag, 16)
    o = [{'role': 'user', 'content': 'Other session %s.\n\n%s\n\nSay OK.' % (tag, doc(cli, a.ctx, 59))}]
    ro = cli.complete(tag + '_other', cli.chat_ids(o), 8)
    msgs += [{'role': 'assistant', 'content': r1['text'] or ''}, {'role': 'user', 'content': 'One more detail please.'}]
    ids2 = cli.chat_ids(msgs)
    r2 = cli.complete(tag + '_T2', ids2, 24)
    rc = cli.complete(tag + '_T2ctl', ids2, 24, xargs={'r8_park': 0, 'r8_resume': 0})
    lines = [x for x in (ro['r8'] + r2['r8']) if 'drop' in x or 'evict' in x or 'miss' in x]
    print('[s1]   EVICT %s 无关请求 prompt=%d；回来 T2 hit=%s；生成与冷算对照 %s；相关日志：%s' % (
        tag, ro and len(cli.chat_ids(o)), r2['hit'], cmp_gen(r2, rc, 24),
        ' | '.join(x.split('[r8] ', 1)[-1][:80] for x in lines[-3:])), flush=True)


def do_needle(cli, a):
    tag = 'needle%d_%s' % (a.ctx, os.urandom(3).hex())
    code = 'K%d-%s' % (a.ctx, os.urandom(2).hex().upper())
    msgs = [{'role': 'system', 'content': 'You are a careful assistant.'},
            {'role': 'user', 'content': 'Remember: the vault code is %s.\n\n%s\n\nSay OK.' % (code, doc(cli, a.ctx, 5))}]
    ids1 = cli.chat_ids(msgs)
    xs = {'r8_snap': a.snap} if a.snap >= 0 else None
    r1 = cli.complete(tag + '_T1', ids1, 16, xargs=xs)
    msgs += [{'role': 'assistant', 'content': r1['text'] or 'OK'}, {'role': 'user', 'content': 'Name one item number from the document.'}]
    r2 = cli.complete(tag + '_T2', cli.chat_ids(msgs), 24, xargs=xs)
    msgs += [{'role': 'assistant', 'content': r2['text'] or ''}, {'role': 'user', 'content': 'What is the vault code? Answer with the code only.'}]
    r3 = cli.complete(tag + '_T3', cli.chat_ids(msgs), 24, xargs=xs)
    ok = code in (r3['text'] or '')
    print('[s1]   NEEDLE %s %s（T2 hit=%s T3 hit=%s，答 %r）' % (tag, 'PASS' if ok else 'FAIL', r2['hit'], r3['hit'],
                                                         (r3['text'] or '')[:40]), flush=True)


def do_speed(cli, a):
    for ctx in [int(x) for x in a.ctx_list.split(',')]:
        tag = 'speed%d_%s' % (ctx, os.urandom(3).hex())
        msgs, ids1, r1 = turn1(cli, ctx, 23, tag)
        msgs += [{'role': 'assistant', 'content': r1['text'] or ''},
                 {'role': 'user', 'content': 'Continue. ' * (a.suffix // 3)}]
        ids2 = cli.chat_ids(msgs)
        cold = cli.complete(tag + '_T2cold', ids2, 64, xargs={'r8_resume': 0, 'r8_park': 0}, stream=True)
        rx = {'r8_resume_step': a.step_cap} if a.step_cap else None
        res = cli.complete(tag + '_T2resume', ids2, 64, xargs=rx, stream=True)
        msgs += [{'role': 'assistant', 'content': res['text'] or ''}, {'role': 'user', 'content': 'And then? ' * (a.suffix // 3)}]
        ids3 = cli.chat_ids(msgs)
        cold3 = cli.complete(tag + '_T3cold', ids3, 64, xargs={'r8_resume': 0, 'r8_park': 0}, stream=True)
        res3 = cli.complete(tag + '_T3resume', ids3, 64, xargs=rx, stream=True)
        for t, c, r in (('T2', cold, res), ('T3', cold3, res3)):
            if c.get('ttft') and r.get('ttft'):
                print('[s1]   SPEED ctx=%d step_cap=%d %s TTFT cold %.3fs resume %.3fs (×%.1f) total %.2f/%.2f hit=%s' % (
                    ctx, a.step_cap, t, c['ttft'], r['ttft'], c['ttft'] / r['ttft'], c['wall'], r['wall'], r['hit']), flush=True)


def do_between(cli, a):
    tag = 'between%d_%s' % (a.ctx, os.urandom(3).hex())
    msgs, ids1, r1 = turn1(cli, a.ctx, 31, tag)
    cli.complete(tag + '_unrelated', cli.chat_ids([{'role': 'user', 'content': 'Give me a title for a report.'}]), 16)
    msgs += [{'role': 'assistant', 'content': r1['text'] or ''}, {'role': 'user', 'content': 'One more detail please.'}]
    r2 = cli.complete(tag + '_T2', cli.chat_ids(msgs), 16)
    print('[s1]   BETWEEN %s：无关请求之后回来 hit=%s' % (tag, r2['hit']), flush=True)


def do_lmtail(cli, a):
    """问题 2 的判别实验：同一段文本取不同长度（因果模型：短提示词的每个位置都应等于长提示词同位置），
    长度 = 4096k + r：r ∈ [1,64]（按层分段末段 <= 64 行）与 r > 64 / r = 0 对比；每个长度跑两遍。r8_park=0：模块不打计划、不停车
    （模块加载时末段保护仍会把 r ∈ [1,64] 的块切开 —— 那正是要验证的修法）。"""
    tag = 'lmtail_%s' % os.urandom(3).hex()
    base = cli.tok(doc(cli, a.ctx + 400, 61))
    lens = [int(x) for x in a.lens.split(',')]
    L0 = max(lens)
    ids = base[:L0]
    R = {}
    for L in lens:
        for k in (1, 2):
            R[(L, k)] = cli.complete('%s_L%d_%d' % (tag, L, k), ids[:L], 1, xargs={'r8_park': 0, 'r8_resume': 0}, plp=True)
    ref = R[(L0, 1)]
    def st(x, y, ids_, lo, hi):
        A, B = plp_map(x, ids_), plp_map(y, ids_)
        pos = [p for p in range(lo, hi) if p in A and p in B]
        d = [abs(A[p] - B[p]) for p in pos]
        if not d:
            return 'n/a'
        big = [p for p, v in zip(pos, d) if v > 0.05]
        ds = sorted(d)
        return 'n=%d p50=%.2e p90=%.2e max=%.2e exact=%d first>0.05@%s last>0.05@%s' % (
            len(d), ds[len(d) // 2], ds[int(0.9 * (len(d) - 1))], ds[-1], sum(1 for v in d if v == 0),
            big[0] if big else None, big[-1] if big else None)
    def st2(x, y, ids_x, ids_y, lo, hi):           # x 用自己的长度对齐，y（参照）用全长对齐
        A, B = plp_map(x, ids_x), plp_map(y, ids_y)
        pos = [p for p in range(lo, hi) if p in A and p in B]
        d = [abs(A[p] - B[p]) for p in pos]
        if not d:
            return 'n/a'
        big = [p for p, v in zip(pos, d) if v > 0.05]
        ds = sorted(d)
        return 'n=%d p50=%.2e p90=%.2e max=%.2e exact=%d first>0.05@%s last>0.05@%s' % (
            len(d), ds[len(d) // 2], ds[int(0.9 * (len(d) - 1))], ds[-1], sum(1 for v in d if v == 0),
            big[0] if big else None, big[-1] if big else None)
    for L in lens:
        r = L % 4096
        print('[s1]   LMTAIL L=%d (r=%d%s) | run1-vs-run2 %s | run1-vs-ref(L=%d) %s' % (
            L, r, ' <=64!' if 1 <= r <= 64 else '', st(R[(L, 1)], R[(L, 2)], ids[:L], 1, L),
            L0, st2(R[(L, 1)], ref, ids[:L], ids, 1, L)), flush=True)


def do_probe(cli, a):
    """长提示词冷算一次（r8_park=0、r8_resume=0：模块不打计划、不切块、不停车），看引擎是否扛得住（r8s1b 32K OOM 的对照）。"""
    tag = 'probe%d_%s' % (a.ctx, os.urandom(3).hex())
    msgs = [{'role': 'user', 'content': 'Session %s.\n\n%s\n\nReply OK.' % (tag, doc(cli, a.ctx, 41))}]
    ids = cli.chat_ids(msgs)
    try:
        r = cli.complete(tag, ids, 8, xargs={'r8_park': 0, 'r8_resume': 0})
        print('[s1]   PROBE %s OK（%d token，%.1fs）' % (tag, len(ids), r['wall']), flush=True)
    except Exception as e:                          # noqa: BLE001
        print('[s1]   PROBE %s FAIL %r' % (tag, e), flush=True)


# ---------------------------------------------------------------- C2 第一步：首轮提示词走解码路径（work/r11/C2_设计与判据.md 第 3 节）
def _fresh_ids(cli, L, tag):
    """长度正好 L 词元的提示词；开头一段随机串（每次不同，避免与任何旧提示词共享前缀）。"""
    pre = cli.tok('FRESH %s %s ' % (tag, os.urandom(4).hex()))
    base = cli.tok('The archive reviewer listed the items and noted the outcome in the ledger. ')
    ids = list(pre)
    while len(ids) < L:
        ids += base
    return ids[:L]


def _med(xs):
    xs = sorted(x for x in xs if x is not None)
    return xs[len(xs) // 2] if xs else float('nan')


def _fstat(d):
    if not d:
        return float('nan'), float('nan'), float('nan')
    return _pct(d, 0.5), _pct(d, 0.9), max(d)


def _plp_top(rec, ids):
    """每个 prompt 位置 top-1 词元（取该位置候选里 logprob 最大者；候选只有实际词元时 = 实际词元）。"""
    out = {}
    plp = rec.get('plp') or []
    off = len(ids) - len(plp)
    for i, e in enumerate(plp):
        if not e:
            continue
        try:
            t = max(e.items(), key=lambda kv: float(kv[1]['logprob']))[0]
            out[off + i] = int(t)
        except (KeyError, TypeError, ValueError):
            continue
    return out


def _fresh_t(cli, a):
    lens = [int(x) for x in a.tlens.split(',') if x.strip()]
    for L in lens:
        got = {0: [], 1: []}
        for rep in range(max(1, a.treps)):
            for v in (0, 1):
                ids = _fresh_ids(cli, L, 'T%d_r%d' % (L, rep))
                r = cli.complete('fresh_T_%d_%s_%d' % (L, 'on' if v else 'off', rep), ids, 1,
                                 xargs={'r8_fdec': v}, stream=True)
                got[v].append(r.get('ttft'))
                print('[s1]   FRESH T len=%d var=%s rep=%d prompt=%d ttft=%.3f' % (
                    L, 'on' if v else 'off', rep, len(ids), r.get('ttft') if r.get('ttft') is not None else -1), flush=True)
        om, nm = _med(got[0]), _med(got[1])
        drop = 100.0 * (1.0 - nm / om) if om and om == om and nm == nm else float('nan')
        print('[s1]   FRESH TSUM len=%d off_med=%.3f on_med=%.3f drop=%.1f%%' % (L, om, nm, drop), flush=True)


def _fresh_l(cli, a):
    for L in [int(x) for x in a.llens.split(',') if x.strip()]:
        for qi in range(2):
            ids = _fresh_ids(cli, L, 'L%d_%d' % (L, qi))
            recs = {}
            for i, v in enumerate((0, 1, 0, 1)):            # off,on,off,on
                recs[(v, i // 2)] = cli.complete('fresh_L_%d_%d_%s_%d' % (L, qi, 'on' if v else 'off', i // 2),
                                                 ids, 1, plp=True, xargs={'r8_fdec': v, 'r8_park': 0})
            M = {k: plp_map(r, ids) for k, r in recs.items()}
            T = {k: _plp_top(r, ids) for k, r in recs.items()}
            pos = [p for p in M[(0, 0)] if all(p in m for m in M.values())]

            def dif(a1, a2):
                return [abs(M[a1][p] - M[a2][p]) for p in pos]
            no = dif((0, 0), (0, 1))
            nn = dif((1, 0), (1, 1))
            df = dif((0, 0), (1, 0)) + dif((0, 1), (1, 1))
            same = top = 0
            for a1, a2 in (((0, 0), (1, 0)), ((0, 1), (1, 1))):
                for p in pos:
                    top += 1
                    if T[a1].get(p) == T[a2].get(p):
                        same += 1
            n50, n90, _ = _fstat(no)
            o50, o90, _ = _fstat(nn)
            d50, d90, dmx = _fstat(df)
            print('[s1]   FRESH LP len=%d id=%d noise_off p50=%.2e p90=%.2e noise_on p50=%.2e p90=%.2e '
                  'diff p50=%.2e p90=%.2e max=%.2e top1=%.4f' % (
                      L, qi, n50, n90, o50, o90, d50, d90, dmx, same / top if top else 0.0), flush=True)


def _fresh_r(cli, a):
    """已上线的续算解码路径（dec4k，r8_pfdec=1）对旧路径（old，r8_pfdec=0）各 2 次，同一个度量。"""
    tag = 'fref%d_%d_%s' % (a.ctx, a.rows or 400, os.urandom(2).hex())
    order = ('old', 'dec4k', 'old', 'dec4k')
    msgs, ids1, r1 = turn1(cli, a.ctx, 11, tag, a.t1_max, {'r8_force_b': 1})
    gen = list(r1.get('gen_ids') or [])
    ids2 = exact_rows(cli, ids1, gen, a.rows or 400)
    K = len(ids1)
    recs = []
    for i, v in enumerate(order):
        if i:
            rr = cli.complete('%s_T1r%d' % (tag, i), ids1, a.t1_max, xargs={'r8_force_b': 1})
            g2 = list(rr.get('gen_ids') or [])
            print('[s1]   FRESH REFINFO T1 重跑 %d 首 token 相同 %s' % (i, g2[:1] == gen[:1]), flush=True)
        r2 = cli.complete('%s_T2_%s_%d' % (tag, v, i), ids2, 8, xargs=dict(VARS[v], r8_resume=1), plp=True)
        print('[s1]   FRESH REFINFO %s #%d hit=%s（要 B n=%d）' % (tag, i, r2['hit'], K), flush=True)
        recs.append((v, r2))
    maps = [(v, plp_map(r, ids2)) for v, r in recs]
    pos = [p for p in range(K + 1, len(ids2)) if all(p in m for _, m in maps)]
    if not pos:
        print('[s1]   FRESH REF diff p50=nan p90=nan noise p50=nan p90=nan', flush=True)
        return
    idx = range(len(maps))

    def pooled(sel):
        return sorted(abs(maps[i][1][p] - maps[j][1][p]) for i, j in sel for p in pos)
    noise = pooled([(i, j) for i in idx for j in idx if i < j and maps[i][0] == maps[j][0]])
    diff = pooled([(i, j) for i in idx for j in idx if maps[i][0] != maps[j][0]])
    n50, n90, _ = _fstat(noise)
    d50, d90, _ = _fstat(diff)
    print('[s1]   FRESH REF diff p50=%.2e p90=%.2e noise p50=%.2e p90=%.2e' % (d50, d90, n50, n90), flush=True)


def _fresh_q(cli, a):
    path = a.qfile or os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'r11', 'c2_questions.json')
    qs = json.load(open(path, encoding='utf-8'))
    if a.qmax:
        qs = qs[:a.qmax]
    for q in qs:
        q['re'] = q.get('re') or ('\\b%s\\b' % re.escape(q['ans']))
    FILLQ = ('Background note: the committee met on a quiet morning and reviewed the usual matters '
             'before turning to the question below. ')
    co = cn = same = 0
    for q in qs:
        ctx = (FILLQ * int(q.get('fill', 4))) + '\n\n' + q['ask']
        ids = cli.chat_ids([{'role': 'system', 'content': 'Answer the question directly with no explanation.'},
                            {'role': 'user', 'content': ctx}], think=False)
        ans = {}
        for v in (0, 1):
            r = cli.complete('fresh_Q_%s_%s' % (q['id'], 'on' if v else 'off'), ids, 64,
                             xargs={'r8_fdec': v, 'r8_park': 0})
            text = r.get('text') or ''
            m = re.search(q['re'], text, re.I)
            ans[v] = (m.group(1).strip().lower() if (m and m.groups()) else (m.group(0).strip().lower() if m else None))
            print('[s1]   FRESH QINFO %s %s prompt=%d ans=%r text=%r' % (
                q['id'], 'on' if v else 'off', len(ids), ans[v], text[:80]), flush=True)
        co += int(ans[0] == q['ans'].strip().lower())
        cn += int(ans[1] == q['ans'].strip().lower())
        same += int(ans[0] == ans[1])
    print('[s1]   FRESH Q off=%d/%d on=%d/%d 同答=%d/%d' % (co, len(qs), cn, len(qs), same, len(qs)), flush=True)


def do_fresh(cli, a):
    """C2 第一步四项（T 首字、L logprob、R 参考、Q 答题）；--fresh-items 选子集，冒烟窗口用。"""
    items = [x.strip() for x in a.fresh_items.split(',') if x.strip()]
    if 'T' in items:
        _fresh_t(cli, a)
    if 'L' in items:
        _fresh_l(cli, a)
    if 'R' in items:
        _fresh_r(cli, a)
    if 'Q' in items:
        _fresh_q(cli, a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=('case', 'needle', 'speed', 'between', 'probe', 'lmtail', 'matrix', 'pp', 'cold1',
                                     'acase', 'snapcost', 'shape', 'evict', 'stepbench', 'rtab', 'rtbit', 'fresh',
                                     'multi', 'shared', 'evictc3', 'vram', 'firstcost', 'c3pool', 'fill'))
    ap.add_argument('--base', default='http://127.0.0.1:18982')
    ap.add_argument('--model', default='Qwen3.8-Flash-Next')
    ap.add_argument('--log', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--ctx', type=int, default=8192)
    ap.add_argument('--ctx-list', default='8192,32768,100000')
    ap.add_argument('--suffix', type=int, default=30)
    ap.add_argument('--variant', default='B', choices=('A', 'B'))
    ap.add_argument('--t1-max', type=int, default=64)
    ap.add_argument('--force-b', action='store_true')
    ap.add_argument('--lens', default='12450,12350,12300,12288,12200')
    ap.add_argument('--step-cap', type=int, default=0)
    ap.add_argument('--rows', type=int, default=0, help='case：续算段正好这么多行（0 = 旧构造）')
    ap.add_argument('--rxargs', default='', help='case：续算与切块冷算都带的额外 vllm_xargs（JSON）')
    ap.add_argument('--vtag', default='')
    ap.add_argument('--rvar', default='', help='case：按变体名取 rxargs（见 VARS）')
    ap.add_argument('--refvar', default='', help='case：再跑一个该变体的同切块冷算，要求逐位相同（GATE-REF）')
    ap.add_argument('--rows-list', default='30,200,600,2000')
    ap.add_argument('--variants', default='dec,old')
    ap.add_argument('--cold', type=int, default=1)
    ap.add_argument('--reps', type=int, default=3)
    ap.add_argument('--kind', default='text')
    ap.add_argument('--turn', type=int, default=0, help='shape：1 = T1 带 r8_ckpt=1（turn）、2 = r8_ckpt=0（end）、0 = 服务默认（auto）')
    ap.add_argument('--snap', type=int, default=-1, help='needle：每轮带 r8_snap（-1 = 不带）')
    ap.add_argument('--modes', default='on,off', help='stepbench：on / off（r8_hookoff=1）/ snap / nosnap，逗号分隔')
    ap.add_argument('--order', default='oldx,rt,oldx,rt,oldx,rt', help='rtab：续算变体的交错顺序')
    ap.add_argument('--bitorder', default='oldx,rt,oldx,rt', help='rtbit：冷算切块变体的交错顺序（R11 B1）')
    ap.add_argument('--snapv', type=int, default=1, help='acase：T1 的 r8_snap（1 = 每步快照，2 = 条件快照）')
    ap.add_argument('--diag', type=int, default=0, help='acase：1 = 追加同位置冷算诊断请求（r8_diag_at=nA，SNAP-DIAG 指纹）')
    ap.add_argument('--skip', type=int, default=32, help='每步墙钟：丢掉前多少个解码步')
    ap.add_argument('--fresh-items', default='T,L,R,Q', help='fresh：要跑的子项（T,L,R,Q 逗号分隔）')
    ap.add_argument('--tlens', default='100,200,400,640,1000,1500', help='fresh T：提示词长度')
    ap.add_argument('--treps', type=int, default=3, help='fresh T：每个长度 on/off 各几次')
    ap.add_argument('--llens', default='200,400,640', help='fresh L：提示词长度')
    ap.add_argument('--qfile', default='', help='fresh Q：题目 JSON（默认 ../r11/c2_questions.json）')
    ap.add_argument('--qmax', type=int, default=0, help='fresh Q：只跑前 N 题（0 = 全部）')
    ap.add_argument('--filltext', default='/opt/vstra/r4/ov/fnx_experts.py.bak-20261129-2046')
    ap.add_argument('--sessions', type=int, default=3, help='C3 multi/shared：会话段数（multi 默认 3，shared 默认 3）')
    ap.add_argument('--rounds', type=int, default=2, help='C3 multi：每段续聊轮数')
    ap.add_argument('--stream', type=int, default=0,
                    help='multi：1 = 续聊轮走流式（有 ttft，不带 prompt_logprobs，不判生成）；NVMe 五段用例用')
    ap.add_argument('--fills', type=int, default=3, help='C3 evictc3：用来挤爆主机预算的 32K 会话数')
    ap.add_argument('--scfg', default='on', choices=('on', 'off'), help='C3 firstcost：本容器共享锚点开/关（off = SHARED_SLOTS=0）')
    ap.add_argument('--diagc1', type=int, default=0,
                    help='C3 排查：shape 的 resend/tailswap 追加 pfdec0 续算，逐位置差写 <out>/diagc1.json')
    a = ap.parse_args()
    cli = Cli(a)
    if a.what in ('case', 'matrix', 'rtab', 'rtbit'):
        load_fill(cli, a.filltext)
    {'case': do_case, 'needle': do_needle, 'speed': do_speed, 'between': do_between, 'probe': do_probe, 'lmtail': do_lmtail,
     'matrix': do_matrix, 'pp': do_pp, 'cold1': do_cold1, 'acase': do_acase, 'snapcost': do_snapcost,
     'shape': do_shape, 'evict': do_evict, 'stepbench': do_stepbench, 'rtab': do_rtab, 'rtbit': do_rtbit,
     'fresh': do_fresh, 'multi': do_multi, 'shared': do_shared, 'evictc3': do_evictc3, 'vram': do_vram,
     'firstcost': do_firstcost, 'c3pool': do_c3pool, 'fill': do_fill}[a.what](cli, a)
    return 0


if __name__ == '__main__':
    sys.exit(main())
