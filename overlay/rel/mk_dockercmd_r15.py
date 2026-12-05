#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""mk_dockercmd_r15 —— 从 v2.3np 的 docker 命令生成 R15 命令（实施计划 I3），并逐项列出差异。

改动（全部写死在下面，生成时逐条核对命中）：
  1. 删掉由计划决定的 env：PAITON_FN_FNX_HOT_GIB、PAITON_FN_R4_COLD_CPUS、PAITON_FN_R4_OTHER_CPUS、
     PAITON_FN_R4_COLD_THREADS（显式设了就是覆盖项，窗口不设）；
  2. 加 `--ulimit memlock=-1:-1`（H2）；
  3. 挂 R15 目录（/r15：vstra_*.py）与 zzzzzz_vstra.pth（排在 r8 的 .pth 之前）；
  4. 覆盖层 fnx_experts.py 换成 R15 产物；r8 目录换成 R15 的 r8；
  5. 加 env：PAITON_FN_VSTRA_PLAN、PAITON_FN_BUDGET_FEATURES、PAITON_FN_GUARD、
     PAITON_FN_BUDGET_WEIGHTS_DIR、PAITON_FN_BUDGET_CALIB（+ 可选 FPRINT）；
  6. 入口：`exec python3 -m vllm…` → `exec python3 /r15/vstra_plan.py --write … --exec -- python3 -m vllm…`
     （计划改写 --max-model-len、--kv-cache-memory-bytes，识图关时补 --language-model-only）；
  7. 窗 8 V：`--serve-arg` 可多次，逐个 token 追加到入口 vLLM 命令行末尾，并在 diff 里记
     `+ serve-arg …`。一个参数一个 token，例如：
       --serve-arg --mm-encoder-attn-backend --serve-arg triton_attn
       --serve-arg --limit-mm-per-prompt --serve-arg '{"image":2}'
     （最后的 shell 引号由本脚本 shlex.quote 补，JSON 的引号会保留）。
用法：
  mk_dockercmd_r15.py --base base/v23np-dockercmd.txt --name NAME --port P --r15 /var/lib/vstra/r15/rel \
      --ov /var/lib/vstra/r15/rel/ov/fnx_experts.py --r8 /var/lib/vstra/r15/rel/r8 [--features c3] [--guard log] \
      [--env K=V ...] [--volume SRC:DST:ro ...] [--serve-arg TOKEN ...] --out cmd.txt
"""
import argparse
import re
import shlex
import sys

DROP_ENV = ('PAITON_FN_FNX_HOT_GIB', 'PAITON_FN_R4_COLD_CPUS', 'PAITON_FN_R4_OTHER_CPUS',
            'PAITON_FN_R4_COLD_THREADS')
OV_DST = '/usr/local/lib/python3.12/dist-packages/paiton_vllm_plugin/flashnext/fnx_experts.py'
PTH_DST = '/usr/local/lib/python3.12/dist-packages/zzzzzz_vstra.pth'
EXEC_OLD = 'exec python3 -m vllm.entrypoints.openai.api_server '
EXEC_NEW = ('exec python3 /r15/vstra_plan.py --write /dev/shm/vstra_plan.json --exec -- '
            'python3 -m vllm.entrypoints.openai.api_server ')


def build(base, name, port, r15, ov, r8, features, guard, extra, plan_dir='/r15', volumes=(),
          serve_args=()):
    toks = shlex.split(base.strip())
    diff = []
    out = []
    served = False
    i = 0
    seen_drop = set()
    while i < len(toks):
        t = toks[i]
        if t == '-e' and i + 1 < len(toks):
            k = toks[i + 1].split('=', 1)[0]
            if k in DROP_ENV:
                diff.append('- env %s' % toks[i + 1])
                seen_drop.add(k)
                i += 2
                continue
        if t == '-v' and i + 1 < len(toks):
            src, _, rest = toks[i + 1].partition(':')
            if rest.startswith(OV_DST):
                new = '%s:%s' % (ov, rest)
                diff.append('~ mount 覆盖层 %s → %s' % (src, ov))
                out += ['-v', new]
                i += 2
                continue
            if rest == '/r8:ro':
                diff.append('~ mount r8 %s → %s' % (src, r8))
                out += ['-v', '%s:/r8:ro' % r8]
                i += 2
                continue
        if t == '--name' and i + 1 < len(toks):
            if toks[i + 1] != name:
                diff.append('~ name %s → %s' % (toks[i + 1], name))
            out += ['--name', name]
            i += 2
            continue
        if t == '--restart' and i + 1 < len(toks):
            out += [t, toks[i + 1]]
            i += 2
            continue
        if t == '-c' and i + 1 < len(toks) and EXEC_OLD in toks[i + 1]:
            sh = toks[i + 1]
            if sh.count(EXEC_OLD) != 1:
                raise SystemExit('入口 exec 命中 %d 次' % sh.count(EXEC_OLD))
            sh = sh.replace(EXEC_OLD, EXEC_NEW)
            sh2 = re.sub(r'--port \d+', '--port %d' % port, sh)
            if sh2 != sh:
                diff.append('~ --port → %d' % port)
            sh = re.sub(r"--served-model-name \S+", '--served-model-name %d-Q3.8-Flash-N-vStra820RR' % port, sh2) \
                if port != 8080 else sh2
            if serve_args:
                # 一个 --serve-arg = 一个 shell token；追加在入口 vLLM 命令末尾。
                sh = sh.rstrip() + ' ' + ' '.join(shlex.quote(x) for x in serve_args)
                for x in serve_args:
                    diff.append('+ serve-arg %s' % x)
                served = True
            diff.append('~ 入口：先跑 vstra_plan 再 exec vLLM（计划改写 --max-model-len / --kv-cache-memory-bytes）')
            out += ['-c', sh]
            i += 2
            continue
        if t == '--entrypoint':
            ins = ['--ulimit', 'memlock=-1:-1',
                   '-v', '%s:/r15:ro' % r15,
                   '-v', '%s/zzzzzz_vstra.pth:%s:ro' % (r15, PTH_DST),
                   '-e', 'PAITON_FN_VSTRA_DIR=/r15',
                   '-e', 'PAITON_FN_VSTRA_PLAN=/dev/shm/vstra_plan.json',
                   '-e', 'PAITON_FN_BUDGET_FEATURES=%s' % features,
                   '-e', 'PAITON_FN_GUARD=%s' % guard,
                   '-e', 'PAITON_FN_BUDGET_WEIGHTS_DIR=/models/view',
                   '-e', 'PAITON_FN_BUDGET_CALIB=/cache/vstra_calib.json']
            for kv in extra:
                ins += ['-e', kv]
            for vol in volumes:                       # R15 窗 7：Xd 挂宿主 NVMe 目录（如 /var/lib/vstra/parkdisk:/parkdisk）
                ins += ['-v', vol]
                diff.append('+ mount %s' % vol)
            diff.append('+ --ulimit memlock=-1:-1')
            diff.append('+ mount %s:/r15:ro 与 zzzzzz_vstra.pth' % r15)
            for j in range(0, len(ins), 2):
                if ins[j] == '-e':
                    diff.append('+ env %s' % ins[j + 1])
            out += ins
        out.append(t)
        i += 1
    miss = [k for k in DROP_ENV if k not in seen_drop]
    if miss:
        diff.append('（底版没有 %s，不需要删）' % ','.join(miss))
    for k in ('-c', '--ulimit'):
        if k not in out:
            raise SystemExit('生成失败：缺 %s' % k)
    if serve_args and not served:
        raise SystemExit('生成失败：给了 --serve-arg 但没找到入口 -c')
    if not any(x.startswith('%s:/r15' % r15) for x in out):
        raise SystemExit('生成失败：没挂 /r15')
    if '-p' in out:
        raise SystemExit('底版用 --network host，不应有 -p')
    return ' '.join(shlex.quote(x) for x in out), diff


def main():
    # `--serve-arg --mm-encoder-attn-backend`：argparse 会把以 -- 开头的值当选项，
    # 这里先把成对形式改写成 `--serve-arg=值`（值本身仍是一个 token）。
    argv = []
    _i = 1
    while _i < len(sys.argv):
        if sys.argv[_i] == '--serve-arg' and _i + 1 < len(sys.argv):
            argv.append('--serve-arg=' + sys.argv[_i + 1])
            _i += 2
            continue
        argv.append(sys.argv[_i])
        _i += 1
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--port', type=int, required=True)
    ap.add_argument('--r15', required=True)
    ap.add_argument('--ov', required=True)
    ap.add_argument('--r8', required=True)
    ap.add_argument('--features', default='')
    ap.add_argument('--guard', default='log')
    ap.add_argument('--env', action='append', default=[])
    ap.add_argument('--volume', action='append', default=[])
    ap.add_argument('--serve-arg', action='append', default=[],
                    help='逐个 token 追加到入口 vLLM 命令行末尾（可多次）')
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    base = open(a.base).read()
    cmd, diff = build(base, a.name, a.port, a.r15, a.ov, a.r8, a.features, a.guard, a.env,
                      volumes=a.volume, serve_args=a.serve_arg)
    with open(a.out, 'w') as f:
        f.write(cmd + '\n')
    with open(a.out + '.diff', 'w') as f:
        f.write('\n'.join(diff) + '\n')
    print('\n'.join(diff))
    return 0


if __name__ == '__main__':
    sys.exit(main())
