#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""vstra_preflight —— 启动前自检（0.8.7 通用化 P1/P3/P4；主计划 §10）。由 vstra_plan.main 在出计划前调用。

做四件事（纯标准库；所有输入可注入，便于单测 / 仿真）：
  1. settle_mem：上一个容器刚退出时内存还没还完，MemAvailable 一瞬间偏低 → 规划器会少给可选功能（12-07 22:24
     A0=57.19、C3 只分到 2.5 GiB/1 段）。这里等 MemAvailable 稳定（5 s 内变化 < 0.25 GiB），最多等
     PAITON_FN_BUDGET_SETTLE_S 秒（默认 90；0 = 不等），打 `VSTRA SETTLE …`。
  2. auto_fingerprint：没设 PAITON_FN_BUDGET_FPRINT 时按"代码 + 配置 + 硬件"自动生成，校准文件
     （PAITON_FN_BUDGET_CALIB，预热后 VSTRA MEASURE 写）才会被写、被读（以前生产没设 → 从没生效）。
  3. preflight：CPU 指令集、NUMA 节点与各节点内存、总内存、核数、显卡型号与显存、ROCm/驱动版本、模型文件、
     NVMe 停车目录、mlock。每项一行 `VSTRA PREFLIGHT <项> OK|WARN|FAIL|INFO <说明>[；修法：…]`。
     任何 FAIL → 返回拒绝原因（中文），调用方打 `!!! VSTRA REFUSE` 并以退出码 3 结束——在任何引擎进程起来之前。
  4. 按 CPUID 选冷专家内核库（libgcpu）：PAITON_FN_HOSTLIB_DIR 下 libgcpu.avx512.so（-march=cascadelake，与线上 r621
     同一编法） / libgcpu.avx2.so（-march=x86-64-v3）；PAITON_FN_HOSTLIB_ISA=auto|avx512|avx2 可强制。
     选中的路径写进 exec 环境的 GCPU_LIB，打 `VSTRA ITEM cpu isa=… lib=…`。两版都跑不了 → 拒绝启动。
用法（命令行，部署/排查用）：
  python3 vstra_preflight.py                     # 只跑自检，打印各项（不等内存、不出计划）
  python3 vstra_preflight.py --verify-models DIR # 按 DIR/SHA256SUMS 全量校验模型哈希（多线程），结果记到
                                                 # PAITON_FN_PREFLIGHT_STATE（默认 /cache/vstra_fp/models_verified.json）
"""
import hashlib
import json
import os
import sys
import time

GiB = 2 ** 30

# 指令集要求（/proc/cpuinfo 的 flags 名）。x86-64-v3 = AVX2 版；cascadelake = AVX-512 版（g++ -march=cascadelake
# 会用到的扩展里，代码与自动向量化实际依赖的那些）。
ISA_V3 = ('avx', 'avx2', 'bmi1', 'bmi2', 'f16c', 'fma', 'abm', 'movbe', 'xsave',
          'cx16', 'lahf_lm', 'popcnt', 'sse4_1', 'sse4_2', 'ssse3')
ISA_AVX512 = ISA_V3 + ('avx512f', 'avx512cd', 'avx512bw', 'avx512dq', 'avx512vl', 'avx512_vnni')
LIBS = {'avx512': 'libgcpu.avx512.so', 'avx2': 'libgcpu.avx2.so'}
NEED = {'avx512': ISA_AVX512, 'avx2': ISA_V3}

R9700 = (0x1002, 0x7551)
MIN_CORES = 8               # 冷专家线程 + 其它线程的最低核数（再少规划器仍能跑，但冷路径会很慢 → WARN）
MIN_MEM = 60 * GiB          # 与 vstra_plan 的硬下限一致（框架最低 64 GB）


# ---------------------------------------------------------------- 1. 等内存稳定
def _mem_available(root='/'):
    try:
        with open(os.path.join(root, 'proc/meminfo')) as f:
            for ln in f:
                if ln.startswith('MemAvailable:'):
                    return int(ln.split()[1]) * 1024
    except OSError:
        pass
    return None


def settle_mem(env, read=None, sleep=time.sleep, now=time.monotonic, log=print):
    """等 MemAvailable 稳定。返回 {'waited', 'first', 'last', 'stable'}。read() → 字节或 None。"""
    read = read or _mem_available
    try:
        max_s = float(env.get('PAITON_FN_BUDGET_SETTLE_S', '90'))
    except ValueError:
        max_s = 90.0
    win, tol = 5.0, 0.25 * GiB
    t0 = now()
    first = read()
    if max_s <= 0 or first is None:
        return {'waited': 0.0, 'first': first, 'last': first, 'stable': first is not None}
    hist = [(t0, first)]
    while True:
        sleep(1.0)
        t, a = now(), read()
        if a is None:
            break
        hist.append((t, a))
        old = [x for x in hist if x[0] <= t - win]
        if old and abs(a - old[-1][1]) < tol:
            res = {'waited': t - t0, 'first': first, 'last': a, 'stable': True}
            break
        if t - t0 >= max_s:
            res = {'waited': t - t0, 'first': first, 'last': a, 'stable': False}
            break
    else:                                                    # pragma: no cover
        res = None
    if a is None:
        res = {'waited': now() - t0, 'first': first, 'last': hist[-1][1], 'stable': False}
    rise = (res['last'] - res['first']) / GiB
    log('VSTRA SETTLE first=%.2f last=%.2f rise=%+.2f waited=%.0f stable=%d %s'
        % (res['first'] / GiB, res['last'] / GiB, rise, res['waited'], 1 if res['stable'] else 0,
           '可用内存已稳定（5 s 内变化 < 0.25 GiB） / MemAvailable is stable (changed < 0.25 GiB in 5 s)' if res['stable'] else
           '!!! %.0f s 内可用内存没稳定，按最后读数规划（PAITON_FN_BUDGET_SETTLE_S 可调） / MemAvailable did not settle '
           'within %.0f s; planning with the last reading (tune PAITON_FN_BUDGET_SETTLE_S)' % (max_s, max_s)))
    return res


# ---------------------------------------------------------------- 2. 自动指纹
def auto_fingerprint(probe, env, root='/'):
    """代码（/r15/MD5SUMS 等）+ 关键配置 + 硬件 → 16 位哈希。同一套代码配置在同一台机器上恒定；换任何一样就变。"""
    code = ''
    for d in (env.get('PAITON_FN_VSTRA_DIR') or '/r15',):
        try:
            with open(os.path.join(root, d.lstrip('/'), 'MD5SUMS'), 'rb') as f:
                code = hashlib.sha256(f.read()).hexdigest()[:16]
        except OSError:
            code = 'nocode'
    keys = sorted(k for k in env if k.startswith(('PAITON_FN_BUDGET_FEATURES', 'PAITON_FN_ABL', 'PAITON_FN_R8_DISK',
                                                   'PAITON_FN_VISION', 'PAITON_FN_HC_FUSE', 'PAITON_FN_R4_DROP',
                                                   'PAITON_FN_FNX_HOT', 'GCPU_LIB', 'PAITON_FN_HOSTLIB')))
    gpu = probe.get('gpu') or {}
    cpu = probe.get('cpu') or {}
    src = {'code': code, 'env': {k: env[k] for k in keys},
           'mem_total_gib': round((probe.get('mem_total') or 0) / GiB),
           'nodes': sorted((probe.get('nodes') or {}).keys()),
           'cpu': cpu.get('model', ''), 'ncpu': len(probe.get('cpus_allowed') or []),
           'gpu': [gpu.get('vendor'), gpu.get('device'), gpu.get('vram_total')]}
    return 'auto-' + hashlib.sha256(json.dumps(src, sort_keys=True).encode()).hexdigest()[:16]


# ---------------------------------------------------------------- 3/4. 自检 + 选库
def cpu_info(root='/'):
    flags, model = [], ''
    try:
        with open(os.path.join(root, 'proc/cpuinfo')) as f:
            for ln in f:
                if ln.startswith('flags') and not flags:
                    flags = ln.split(':', 1)[1].split()
                elif ln.startswith('model name') and not model:
                    model = ln.split(':', 1)[1].strip()
                if flags and model:
                    break
    except OSError:
        pass
    return {'flags': flags, 'model': model}


def pick_isa(cpu, env, libdir, exists=os.path.exists):
    """→ (isa, lib路径或None, 错误中文或None, 说明)。libdir 为空 = 老部署（只有 GCPU_LIB 一份 cascadelake 库）。"""
    flags = set(cpu.get('flags') or [])
    have = {k: [x for x in NEED[k] if x not in flags] for k in NEED}
    want = (env.get('PAITON_FN_HOSTLIB_ISA') or 'auto').strip().lower()
    if not libdir:
        lib = env.get('GCPU_LIB', '')
        if have['avx512']:
            m = ' '.join(have['avx512'])
            return None, None, ('CPU 缺 AVX-512 指令（%s），而当前冷专家内核 %s 是按 -march=cascadelake 编的，运行中会崩溃'
                                ' / CPU lacks AVX-512 (%s) but the cold-expert kernel %s is built for -march=cascadelake and would crash'
                                % (m, lib or '(GCPU_LIB unset)', m, lib or '(GCPU_LIB unset)')), ''
        return 'avx512', lib or None, None, '老部署，只有一份 cascadelake 库 / legacy deployment, single cascadelake library'
    order = ['avx512', 'avx2'] if want == 'auto' else [want]
    if want not in ('auto', 'avx512', 'avx2'):
        return None, None, ('PAITON_FN_HOSTLIB_ISA=%s 不认识（只能 auto / avx512 / avx2） / unknown value (use auto, avx512 or avx2)'
                            % want), ''
    why = []
    for k in order:
        path = os.path.join(libdir, LIBS[k])
        if have[k]:
            why.append('%s 版需要的指令 CPU 没有：%s / CPU lacks instructions required by the %s build: %s'
                       % (k, ' '.join(have[k]), k, ' '.join(have[k])))
            continue
        if not exists(path):
            why.append('%s 版库文件不存在：%s / %s library not found: %s' % (k, path, k, path))
            continue
        return k, path, None, ('强制 / forced (PAITON_FN_HOSTLIB_ISA=%s)' % want) if want != 'auto' else '自动（CPUID） / auto (CPUID)'
    return None, None, '；'.join(why), ''


def _sha_list(path):
    out = []
    try:
        with open(path) as f:
            for ln in f:
                p = ln.strip().split(None, 1)
                if len(p) == 2:
                    out.append((p[0], p[1].lstrip('*').lstrip('./') if p[1].startswith('./') else p[1].lstrip('*')))
    except OSError:
        return None
    return out


def model_check(dirs, env, state_path):
    """模型目录：config.json 在；有 SHA256SUMS 的逐个核文件存在（ple-e4m3 分片若由 PAITON_FN_PLE_FILE_DIR 提供则不算缺）；
    全量哈希太慢（40+ GB）不在启动时做：读上次 --verify-models 的结果，文件大小/修改时间没变才认。
    返回 ([(项, 级别, 中文, 英文, 修法中文, 修法英文)], [失败中文])。"""
    lines, fail = [], []
    try:
        with open(state_path) as f:
            st = json.load(f)
    except (OSError, ValueError):
        st = {}
    ple_dir = (env.get('PAITON_FN_PLE_FILE_DIR') or '').strip()
    ple_ok = bool(ple_dir) and os.path.isdir(ple_dir) and bool(os.listdir(ple_dir))
    for d in dirs:
        if not os.path.isdir(d):
            fail.append('模型目录 %s 不存在 / model dir %s missing' % (d, d))
            lines.append(('model', 'FAIL', '%s 不存在' % d, '%s does not exist' % d,
                          '检查 compose 的模型挂载', 'check the model volume mounts in docker-compose'))
            continue
        if not os.path.exists(os.path.join(d, 'config.json')):
            fail.append('%s 缺 config.json / %s has no config.json' % (d, d))
            lines.append(('model', 'FAIL', '%s 缺 config.json' % d, '%s has no config.json' % d,
                          '模型下载不完整，重新拷贝', 'model copy is incomplete, copy it again'))
            continue
        lst = _sha_list(os.path.join(d, 'SHA256SUMS'))
        if lst is None:
            lines.append(('model', 'OK', '%s：config.json 在（无 SHA256SUMS，只核这一项）' % d,
                          '%s: config.json present (no SHA256SUMS, nothing else checked)' % d, '', ''))
            continue
        miss, miss_ple, size, sig = [], 0, 0, []
        for _h, rel in lst:
            p = os.path.join(d, rel)
            try:
                s = os.stat(p)
                size += s.st_size
                sig.append([rel, s.st_size, int(s.st_mtime)])
            except OSError:
                if 'ple-e4m3/' in rel and ple_ok:
                    miss_ple += 1
                else:
                    miss.append(rel)
        if miss:
            ex = ', '.join(miss[:3])
            fail.append('%s 缺 %d 个文件（如 %s） / %s is missing %d files (e.g. %s)' % (d, len(miss), ex, d, len(miss), ex))
            lines.append(('model', 'FAIL', '%s：SHA256SUMS 列了 %d 个，缺 %d 个（%s…）' % (d, len(lst), len(miss), ex),
                          '%s: SHA256SUMS lists %d files, %d missing (%s...)' % (d, len(lst), len(miss), ex),
                          '把缺的文件拷全，再运行 vstra_preflight.py --verify-models %s' % d,
                          'copy the missing files, then run vstra_preflight.py --verify-models %s' % d))
            continue
        key = hashlib.sha256(json.dumps(sorted(sig)).encode()).hexdigest()[:16]
        rec = st.get(os.path.realpath(d)) or {}
        when = time.strftime('%Y-%m-%d %H:%M', time.localtime(rec.get('time', 0)))
        if rec.get('sig') == key and rec.get('ok'):
            lv, hz, he, fz, fe = 'OK', '全量哈希 %s 校验通过，之后大小/修改时间未变' % when, \
                'full sha256 verified %s, sizes/mtimes unchanged since' % when, '', ''
        elif rec.get('sig') == key:
            bad = ', '.join(rec.get('bad', [])[:3])
            fail.append('%s 上次全量哈希校验有不符（%s） / %s failed the last sha256 check (%s)' % (d, bad, d, bad))
            lv, hz, he = 'FAIL', '上次全量哈希校验不符（%s）' % bad, 'last full sha256 check failed (%s)' % bad
            fz, fe = '重新下载不符的文件', 'download the mismatching files again'
        else:
            lv, hz, he = 'WARN', '没做过全量哈希校验（或文件变了）', 'no full sha256 check on record (or files changed)'
            fz = 'python3 vstra_preflight.py --verify-models %s（约几分钟）' % d
            fe = 'run python3 vstra_preflight.py --verify-models %s (a few minutes)' % d
        pz = '；ple-e4m3 %d 个由 %s 提供' % (miss_ple, ple_dir) if miss_ple else ''
        pe = '; %d ple-e4m3 shards provided by %s' % (miss_ple, ple_dir) if miss_ple else ''
        lines.append(('model', lv, '%s：%d 个文件齐全（%.1f GiB%s）；%s' % (d, len(lst) - miss_ple, size / GiB, pz, hz),
                      '%s: all %d files present (%.1f GiB%s); %s' % (d, len(lst) - miss_ple, size / GiB, pe, he), fz, fe))
    return lines, fail


def verify_models(d, state_path, threads=8):
    """全量 sha256（多线程），结果写 state_path。命令行 --verify-models 用。"""
    from concurrent.futures import ThreadPoolExecutor
    lst = _sha_list(os.path.join(d, 'SHA256SUMS')) or []

    def one(item):
        h, rel = item
        p = os.path.join(d, rel)
        if not os.path.exists(p):
            return rel, None
        x = hashlib.sha256()
        with open(p, 'rb') as f:
            for b in iter(lambda: f.read(8 << 20), b''):
                x.update(b)
        return rel, x.hexdigest() == h
    t0 = time.time()
    with ThreadPoolExecutor(threads) as ex:
        res = list(ex.map(one, lst))
    bad = [r for r, ok in res if ok is False]
    absent = [r for r, ok in res if ok is None]
    sig = []
    for _h, rel in lst:
        try:
            s = os.stat(os.path.join(d, rel))
            sig.append([rel, s.st_size, int(s.st_mtime)])
        except OSError:
            pass
    key = hashlib.sha256(json.dumps(sorted(sig)).encode()).hexdigest()[:16]
    try:
        with open(state_path) as f:
            st = json.load(f)
    except (OSError, ValueError):
        st = {}
    st[os.path.realpath(d)] = {'sig': key, 'ok': not bad, 'bad': bad, 'absent': absent, 'time': time.time()}
    os.makedirs(os.path.dirname(state_path) or '.', exist_ok=True)
    with open(state_path + '.tmp', 'w') as f:
        json.dump(st, f, ensure_ascii=False, indent=1)
    os.replace(state_path + '.tmp', state_path)
    print('VERIFY dir=%s files=%d bad=%d absent=%d secs=%.0f 全量哈希校验完成 / full sha256 check done → %s'
          % (d, len(lst), len(bad), len(absent), time.time() - t0, state_path))
    return not bad


def _model_dirs(argv):
    out = []
    for i, x in enumerate(argv or []):
        if x in ('--model',) and i + 1 < len(argv):
            out.append(argv[i + 1])
    if os.path.isdir('/models/ck') and '/models/ck' not in out:
        out.append('/models/ck')
    return out


def preflight(probe, env, argv=None, root='/', exists=os.path.exists, model_dirs=None):
    """→ {'lines': [...], 'refuse': 拒绝原因（中文 / English）或 None, 'env': {...并进 exec 环境...}, 'isa': ..}
    每行：VSTRA PREFLIGHT <项> <级别> <中文> / <English>[；修法 / fix：<中文> / <English>]"""
    L, fails, add = [], [], {}

    def item(name, lv, zh, en, fz='', fe=''):
        fix = ('；修法：%s / fix: %s' % (fz, fe)) if fz and lv in ('FAIL', 'WARN') else ''
        L.append('VSTRA PREFLIGHT %s %s %s / %s%s' % (name, lv, zh, en, fix))
        if lv == 'FAIL':
            fails.append('%s：%s（修法：%s） / %s: %s (fix: %s)' % (name, zh, fz or '-', name, en, fe or '-'))

    # CPU / 指令集 / 冷内核库
    cpu = probe.get('cpu') or {}
    model = cpu.get('model') or '?'
    libdir = (env.get('PAITON_FN_HOSTLIB_DIR') or '').strip()
    isa, lib, err, how = pick_isa(cpu, env, libdir, exists)
    if err:
        item('cpu', 'FAIL', err, 'CPU=%s' % model,
             '冷专家内核至少需要 AVX2+FMA（x86-64-v3：Intel Haswell / AMD Zen 起）；用 work/r15/hostlib/build_hostlibs.sh 编出两版库，并设 PAITON_FN_HOSTLIB_DIR',
             'the cold-expert kernel needs at least AVX2+FMA (x86-64-v3: Intel Haswell / AMD Zen or newer); build both libraries '
             'with work/r15/hostlib/build_hostlibs.sh and set PAITON_FN_HOSTLIB_DIR')
    else:
        item('cpu', 'OK', 'isa=%s lib=%s（%s）CPU=%s' % (isa, lib, how.split(' / ')[0], model),
             'isa=%s lib=%s (%s) CPU=%s' % (isa, lib, how.split(' / ')[-1], model))
        if lib:
            add['GCPU_LIB'] = lib
        L.append('VSTRA ITEM cpu isa=%s lib=%s src=%s 冷专家内核按 CPU 指令集选版本 / cold-expert kernel chosen by CPU ISA'
                 % (isa, lib, 'env' if how.startswith('强制') else 'auto'))
        if isa == 'avx2':
            L.append('VSTRA DEGRADE feature=cold_isa from=avx512 to=avx2 short=None why=%s'
                     % ('强制使用 AVX2 版冷专家内核（结果只差浮点舍入，速度见部署说明） / AVX2 cold-expert kernel forced '
                        '(results differ only by float rounding; speed see deployment guide)' if how.startswith('强制') else
                        'CPU 没有 AVX-512，冷专家内核用 AVX2 版（结果只差浮点舍入，速度见部署说明） / CPU has no AVX-512, '
                        'using the AVX2 cold-expert kernel (results differ only by float rounding; speed see deployment guide)'))
    # 内存 / NUMA / 核
    T = probe.get('mem_total') or 0
    A = probe.get('mem_available') or 0
    nodes = probe.get('nodes') or {}
    ncpu = len(probe.get('cpus_allowed') or [])
    nd = ' '.join('node%s=%.1fG/%dc' % (n, v['total'] / GiB, len(v.get('cpus') or [])) for n, v in sorted(nodes.items()))
    item('memory', 'OK' if T >= MIN_MEM else 'FAIL',
         '总 %.1f GiB，可用 %.1f GiB；%s' % (T / GiB, A / GiB, ('%d 个 NUMA 节点 %s' % (len(nodes), nd)) if nodes else '单节点'),
         'total %.1f GiB, available %.1f GiB; %s' % (T / GiB, A / GiB, ('%d NUMA nodes %s' % (len(nodes), nd)) if nodes else 'single node'),
         '框架最低要求 64 GB 系统内存（冷专家池约 34 GiB + 引擎 + 余量）',
         'at least 64 GB of system RAM is required (cold-expert pool ~34 GiB + engine + margin)')
    item('cores', 'OK' if ncpu >= MIN_CORES else 'WARN', '可用 %d 核' % ncpu, '%d CPU cores available' % ncpu,
         '少于 %d 核时冷专家线程不够，解码会明显变慢（检查 compose 的 cpuset）' % MIN_CORES,
         'with fewer than %d cores the cold-expert threads are starved and decoding slows down (check the compose cpuset)' % MIN_CORES)
    # 显卡
    gpu = probe.get('gpu')
    gz, ge = ('只支持 AMD Radeon AI PRO R9700（0x1002:0x7551，32 GB）：显存常数与内核都是按它实测/调的',
              'only AMD Radeon AI PRO R9700 (0x1002:0x7551, 32 GB) is supported: VRAM constants and kernels are tuned for it')
    if not gpu:
        er = probe.get('gpu_error') or '无 / none'
        item('gpu', 'FAIL', '找不到显卡：%s' % er.split(' / ')[0], 'no usable GPU found: %s' % er.split(' / ', 1)[-1],
             gz + '；检查 /dev/kfd、/dev/dri 是否挂进容器、ROCR_VISIBLE_DEVICES',
             ge + '; check that /dev/kfd and /dev/dri are passed to the container and ROCR_VISIBLE_DEVICES')
    else:
        vd = (int(gpu.get('vendor', 0)), int(gpu.get('device', 0)))
        vt, vu = int(gpu.get('vram_total', 0)), int(gpu.get('vram_used', 0))
        ok = vd == R9700 and vt >= 31.5 * GiB
        d = '0x%04x:0x%04x %.2f GiB（已用 %.2f）PCI %s NUMA %s' % (vd[0], vd[1], vt / GiB, vu / GiB, gpu.get('pci', '?'), gpu.get('numa_node', '?'))
        e = '0x%04x:0x%04x %.2f GiB (used %.2f) PCI %s NUMA %s' % (vd[0], vd[1], vt / GiB, vu / GiB, gpu.get('pci', '?'), gpu.get('numa_node', '?'))
        item('gpu', 'OK' if ok else 'FAIL', ('R9700 ' if ok else '不是 R9700：') + d, ('R9700 ' if ok else 'not an R9700: ') + e, gz, ge)
    # ROCm / 驱动（只报告）
    drv = (_rd(os.path.join(root, 'sys/module/amdgpu/version')) or '').strip() or '?'
    rocm = (_rd(os.path.join(root, 'opt/rocm/.info/version')) or '').strip() or '?'
    item('rocm', 'INFO', 'amdgpu 驱动 %s，镜像 ROCm %s（实测通过：驱动 6.19.14）' % (drv, rocm),
         'amdgpu driver %s, image ROCm %s (tested: driver 6.19.14)' % (drv, rocm))
    # mlock
    lock_ok = probe.get('memlock_unlimited') or probe.get('cap_ipc_lock')
    item('mlock', 'OK' if lock_ok else 'WARN',
         'memlock 无限=%s CAP_IPC_LOCK=%s' % (probe.get('memlock_unlimited'), probe.get('cap_ipc_lock')),
         'memlock unlimited=%s CAP_IPC_LOCK=%s' % (probe.get('memlock_unlimited'), probe.get('cap_ipc_lock')),
         'compose 加 ulimits memlock -1 或 cap_add IPC_LOCK，否则冷专家池可能被换出（规划器会多留余量）',
         'add ulimits memlock -1 or cap_add IPC_LOCK in compose, otherwise the cold-expert pool may be swapped (planner keeps a larger margin)')
    # 模型
    dirs = model_dirs if model_dirs is not None else _model_dirs(argv)
    st = env.get('PAITON_FN_PREFLIGHT_STATE') or '/cache/vstra_fp/models_verified.json'
    ml, _mf = model_check(dirs, env, st)
    for name, lv, zh, en, fz, fe in ml:
        item(name, lv, zh, en, fz, fe)
    # NVMe 停车目录（空间不够规划器关层并打 DEGRADE）
    nv = probe.get('nvme')
    if nv:
        free = nv.get('free') or 0
        lv = 'OK' if free >= 8 * GiB and nv.get('o_direct') else 'WARN'
        item('nvme', lv, '%s 可用 %.1f GiB O_DIRECT=%s' % (nv.get('dir'), free / GiB, nv.get('o_direct')),
             '%s free %.1f GiB O_DIRECT=%s' % (nv.get('dir'), free / GiB, nv.get('o_direct')),
             '可用 < 8 GiB 时 NVMe 停车层自动关（DEGRADE）；不支持 O_DIRECT 时走缓冲读写、要多占内存',
             'below 8 GiB free the NVMe parking tier is turned off (DEGRADE); without O_DIRECT it falls back to buffered I/O and uses more RAM')
    else:
        item('nvme', 'INFO', 'NVMe 停车层没开（PAITON_FN_R8_DISK_DIR 未设）', 'NVMe parking tier off (PAITON_FN_R8_DISK_DIR not set)')
    refuse = ('启动前自检不过 %d 项 / preflight failed %d item(s)：%s' % (len(fails), len(fails), '；'.join(fails))) if fails else None
    return {'lines': L, 'refuse': refuse, 'env': add, 'isa': isa}


def _rd(p):
    try:
        with open(p) as f:
            return f.read()
    except OSError:
        return None


def main(argv):
    if argv[:1] == ['--verify-models']:
        st = os.environ.get('PAITON_FN_PREFLIGHT_STATE') or '/cache/vstra_fp/models_verified.json'
        return 0 if all(verify_models(d, st) for d in argv[1:]) else 1
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import vstra_plan as VP
    env = dict(os.environ)
    probe = VP.load_probe(env)
    r = preflight(probe, env, argv)
    for ln in r['lines']:
        print(ln)
    if r['refuse']:
        print('!!! VSTRA REFUSE %s' % r['refuse'])
        return 3
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
