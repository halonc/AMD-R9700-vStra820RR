# -*- coding: utf-8 -*-
"""VSTRA BOOT 硬件状态缓存（12-07 §75，用户批两项）。

启动时算机器指纹；与"上次成功启动"记下的指纹一致 → 复用上次的探测结论、跳过对应步骤：
  encprof（引擎进程）：跳过 vLLM 的编码器预算探测（MultiModalBudget + 假的最大视频过识图塔，约 32 s）。
           KV 由计划 --kv-cache-memory-bytes 定死（不做显存 profiling），这次探测的结果不进任何预算；
           命中时等价于本次 profile_run 带 skip_mm_profiling=True（只这一次调用，结束后恢复原值）。
  mmwarm（API 进程）：多模态预热整个跳过（§80；§79 实测只热身图片仍要 23.8 s；预热本身不产出结论）；
           PAITON_FN_VSTRA_FP_MMWARM_IMAGE=1 时退回"只热身图片"。
不一致 / 缓存缺失 / 损坏 / 强制重探 → 照常全量做，成功后写新记录。

记录：<DIR>/<项>.json = {v, item, fp, parts{部分: 摘要}, t, detail}。
  encprof 在服务健康后写（vstra_boot 的 healthy 事件 = 第一次调度步）；
  mmwarm 在全量预热成功返回后写（预热在服务开始监听前的最后一步）。
指纹的组成（parts，各自 sha1 前 12 位，便于说清楚"哪一部分变了"）：
  cpu   CPU 型号、逻辑核数、本进程可用核、各 NUMA 节点的核表与 MemTotal、总 MemTotal
  gpu   /sys/class/drm/card*/device 的厂商/型号/版本/子系统号、显存总量、PCIe 当前/最大链路；内核版本、amdgpu 版本、ROCm 版本
  disk  相关挂载点（模型、PLE、停车盘、缓存、代码）的文件系统类型、来源、设备号、挂载选项
  env   PAITON_/VLLM_/HIP_/HSA_/ROCm/OMP/torch/triton 等前缀的环境变量（去掉每次启动都会变的计划摘要、随可用内存变的
        PAITON_FN_R8_HOST_PIN_GB、本模块的强制开关）+ 服务命令行（/proc/1/cmdline）
  plan  计划里与显存有关的稳定字段：ctx、kv_bytes、每层热专家数、每层字节、识图模式（不含随可用内存变的主机侧预算）
  model 模型目录（--model 与 /models/ck）的小配置文件内容 sha256 + 全部文件的名字/大小/修改时间（不读 GB 级权重内容）
  code  vstra_*/r8_park/识图插件/覆盖层等本项目代码与被挂钩的 vLLM 文件的 sha256 + vllm/torch/transformers/插件版本
开关（全部可选）：
  PAITON_FN_VSTRA_FP=0              全关（不装钩子，与现状完全一致）
  PAITON_FN_VSTRA_FP_FORCE=1        强制重探（本次全量，成功后重写记录）
  PAITON_FN_VSTRA_FP_ENCPROF=0 / PAITON_FN_VSTRA_FP_MMWARM=0   单项关
  PAITON_FN_VSTRA_FP_DIR            记录目录（默认 /cache/vstra_fp；/cache = VLLM_CACHE_ROOT，跨容器重建保留）
日志：`VSTRA BOOT fpcache <项> hit|miss|rebuild（原因）`。
"""
import glob
import hashlib
import importlib.abc
import json
import os
import sys
import threading
import time

ENV = os.environ
VERSION = 1
ON = ENV.get('PAITON_FN_VSTRA_FP', '1') == '1'
FORCE = ENV.get('PAITON_FN_VSTRA_FP_FORCE', '0') == '1'
DIR = ENV.get('PAITON_FN_VSTRA_FP_DIR', '/cache/vstra_fp')
ITEM_ON = {'encprof': ENV.get('PAITON_FN_VSTRA_FP_ENCPROF', '1') == '1',
           'mmwarm': ENV.get('PAITON_FN_VSTRA_FP_MMWARM', '1') == '1'}
# §80-3：命中时多模态预热整个跳过（§79 实测只热身图片仍要 23.8 s）；=1 退回"只热身图片"
MMWARM_IMAGE = ENV.get('PAITON_FN_VSTRA_FP_MMWARM_IMAGE', '0') == '1'
MOUNTS = ('/models/view', '/models/ck', '/models/ple-raw', '/models/w3rot', '/parkdisk', '/cache', '/r15', '/r8', '/r4')
ENV_PREFIX = ('PAITON_', 'VLLM_', 'VSTRA_', 'HIP_', 'CUDA_', 'HSA_', 'ROCR_', 'ROCM_', 'GPU_', 'OMP_', 'PYTORCH_',
              'TORCH', 'TRITON_', 'MIOPEN_', 'RADIANCE_', 'AITER_', 'RCCL_', 'NCCL_')
ENV_SKIP = ('PAITON_FN_VSTRA_DIGEST', 'PAITON_FN_R8_HOST_PIN_GB', 'PAITON_FN_VSTRA_FP_FORCE')
SMALL_MAX = 4 << 20                        # 模型目录里 ≤4 MiB 的 json/txt/jinja 读内容，其余只看名字/大小/时间
CODE_GLOBS = ('/r15/*.py', '/r15/vis/plugin/*.py', '/r8/r8_park.py', '/r4/ov/*.py')
VLLM_HOOKED = ('v1/worker/gpu/model_runner.py', 'v1/worker/gpu/mm/encoder_runner.py', 'renderers/base.py',
               'multimodal/processing/dummy_inputs.py', 'multimodal/budget.py')
PKGS = ('vllm', 'torch', 'transformers', 'paiton-vllm-plugin', 'paiton_vllm_plugin')
_S = {'installed': False, 'role': None, 'fp': None, 'decided': {}, 'log': None}


def _log(msg):
    f = _S['log']
    if f is not None:
        f(msg)
    else:
        print('[vstra] %s' % msg, file=sys.stderr, flush=True)


def _h(obj):
    return hashlib.sha1(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:12]


def _read(path, n=1 << 16):
    try:
        with open(path, 'rb') as f:
            return f.read(n).decode('utf-8', 'replace').strip()
    except OSError:
        return None


def _sha_file(path):
    h = hashlib.sha256()
    try:
        with open(path, 'rb') as f:
            for b in iter(lambda: f.read(1 << 20), b''):
                h.update(b)
    except OSError:
        return None
    return h.hexdigest()[:16]


# ---------------------------------------------------------------- 指纹各部分（root 便于单测换假 /proc、/sys）
def part_cpu(root=''):
    info = _read(root + '/proc/cpuinfo', 1 << 22) or ''
    models = sorted({ln.split(':', 1)[1].strip() for ln in info.splitlines() if ln.startswith('model name')})
    nproc = sum(1 for ln in info.splitlines() if ln.startswith('processor'))
    nodes = {}
    for d in sorted(glob.glob(root + '/sys/devices/system/node/node[0-9]*')):
        mt = None
        for ln in (_read(d + '/meminfo', 1 << 16) or '').splitlines():
            if 'MemTotal' in ln:
                mt = ln.split(':', 1)[1].strip()
        nodes[os.path.basename(d)] = {'cpus': _read(d + '/cpulist'), 'MemTotal': mt}
    mem = None
    for ln in (_read(root + '/proc/meminfo', 1 << 16) or '').splitlines():
        if ln.startswith('MemTotal:'):
            mem = ln.split(':', 1)[1].strip()
    try:
        aff = sorted(os.sched_getaffinity(0)) if not root else None
    except OSError:
        aff = None
    return {'model': models, 'nproc': nproc, 'affinity': aff, 'nodes': nodes, 'MemTotal': mem}


def part_gpu(root=''):
    cards = {}
    for d in sorted(glob.glob(root + '/sys/class/drm/card[0-9]*/device')):
        name = os.path.basename(os.path.dirname(d))
        if '-' in name:
            continue
        ent = {k: _read(os.path.join(d, k)) for k in (
            'vendor', 'device', 'revision', 'subsystem_vendor', 'subsystem_device', 'mem_info_vram_total',
            'current_link_speed', 'current_link_width', 'max_link_speed', 'max_link_width')}
        if ent['vendor'] is None:
            continue
        cards[name] = ent
    rocm = None
    for p in (ENV.get('ROCM_HOME', '') + '/.info/version', '/opt/rocm/.info/version'):
        if rocm is None and p.startswith('/'):
            rocm = _read(root + p)
    return {'cards': cards, 'kernel': _read(root + '/proc/sys/kernel/osrelease'),
            'amdgpu': _read(root + '/sys/module/amdgpu/version'), 'rocm': rocm}


def part_disk(root=''):
    out = {}
    for ln in (_read(root + '/proc/self/mountinfo', 1 << 22) or '').splitlines():
        f = ln.split()
        if len(f) < 10 or f[4] not in MOUNTS:
            continue
        i = f.index('-')
        out[f[4]] = {'dev': f[2], 'root': f[3], 'opts': f[5], 'fs': f[i + 1], 'src': f[i + 2]}
    return out


def part_env(env=None, cmdline_path='/proc/1/cmdline'):
    env = ENV if env is None else env
    e = {k: v for k, v in env.items() if k.startswith(ENV_PREFIX) and k not in ENV_SKIP}
    try:
        with open(cmdline_path, 'rb') as f:
            cmd = [x.decode('utf-8', 'replace') for x in f.read().split(b'\0') if x]
    except OSError:
        cmd = None
    return {'env': e, 'cmd': cmd}


def part_plan(p=None):
    if p is None:
        try:
            with open(ENV.get('PAITON_FN_VSTRA_PLAN', '/dev/shm/vstra_plan.json')) as f:
                p = json.load(f)
        except (OSError, ValueError):
            return None
    if not p or p.get('disabled'):
        return {'disabled': True}
    it = p.get('items') or {}
    return {'ctx': p.get('ctx'), 'kv': p.get('kv_bytes'), 'hot': p.get('hot_per_layer'),
            'layer': (p.get('pool') or {}).get('layer_bytes'), 'vision': (it.get('vision') or {}).get('mode'),
            'mm_cache': (it.get('vision') or {}).get('mm_cache')}


def _model_dirs(cmd):
    ds = []
    if cmd:
        for i, a in enumerate(cmd):
            if a == '--model' and i + 1 < len(cmd):
                ds.append(cmd[i + 1])
            elif a.startswith('--model='):
                ds.append(a.split('=', 1)[1])
    for d in ('/models/ck',):
        if d not in ds:
            ds.append(d)
    return ds


def part_model(dirs):
    out = {}
    for d in dirs:
        ent = {}
        for base, subdirs, files in os.walk(d):
            depth = base[len(d):].count(os.sep)
            if depth >= 2:
                subdirs[:] = []
            subdirs[:] = [s for s in subdirs if not s.startswith('.')]
            for fn in sorted(files):
                p = os.path.join(base, fn)
                try:
                    st = os.stat(p)
                except OSError:
                    continue
                rel = os.path.relpath(p, d)
                v = [st.st_size, st.st_mtime_ns]
                if st.st_size <= SMALL_MAX and fn.endswith(('.json', '.txt', '.jinja', '.model', '.py')):
                    v.append(_sha_file(p))
                ent[rel] = v
        out[d] = _h(ent) if ent else None
    return out


def part_code():
    files = {}
    for g in CODE_GLOBS:
        for p in sorted(glob.glob(g)):
            files[p] = _sha_file(p)
    try:
        import vllm
        vd = os.path.dirname(vllm.__file__)
    except Exception:                                     # noqa: BLE001
        vd = None
    if vd:
        for r in VLLM_HOOKED:
            p = os.path.join(vd, r)
            if os.path.exists(p):
                files['vllm/' + r] = _sha_file(p)
    try:
        import paiton_vllm_plugin as _pp
        pd = os.path.dirname(_pp.__file__)
        for p in sorted(glob.glob(os.path.join(pd, '**', '*.py'), recursive=True)):
            files['plugin/' + os.path.relpath(p, pd)] = _sha_file(p)
    except Exception:                                     # noqa: BLE001
        pass
    vers = {}
    try:
        import importlib.metadata as md
        for k in PKGS:
            try:
                vers[k] = md.version(k)
            except Exception:                             # noqa: BLE001
                pass
    except Exception:                                     # noqa: BLE001
        pass
    files[__file__] = _sha_file(__file__)
    return {'files': files, 'versions': vers, 'fpv': VERSION}


def fingerprint(item=None):
    """返回 (摘要, {部分: 子摘要}, 用时 ms)。同一进程只算一次（两项共用）。"""
    if _S['fp'] is not None:
        return _S['fp']
    t0 = time.perf_counter()
    env = part_env()
    parts = {'cpu': part_cpu(), 'gpu': part_gpu(), 'disk': part_disk(), 'env': env, 'plan': part_plan(),
             'model': part_model(_model_dirs(env.get('cmd'))), 'code': part_code()}
    sub = {k: _h(v) for k, v in parts.items()}
    fp = _h(sub)
    _S['fp'] = (fp, sub, (time.perf_counter() - t0) * 1000.0)
    return _S['fp']


# ---------------------------------------------------------------- 记录读写与判定
def _path(item):
    return os.path.join(DIR, '%s.json' % item)


def load(item):
    """返回 (记录 或 None, 原因)。"""
    p = _path(item)
    if not os.path.exists(p):
        return None, '没有缓存文件 %s' % p
    try:
        with open(p) as f:
            rec = json.load(f)
        if (not isinstance(rec, dict) or rec.get('v') != VERSION or rec.get('item') != item
                or not isinstance(rec.get('parts'), dict) or not rec.get('fp')
                or _h(rec['parts']) != rec['fp']):
            return None, '缓存文件损坏/版本不符 %s' % p
        return rec, ''
    except (OSError, ValueError) as e:
        return None, '缓存文件读不了/损坏 %s（%r）' % (p, e)


def decide(item):
    """返回 dict(hit=bool, why=str, fp=str, sub=dict)。同一进程同一项只判一次、打一行。"""
    if item in _S['decided']:
        return _S['decided'][item]
    fp, sub, ms = fingerprint()
    if FORCE:
        hit, why = False, '强制重探（PAITON_FN_VSTRA_FP_FORCE=1）'
    else:
        rec, why = load(item)
        if rec is None:
            hit = False
        elif rec['fp'] == fp:
            hit, why = True, '指纹 %s = 上次成功启动 %s' % (fp, rec.get('t', '?'))
        else:
            diff = sorted(k for k in set(sub) | set(rec['parts']) if sub.get(k) != rec['parts'].get(k))
            hit, why = False, '指纹变了：%s（%s → %s）' % (','.join(diff) or '?', rec['fp'], fp)
    d = {'hit': hit, 'why': why, 'fp': fp, 'sub': sub, 'ms': ms}
    _S['decided'][item] = d
    _log('VSTRA BOOT fpcache %s %s（%s；指纹用时 %.0f ms）%s' % (
        item, 'hit' if hit else 'miss', why, ms, '' if hit else ' → 本次全量'))
    return d


def save(item, detail=None):
    d = _S['decided'].get(item)
    if d is None or d['hit']:
        return False
    rec = {'v': VERSION, 'item': item, 'fp': d['fp'], 'parts': d['sub'],
           't': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'pid': os.getpid(), 'detail': detail or {}}
    try:
        os.makedirs(DIR, exist_ok=True)
        tmp = _path(item) + '.tmp%d' % os.getpid()
        with open(tmp, 'w') as f:
            json.dump(rec, f, ensure_ascii=False, indent=1, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, _path(item))
    except OSError as e:
        _log('!!! VSTRA BOOT fpcache %s 写记录失败 %r（下次照常全量）' % (item, e))
        return False
    _log('VSTRA BOOT fpcache %s rebuild（全量成功，写入指纹 %s → %s）' % (item, d['fp'], _path(item)))
    return True


# ---------------------------------------------------------------- 钩子
def _wrap_runner(mod, healthy_evt=None):
    """引擎进程：GPUModelRunner.profile_run。命中 → 本次调用 skip_mm_profiling=True；不命中 → 照常，健康后写记录。"""
    R = getattr(mod, 'GPUModelRunner', None)
    if R is None or getattr(R, '_vstra_fp', False):
        return
    orig = R.profile_run

    def profile_run(self, *a, **kw):
        mc = getattr(getattr(self, 'model_config', None), 'multimodal_config', None)
        if mc is None or not getattr(self, 'supports_mm_inputs', False) or getattr(mc, 'skip_mm_profiling', False):
            return orig(self, *a, **kw)
        d = decide('encprof')
        if d['hit']:
            old = mc.skip_mm_profiling
            mc.skip_mm_profiling = True
            t0 = time.perf_counter()
            try:
                return orig(self, *a, **kw)
            finally:
                mc.skip_mm_profiling = old
                _log('VSTRA BOOT fpcache encprof 已跳过编码器预算探测（profile_run 其余部分照做 %.1f s）' % (
                    time.perf_counter() - t0))
        t0 = time.perf_counter()
        out = orig(self, *a, **kw)
        dt = time.perf_counter() - t0
        _log('VSTRA BOOT fpcache encprof 全量 profile_run %.1f s（含编码器预算探测）' % dt)
        _after_healthy(healthy_evt, lambda: save('encprof', {'profile_run_s': round(dt, 1)}))
        return out
    R.profile_run = profile_run
    R._vstra_fp = True
    _log('VSTRA BOOT fpcache 钩子：GPUModelRunner.profile_run（encprof）')


def _after_healthy(evt, fn, timeout=3600.0):
    if evt is None:
        fn()
        return

    def run():
        if evt.wait(timeout):
            fn()
        else:
            _log('VSTRA BOOT fpcache 等不到服务健康（%.0f s）→ 不写记录' % timeout)
    threading.Thread(target=run, name='vstra-fp-save', daemon=True).start()


def warmup_image_only(self, processor, log_prefix):
    """同 vLLM BaseRenderer._warmup_mm_processor，只是 mm_counts 只放 image（没有 image 时什么都不做）。"""
    from vllm.multimodal.processing import TimingContext
    model_config = self.model_config
    mm_config = model_config.get_multimodal_config()
    limits = {k: v for k, v in processor.info.allowed_mm_limits.items() if v > 0}
    if 'image' not in limits:
        _log('VSTRA BOOT fpcache mmwarm %s：没有 image 模态，跳过预热' % log_prefix)
        return
    t0 = time.perf_counter()
    inputs = processor.dummy_inputs.get_dummy_processor_inputs(
        seq_len=model_config.max_model_len, mm_counts={'image': 1}, mm_options=mm_config.limit_per_prompt)
    _ = processor.apply(inputs, timing_ctx=TimingContext(enabled=False))
    _log('VSTRA BOOT fpcache mmwarm %s warmup（只热身图片，跳过 %s）%.3f s' % (
        log_prefix, ','.join(sorted(k for k in limits if k != 'image')) or '无', time.perf_counter() - t0))


def _wrap_renderer(mod):
    """API 进程：BaseRenderer._warmup_mm_processor。命中 → 只热身图片；不命中 → 照常，成功后写记录。"""
    B = getattr(mod, 'BaseRenderer', None)
    if B is None or getattr(B, '_vstra_fp', False):
        return
    orig = B._warmup_mm_processor

    def _warmup_mm_processor(self, processor, *, log_prefix):
        d = decide('mmwarm')
        if d['hit']:
            if MMWARM_IMAGE:
                return warmup_image_only(self, processor, log_prefix)
            _log('VSTRA BOOT fpcache mmwarm %s warmup 跳过（指纹命中；图片、视频都不热身，首个带图请求自己付首次开销）'
                 % log_prefix)
            return None
        t0 = time.perf_counter()
        out = orig(self, processor, log_prefix=log_prefix)       # 出错会抛给 vLLM 的 warmup()，不写记录
        _S.setdefault('mmwarm_s', {})[log_prefix] = round(time.perf_counter() - t0, 1)
        if log_prefix == 'Multi-modal':
            save('mmwarm', {'warmup_s': _S['mmwarm_s']})
        return out
    B._warmup_mm_processor = _warmup_mm_processor
    B._vstra_fp = True
    _log('VSTRA BOOT fpcache 钩子：BaseRenderer._warmup_mm_processor（mmwarm）')


class _Finder(importlib.abc.MetaPathFinder):
    """导入后挂钩（同 r8 的做法）。找 spec 时：排在本 finder **前面**的别的挂钩 finder（r8 的 _PostImportFinder）
    跳过——它已经在调用我们、拿到 spec 后会自己再包一层；排在**后面**的照常调用（由我们包在外层）。
    重入标志防止互相递归。两种顺序下两边的钩子都各跑一次。"""
    _vstra_fp_finder = True

    def __init__(self, hooks):
        self.hooks = hooks
        self.busy = threading.local()

    def find_spec(self, name, path=None, target=None):
        if name not in self.hooks or getattr(self.busy, name.replace('.', '_'), False):
            return None
        setattr(self.busy, name.replace('.', '_'), True)
        try:
            spec = None
            mp = list(sys.meta_path)
            me = mp.index(self) if self in mp else len(mp)
            for i, f in enumerate(mp):
                if f is self or not hasattr(f, 'find_spec') or getattr(f, '_vstra_fp_finder', False):
                    continue
                if i < me and type(f).__name__ == '_PostImportFinder':
                    continue
                spec = f.find_spec(name, path, target)
                if spec is not None and spec.loader is not None:
                    break
            else:
                return None
        finally:
            setattr(self.busy, name.replace('.', '_'), False)
        orig_exec = spec.loader.exec_module
        fn = self.hooks[name]

        def exec_module(module):
            orig_exec(module)
            try:
                fn(module)
            except Exception as e:                                # noqa: BLE001
                _log('!!! VSTRA BOOT fpcache 挂钩 %s 失败 %r（本次照常全量）' % (name, e))
        spec.loader.exec_module = exec_module
        return spec


def install(role, healthy_evt=None, log=None):
    """vstra_boot.bootstrap 调用（每个进程一次）。role: engine / api / other。返回装了哪些钩子。"""
    if log is not None:
        _S['log'] = log
    if _S['installed'] or not ON:
        return []
    _S['installed'] = True
    _S['role'] = role
    hooks = {}
    if role == 'engine' and ITEM_ON['encprof']:
        hooks['vllm.v1.worker.gpu.model_runner'] = lambda m: _wrap_runner(m, healthy_evt)
    if role == 'api' and ITEM_ON['mmwarm']:
        hooks['vllm.renderers.base'] = _wrap_renderer
    if not hooks:
        return []
    for name, fn in hooks.items():
        if name in sys.modules:
            fn(sys.modules[name])
    left = {k: v for k, v in hooks.items() if k not in sys.modules}
    if left:
        sys.meta_path.insert(0, _Finder(left))
    return sorted(hooks)
