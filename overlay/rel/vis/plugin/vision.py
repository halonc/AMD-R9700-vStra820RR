import gc
import os
import sys

import torch

_CAP_DONE = []
_VIT_DONE = []
_GUARD = {'done': False}

MM_CLEAR_FLAG = '/dev/shm/vstra_mm_clear'


def _log(tag, msg):
    print(f'[PAITON_FN_VISION] {tag} {msg}', file=sys.stderr, flush=True)


def _flag(path_env, default):
    return os.environ.get(path_env, default)


def _touch_flag(path):
    """写一个空标志给 API 侧中间件（vstra_vis_mw）用；失败只记录，不影响引擎。"""
    try:
        with open(path, 'w') as f:
            f.write('1\n')
        return True
    except OSError as e:
        _log('guard', f'!!! 写标志 {path} 失败：{e!r}')
        return False


# ---------------------------------------------------------------- R15 守护 G1：清 mm 缓存
def _iter_mm_caches():
    """本进程里 vLLM 的多模态处理缓存（P1 receiver / P0 sender）。

    只认 `vllm.multimodal*` 模块里带 `clear_cache()` 的对象，避开
    1) `EncoderCache`（vllm.v1.worker.gpu.mm，存 GPU 视觉输出，清掉会让在跑请求 miss）；
    2) API 进程的 sender 缓存（跨进程，由 vstra_vis_mw 中间件在 API 进程清）。
    """
    out = []
    try:
        for o in gc.get_objects():
            mod = getattr(type(o), '__module__', '') or ''
            if mod.startswith('vllm.multimodal') and callable(getattr(o, 'clear_cache', None)):
                out.append(o)
    except Exception as e:                              # noqa: BLE001
        _log('guard', f'!!! 枚举 mm 缓存失败：{e!r}')
    return out


def _cache_entries(o):
    c = getattr(o, '_cache', None)
    try:
        return len(c)
    except (TypeError, AttributeError):
        return -1


def mm_clear(_level=1):
    """R15 守护 G1 第 ② 步：清本进程的 mm 处理缓存，并给 API 进程留标志。"""
    caches = _iter_mm_caches()
    n = 0
    entries = 0
    for c in caches:
        try:
            entries += max(0, _cache_entries(c))
            c.clear_cache()
            n += 1
        except Exception as e:                          # noqa: BLE001
            _log('guard', f'!!! mm_clear 清 {type(c).__name__} 失败：{e!r}')
    _touch_flag(_flag('PAITON_FN_MM_CLEAR_FLAG', MM_CLEAR_FLAG))
    if n:
        return 'mm_caches=%d entries=%d' % (n, entries)
    return ''


def _guard_vision_free(level):
    try:
        from . import vit_host as _vh
        return _vh.guard_vision_free(level)
    except Exception as e:                              # noqa: BLE001
        _log('guard', f'!!! vision_free 回调异常：{e!r}')
        return ''


def _guard_vision_off(level):
    try:
        from . import mm_ids as _mm
        _mm.vision_off()
    except Exception as e:                              # noqa: BLE001
        _log('guard', f'!!! 通知 mm_ids 关识图失败：{e!r}')
    try:
        from . import vit_host as _vh
        return _vh.guard_vision_off(level)
    except Exception as e:                              # noqa: BLE001
        _log('guard', f'!!! vision_off 回调异常：{e!r}')
        return 'vision=off'


def register_r15_guards():
    """R15 守护回调注册（G1 mm_clear / G2 vision_free / G3 vision_off）。

    只在引擎进程注册；vstra_boot 是只读依赖（不改它）。找不到/不是 R15 时静默跳过。
    """
    if _GUARD['done']:
        return True
    try:
        import vstra_boot
    except Exception:                                   # noqa: BLE001
        return False
    try:
        if vstra_boot.role() != 'engine':
            return False
    except Exception:                                   # noqa: BLE001
        return False
    _GUARD['done'] = True
    ok = True
    for step, fn in (('mm_clear', mm_clear),
                     ('vision_free', _guard_vision_free),
                     ('vision_off', _guard_vision_off)):
        try:
            vstra_boot.register_guard(step, fn)
        except Exception as e:                          # noqa: BLE001
            ok = False
            _log('guard', f'!!! 注册 {step} 失败：{e!r}')
    if ok:
        _log('guard', 'R15 守护回调已注册：mm_clear / vision_free / vision_off')
    return ok

def max_pixels_cap():
    v = os.environ.get('PAITON_FN_VISION_MAX_PIXELS', '').strip()
    return int(v) if v.isdigit() and int(v) > 0 else None

def clamp_smart_resize(fn, cap):
    if getattr(fn, '_paiton_cap', None) == cap:
        return fn

    def smart_resize(height, width, factor=28, min_pixels=56 * 56, max_pixels=14 * 14 * 4 * 1280, **kw):
        max_pixels = min(int(max_pixels), cap)
        min_pixels = min(int(min_pixels), max_pixels)
        return fn(height, width, factor=factor, min_pixels=min_pixels, max_pixels=max_pixels, **kw)
    smart_resize._paiton_cap = cap
    smart_resize.__wrapped__ = fn
    return smart_resize

def install_processor_cap():
    cap = max_pixels_cap()
    if cap is None or _CAP_DONE:
        return list(_CAP_DONE)
    import importlib
    targets = (('transformers.models.qwen2_vl.image_processing_qwen2_vl', 'smart_resize'), ('transformers.models.qwen2_vl.image_processing_qwen2_vl_fast', 'smart_resize'), ('vllm.model_executor.models.qwen3_vl', 'image_smart_resize'), ('vllm.model_executor.models.qwen2_vl', 'image_smart_resize'))
    for mod_name, attr in targets:
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            continue
        fn = getattr(mod, attr, None)
        if callable(fn):
            setattr(mod, attr, clamp_smart_resize(fn, cap))
            _CAP_DONE.append(f'{mod_name}.{attr}')
    _log('cap', f'max_pixels <= {cap:,} in {len(_CAP_DONE)} resize sites (pid {os.getpid()})')
    return list(_CAP_DONE)

def chunked_forward(orig, rows):

    def forward(self, x):
        n = int(x.shape[0])
        if rows <= 0 or n <= rows:
            return orig(self, x)
        first = orig(self, x[:rows])
        out = first.new_empty((n,) + tuple(first.shape[1:]))
        out[:rows] = first
        del first
        for a in range(rows, n, rows):
            out[a:a + rows] = orig(self, x[a:a + rows])
        return out
    forward._paiton_rows = rows
    forward.__wrapped__ = orig
    return forward

def vision_on(vllm_config):
    mm = getattr(vllm_config.model_config, 'multimodal_config', None)
    return mm is not None and (not getattr(mm, 'language_model_only', False))

def _install_r14b2(vllm_config):
    """R14-B2：a（PAITON_FN_MM_IDS=1）/ c（PAITON_FN_VIT_HOST=1），默认关。

    关闭时两个 install 都在第一行 return，不替换任何函数 → 与生产逐位相同。
    """
    try:
        from . import mm_ids as _mm
        _mm.install(vllm_config)
    except Exception as e:                                  # noqa: BLE001
        _log('r14b2-mm_ids', f'!!! install failed: {e!r}')
    try:
        from . import vit_host as _vh
        _vh.install(vllm_config)
    except Exception as e:                                  # noqa: BLE001
        _log('r14b2-vit_host', f'!!! install failed: {e!r}')

def install_vit(vllm_config):
    if not vision_on(vllm_config) or _VIT_DONE:
        return _VIT_DONE[0] if _VIT_DONE else 0
    register_r15_guards()
    rows = int(os.environ.get('PAITON_FN_VIT_MLP_ROWS', '0') or 0)
    install_processor_cap()
    if rows > 0:
        from vllm.model_executor.models import qwen3_vl as Q
        cls = Q.Qwen3_VisionMLP
        if getattr(cls.forward, '_paiton_rows', None) is None:
            cls.forward = chunked_forward(cls.forward, rows)
        _log('vit', f'vision MLP row chunks of {rows} patches')
    # R14-B2 a/c：即使 rows=0 也要安装（开关各自默认关）
    _install_r14b2(vllm_config)
    _VIT_DONE.append(rows)
    return rows

@torch.no_grad()
def self_check(rows=7, n=30, d=12, h=20):
    torch.manual_seed(0)
    fc1, fc2 = (torch.nn.Linear(d, h), torch.nn.Linear(h, d))

    class M(torch.nn.Module):

        def forward(self, x):
            return fc2(torch.nn.functional.gelu(fc1(x), approximate='tanh'))
    m = M()
    x = torch.randn(n, 1, d)
    ref = m(x)
    got = chunked_forward(M.forward, rows)(m, x)
    return float((got - ref).abs().max())
