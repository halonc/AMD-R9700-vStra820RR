# -*- coding: utf-8 -*-
"""vstra_vis_mw —— R15 识图守护的 API 侧（G1 清 sender 缓存、G3 带图请求 4xx）。

引擎进程的守护（work/r14/vis/plugin/vision.py、vit_host.py）负责：
  G1 mm_clear   → 清引擎 P1 receiver 缓存，并写 `/dev/shm/vstra_mm_clear`；
  G3 vision_off → 置引擎侧拒绝标志，并写 `/dev/shm/vstra_vision_off`。
本中间件在 API 进程（P0）消费这两个标志：
  * `/dev/shm/vstra_mm_clear` 存在 → 清 P0 的 sender 缓存（`clear_cache()`），删除标志；
  * `/dev/shm/vstra_vision_off` 存在 → 含图/视频的 chat/completions 直接 400（4xx）。

只在 `PAITON_FN_GUARD=1` 的窗口挂：
    --middleware vstra_vis_mw.vision_guard
需要 API 进程能 import 本文件（窗口把 `work/r15/vis` 挂进容器并加 PYTHONPATH，
或把它拷到 `/r15/` 并用 `--middleware` 的模块名）。没有挂时引擎侧仍会拒绝带图步
（请求失败但多半是 5xx），所以 G3 的 4xx 语义依赖本文件。

注意：标志路径可用 `PAITON_FN_VIT_OFF_FLAG` / `PAITON_FN_MM_CLEAR_FLAG` 改；
引擎与 API 两个进程必须用同一组路径（默认 /dev/shm，容器内共享）。
"""
import gc
import json
import os

OFF_FLAG = os.environ.get('PAITON_FN_VIT_OFF_FLAG', '/dev/shm/vstra_vision_off')
MM_CLEAR_FLAG = os.environ.get('PAITON_FN_MM_CLEAR_FLAG', '/dev/shm/vstra_mm_clear')

_IMAGE_MARKS = (b'"image_url"', b'"image"', b'"video_url"', b'"video"')


def _log(msg):
    print('[vstra] VSTRA VIS MW %s' % msg, flush=True)


def _iter_sender_caches():
    out = []
    try:
        for o in gc.get_objects():
            mod = getattr(type(o), '__module__', '') or ''
            if mod.startswith('vllm.multimodal') and callable(getattr(o, 'clear_cache', None)):
                out.append(o)
    except Exception as e:                              # noqa: BLE001
        _log('!!! 枚举 sender 缓存失败 %r' % (e,))
    return out


def clear_sender_caches():
    """G1：清 API 进程（P0）的多模态 sender 缓存；返回清掉的缓存个数。"""
    n = 0
    for c in _iter_sender_caches():
        try:
            c.clear_cache()
            n += 1
        except Exception as e:                          # noqa: BLE001
            _log('!!! clear_cache %s 失败 %r' % (type(c).__name__, e))
    if n:
        _log('GUARD G1 mm_clear sender_caches=%d' % n)
    return n


def _has_media(body):
    return any(m in body for m in _IMAGE_MARKS)


def _reject():
    from starlette.responses import Response
    msg = {'error': {'message': 'vStra820RR 内存紧急（守护 G3）：识图已关闭，暂不接收带图/视频的请求',
                     'type': 'invalid_request_error', 'code': 400}}
    _log('GUARD G3 vision_off 拒绝带图请求（400）')
    return Response(json.dumps(msg, ensure_ascii=False), status_code=400,
                    media_type='application/json')


async def _mm_reset(request):
    """会话 7 B1：守护 G1 mm_clear 标志 → 官方 reset_mm_cache（先清 P0 发送端再清 P1 接收端）。

    先删标志（并发请求只触发一次）；拿不到 engine_client 时退回旧的 gc 扫描。"""
    try:
        os.unlink(MM_CLEAR_FLAG)
    except OSError:
        return                                      # 别的请求已经处理了
    ec = getattr(getattr(getattr(request, 'app', None), 'state', None), 'engine_client', None)
    if ec is not None and callable(getattr(ec, 'reset_mm_cache', None)):
        try:
            await ec.reset_mm_cache()
            _log('GUARD G1 mm_clear 官方 reset_mm_cache 完成（P0 发送端 → P1 接收端）')
            return
        except Exception as e:                      # noqa: BLE001
            _log('!!! GUARD G1 mm_clear reset_mm_cache 失败 %r → 退回 gc 扫描' % (e,))
    n = clear_sender_caches()
    _log('GUARD G1 mm_clear 退回 gc 扫描：sender_caches=%d' % n)


async def vision_guard(request, call_next):
    if os.path.exists(MM_CLEAR_FLAG):
        await _mm_reset(request)
    if os.path.exists(OFF_FLAG) and request.method == 'POST' and \
            request.url.path.endswith(('/chat/completions', '/completions')):
        body = await request.body()
        try:
            request._body = body          # 让下游还能再读一次
        except Exception:                  # noqa: BLE001
            pass
        if _has_media(body):
            return _reject()
    return await call_next(request)
