# -*- coding: utf-8 -*-
"""vstra_mw —— 守护 G3 第 ⑨ 步的 API 侧（设计 §3.7）：引擎进程的守护写了 /dev/shm/vstra_limit32k 之后，
超过 32K 的新请求返回 503，保住在跑的请求。只在 PAITON_FN_GUARD=1 时由入口加 `--middleware vstra_mw.limit32k`。
API 进程里没有分词结果，按请求体字节估：> 32768 × 3 字节（中文约 1 词元/3 字节；英文会更早触发，偏保守）。
标志不存在时不读请求体，正常路径零开销。"""
import json
import os

FLAG = os.environ.get('PAITON_FN_GUARD_LIMIT_FLAG', '/dev/shm/vstra_limit32k')
LIMIT_BYTES = int(float(os.environ.get('PAITON_FN_GUARD_LIMIT_TOKENS', '32768')) * 3)


async def limit32k(request, call_next):
    if os.path.exists(FLAG) and request.method == 'POST' and \
            request.url.path.endswith(('/chat/completions', '/completions')):
        body = await request.body()
        if len(body) > LIMIT_BYTES:
            from starlette.responses import Response
            msg = {'error': {'message': 'vStra820RR 内存紧急（守护 G3）：暂不接收超过 32K 的新请求，请稍后重试',
                             'type': 'service_unavailable', 'code': 503}}
            print('[vstra] VSTRA GUARD G3 limit32k 拒绝 %s %d 字节' % (request.url.path, len(body)), flush=True)
            return Response(json.dumps(msg, ensure_ascii=False), status_code=503,
                            media_type='application/json')
    return await call_next(request)
