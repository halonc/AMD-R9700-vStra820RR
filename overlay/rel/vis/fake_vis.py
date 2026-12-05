#!/usr/bin/env python3
"""R14-B2 假服务全流程用的“看图固定答案”服务（只给 vis_eval 的 12 题）。

work/r13/STATUS.md §2 的先例：按图片 md5 回固定答案。这里不硬编码 md5，而是导入同目录的
`vis_eval.py`，用它的 `build_questions()` 现场生成 12 张题图并算 md5，所以与窗口里
vis_eval 发的图片逐字节一致（同一套代码/Pillow/字体）。

只实现 GET /health、GET /v1/models、POST /v1/chat/completions（带图）。
其余接口（tokenize/completions/stress）由 fakesvc.py 在 18982 提供。
"""
import argparse
import base64
import hashlib
import json
import re
import sys
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import vis_eval  # noqa: E402

MAP = {}
PROXY = ''


def build_map():
    for qid, im, q, ans, kind in vis_eval.build_questions():
        raw, _b64 = vis_eval.png_b64(im)
        MAP[hashlib.md5(raw).hexdigest()] = (str(ans), kind, qid)


def image_md5(body):
    msgs = body.get('messages') or []
    for m in msgs:
        c = m.get('content')
        if not isinstance(c, list):
            continue
        for part in c:
            if part.get('type') != 'image_url':
                continue
            url = (part.get('image_url') or {}).get('url') or ''
            m2 = re.match(r'data:image/[^;]+;base64,(.*)$', url, re.S)
            if m2:
                try:
                    return hashlib.md5(base64.b64decode(m2.group(1))).hexdigest()
                except Exception:                       # noqa: BLE001
                    return ''
    return ''


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        d = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(d)))
        self.end_headers()
        self.wfile.write(d)

    def do_GET(self):
        if self.path == '/health':
            return self._json({'status': 'ok'})
        if self.path == '/v1/models':
            return self._json({'data': [{'id': 'Qwen3.8-Flash-Next', 'object': 'model'}]})
        return self._json({'error': 'not found'}, 404)

    def do_POST(self):
        n = int(self.headers.get('Content-Length') or 0)
        try:
            body = json.loads(self.rfile.read(n) or b'{}')
        except ValueError:
            return self._json({'error': 'bad json'}, 400)
        if self.path == '/v1/chat/completions' and image_md5(body):
            md5 = image_md5(body)
            ans = (MAP.get(md5) or ('unknown', 'word', '?'))
            out = ans[0]
            print('FAKE VIS md5=%s qid=%s ans=%s' % (md5, ans[2], out), flush=True)
            return self._json({'id': 'fake', 'object': 'chat.completion',
                               'choices': [{'index': 0, 'finish_reason': 'stop',
                                            'message': {'role': 'assistant', 'content': out}}],
                               'usage': {'prompt_tokens': 1, 'completion_tokens': 1,
                                         'total_tokens': 2}})
        if not PROXY:
            return self._json({'error': 'not found'}, 404)
        # 其余请求（tokenize / 纯文本 completions）原样转给 fakesvc
        raw = json.dumps(body).encode()
        req = urllib.request.Request(PROXY.rstrip('/') + self.path, raw,
                                     {'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(req, timeout=3600) as r:
                data = r.read()
                self.send_response(r.status)
                self.send_header('Content-Type', r.headers.get('Content-Type', 'application/json'))
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            return
        except urllib.error.HTTPError as e:
            data = e.read()
            self.send_response(e.code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        except Exception as e:                              # noqa: BLE001
            return self._json({'error': 'proxy: %r' % (e,)}, 502)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=18983)
    ap.add_argument('--proxy', type=int, default=0, help='其余请求转给 fakesvc 的端口')
    a = ap.parse_args()
    global PROXY
    PROXY = ('http://127.0.0.1:%d' % a.proxy) if a.proxy else ''
    build_map()
    print('FAKE VIS started port=%d images=%d' % (a.port, len(MAP)), flush=True)
    srv = ThreadingHTTPServer(('127.0.0.1', a.port), H)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
