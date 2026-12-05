#!/usr/bin/env python3
"""R13 图片输入诊断窗口：看图题 + 单图首字 + 显存采样（只用标准库 + Pillow）。

12 道看图题（诊断文档 §2.1）全部由 PIL **现场生成**，每题唯一答案、1 MP 以内：
  * 数圆点 3/5/7/9（4 题）        D3 D5 D7 D9
  * 读大号英文单词 APPLE/ORANGE/TABLE（3 题）  W1 W2 W3
  * 方块颜色 red/green/blue（3 题）  C1 C2 C3
  * 左边是圆还是方（2 题）        L1 circle / L2 square
另生成一张 1024×1024（=1 MP，正好是 PAITON_FN_VISION_MAX_PIXELS 上限）的 TT 图，
同一张图发 5 次量首字（SSE 第一个有内容的 chunk），取中位数。

输出行（窗口脚本原样收进 win.out，vis_judge.py 解析）：
  VIS IMG id=… px=WxH md5=… path=…
  VIS Q id=… ans=… out='…' ok=0|1
  VIS QSUM ok=N/12
  VIS TTFT rep=i ms=…
  VIS TTFT med=…ms
  VIS VRAM stage=start|peak|end MiB=…
  VIS JSON {…}

--stress（第二轮 §5）：跑完图之后依次 32K 纯文本、100K 纯文本、1 张带图、32K 纯文本，
用 /tokenize 把提示词精确造到 32768 / 102400 词元；每行：
  VIS STRESS seq=… name=text32k|text100k|image|text32k2 ok=0|1 prompt_tokens=… gen=… ms=… detail=…
  VIS STRESS SUM ok=N/4
  VIS STRESS JSON {…}

用法：
  python3 vis_eval.py --base http://127.0.0.1:18982 --model Qwen3.8-Flash-Next \
      --imgdir /var/lib/vstra/r13/visdiag_imgs --out /var/lib/vstra/r13/results/<tag>/vis.json
  python3 vis_eval.py --base … --stress --out …/stress.json
  python3 vis_eval.py --self-test        # 本机假 OpenAI 服务冒烟（需要 Pillow）
"""
import argparse
import base64
import hashlib
import io
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PIL_LIB = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pylibs')
PIL_LIB2 = '/var/lib/vstra/r13/pylibs'
try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:                                     # VM 宿主没装 Pillow：预装在 pylibs
    for _p in (PIL_LIB, PIL_LIB2):
        if os.path.isdir(_p):
            sys.path.insert(0, _p)
    from PIL import Image, ImageDraw, ImageFont

SIDE = 960                                              # 题目图 960×960 = 0.92 MP
TT_SIDE = 1024                                          # 首字图 1024×1024 = 1 MP
FONTS = ('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
         '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
VRAM_FILE = '/sys/class/drm/card1/device/mem_info_vram_used'


def font(size):
    for p in FONTS:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                pass
    try:
        return ImageFont.load_default(size)             # Pillow >= 10 支持 size
    except TypeError:
        return ImageFont.load_default()


def vram_mib():
    try:
        return int(open(VRAM_FILE).read()) // 2 ** 20
    except (OSError, ValueError):
        return -1


# ---------------- 图片生成 ----------------

def _img():
    im = Image.new('RGB', (SIDE, SIDE), 'white')
    return im, ImageDraw.Draw(im)


def img_dots(n, seed):
    im, d = _img()
    rnd = random.Random(seed)
    pts = []
    while len(pts) < n:
        x, y = rnd.uniform(120, SIDE - 120), rnd.uniform(120, SIDE - 120)
        if all((x - a) ** 2 + (y - b) ** 2 > (2 * 60) ** 2 for a, b in pts):
            pts.append((x, y))
    for x, y in pts:
        d.ellipse([x - 45, y - 45, x + 45, y + 45], fill='black')
    return im


def img_word(word, seed):
    im, d = _img()
    size = 460
    while size > 40:
        f = font(size)
        box = d.textbbox((0, 0), word, font=f)
        w, h = box[2] - box[0], box[3] - box[1]
        if w <= SIDE - 120 and h <= SIDE - 200:
            break
        size -= 10
    f = font(size)
    box = d.textbbox((0, 0), word, font=f)
    w, h = box[2] - box[0], box[3] - box[1]
    d.text(((SIDE - w) / 2 - box[0], (SIDE - h) / 2 - box[1]), word, font=f, fill='black')
    return im


def img_square(color):
    im, d = _img()
    m = (SIDE - 440) // 2
    d.rectangle([m, m, m + 440, m + 440], fill=color)
    return im


def img_two_shapes(left):
    im, d = _img()
    if left == 'circle':
        d.ellipse([90, SIDE // 2 - 180, 450, SIDE // 2 + 180], fill='black')
        d.rectangle([510, SIDE // 2 - 180, 870, SIDE // 2 + 180], fill='black')
    else:
        d.rectangle([90, SIDE // 2 - 180, 450, SIDE // 2 + 180], fill='black')
        d.ellipse([510, SIDE // 2 - 180, 870, SIDE // 2 + 180], fill='black')
    return im


def build_questions():
    """12 题：(id, 图对象, 问题, 答案, 判分类型)。顺序固定，便于对照日志。"""
    q = []
    for i, n in enumerate((3, 5, 7, 9)):
        q.append(('D%d' % n, img_dots(n, 100 + i), 'How many dots are in the image? '
                  'Answer with one number only.', n, 'count'))
    for i, w in enumerate(('APPLE', 'ORANGE', 'TABLE')):
        q.append(('W%d' % (i + 1), img_word(w, 200 + i),
                  'What word is written in the image? Answer with just the word.', w, 'word'))
    for i, c in enumerate(('red', 'green', 'blue')):
        q.append(('C%d' % (i + 1), img_square(c),
                  'What color is the square in the image? Answer with one word.', c, 'word'))
    q.append(('L1', img_two_shapes('circle'),
              'Which shape is on the left, the circle or the square? Answer with one word.',
              'circle', 'word'))
    q.append(('L2', img_two_shapes('square'),
              'Which shape is on the left, the circle or the square? Answer with one word.',
              'square', 'word'))
    return q


def png_b64(im):
    b = io.BytesIO()
    im.save(b, format='PNG')
    raw = b.getvalue()
    return raw, base64.b64encode(raw).decode()


def one_line(s, n=60):
    s = re.sub(r'\s+', ' ', (s or '')).strip()
    return s[:n]


# ---------------- 客户端 ----------------

def post_chat(base, body, timeout=600):
    req = urllib.request.Request(base.rstrip('/') + '/v1/chat/completions',
                                 json.dumps(body).encode(), {'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def content_of(resp):
    ch = (resp.get('choices') or [{}])[0]
    c = (ch.get('message') or {}).get('content')
    if isinstance(c, list):
        return ''.join(p.get('text', '') for p in c if isinstance(p, dict))
    return c or ''


def judged(out, ans, kind):
    s = (out or '').lower()
    if kind == 'count':
        m = re.search(r'\d+', s)
        return bool(m) and int(m.group()) == int(ans)
    if kind == 'word':
        return str(ans).lower() in s
    return str(ans).lower() in s


def ask(base, model, im, question, max_tokens=32):
    raw, b64 = png_b64(im)
    body = {'model': model, 'temperature': 0, 'max_tokens': max_tokens,
            'chat_template_kwargs': {'enable_thinking': False},
            'messages': [{'role': 'user', 'content': [
                {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + b64}},
                {'type': 'text', 'text': question}]}]}
    return content_of(post_chat(base, body))


def post_json(base, path, body, timeout=600):
    req = urllib.request.Request(base.rstrip('/') + path, json.dumps(body).encode(),
                                 {'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def long_text_ids(base, model, n_tokens, cache):
    """用 /tokenize 造精确 n_tokens 的提示词 id（同 r8_s1.py 的 doc()）。"""
    if n_tokens in cache:
        return cache[n_tokens]
    parts, k = [], 0
    while True:
        parts.append('Section %d. The committee reviewed item %d and recorded the outcome '
                     'in the ledger. ' % (93 + k, (93 * 7 + k) % 997))
        k += 1
        if k % 20 == 0:
            toks = post_json(base, '/tokenize', {'model': model,
                                                'prompt': ''.join(parts)}).get('tokens') or []
            if len(toks) >= n_tokens:
                cache[n_tokens] = toks[:n_tokens]
                return cache[n_tokens]


def stress_text(base, model, n_tokens, cache):
    ids = long_text_ids(base, model, n_tokens, cache)
    body = {'model': model, 'prompt': ids, 'max_tokens': 8, 'temperature': 0,
            'ignore_eos': True}
    t0 = time.time()
    err = ''
    resp = {}
    try:
        resp = post_json(base, '/v1/completions', body)
    except urllib.error.HTTPError as e:
        try:
            txt = e.read().decode('utf-8', 'replace')
        except Exception:
            txt = ''
        err = 'http%d %s' % (e.code, re.sub(r'\s+', ' ', txt)[:200])
    except Exception as e:
        err = '%s: %s' % (type(e).__name__, re.sub(r'\s+', ' ', str(e))[:200])
    usage = resp.get('usage') or {}
    gen = int(usage.get('completion_tokens') or 0)
    out = ((resp.get('choices') or [{}])[0].get('text') or '')
    return {'ok': int(bool(gen) and not err), 'gen': gen,
            'prompt_tokens': int(usage.get('prompt_tokens') or len(ids)),
            'ms': 1000.0 * (time.time() - t0), 'detail': err or one_line(out, 60)}


def run_stress(base, model, imgdir, out_json):
    """§5 压力顺序：32K、100K、带图、32K（跑完图之后）。"""
    _safe_ask.__dict__.pop('cache', None)
    res = {'rows': [], 'ok': 0}
    cache = {}
    d3 = next(q for q in build_questions() if q[0] == 'D3')

    def stress_image():
        t0 = time.time()
        out = _safe_ask(base, model, d3)
        return {'ok': int(judged(out, d3[3], d3[4])), 'gen': 1, 'prompt_tokens': 0,
                'ms': 1000.0 * (time.time() - t0), 'detail': 'out=%r' % one_line(out, 40)}

    seq = [('text32k', lambda: stress_text(base, model, 32768, cache)),
           ('text100k', lambda: stress_text(base, model, 102400, cache)),
           ('image', stress_image),
           ('text32k2', lambda: stress_text(base, model, 32768, cache))]
    for i, (name, fn) in enumerate(seq, 1):
        t0 = time.time()
        try:
            r = fn()
        except Exception as e:
            r = {'ok': 0, 'gen': 0, 'prompt_tokens': 0, 'ms': 1000.0 * (time.time() - t0),
                 'detail': '%s: %s' % (type(e).__name__, one_line(str(e), 160))}
        res['rows'].append({'seq': i, 'name': name, **r})
        res['ok'] += int(bool(r['ok']))
        print('VIS STRESS seq=%d name=%s ok=%d prompt_tokens=%d gen=%d ms=%.1f detail=%s' % (
            i, name, int(bool(r['ok'])), r.get('prompt_tokens', 0), r.get('gen', 0),
            r.get('ms', -1.0), one_line(r.get('detail', ''), 160)), flush=True)
        print('VIS VRAM stage=stress-%s MiB=%d' % (name, vram_mib()), flush=True)
    print('VIS STRESS SUM ok=%d/%d' % (res['ok'], len(seq)), flush=True)
    if out_json:
        os.makedirs(os.path.dirname(out_json) or '.', exist_ok=True)
        with open(out_json, 'w', encoding='utf-8') as f:
            json.dump(res, f, ensure_ascii=False)
        print('VIS STRESS JSON %s' % out_json, flush=True)
    return res


def _safe_ask(base, model, item):
    """带图探测；调用两次会贵，所以命中/失败都只发一次（缓存第一次结果）。"""
    cache = _safe_ask.__dict__.setdefault('cache', {})
    key = item[0]
    if key not in cache:
        try:
            cache[key] = ask(base, model, item[1], item[2], max_tokens=16)
        except Exception as e:
            cache[key] = ''
            print('VIS QERR stress id=%s %s: %s' % (key, type(e).__name__,
                                                    one_line(str(e), 100)), flush=True)
    return cache[key]


def stream_ttft(base, model, im, question, timeout=600):
    """SSE 首字：从发请求到第一个带非空 content 的 chunk。"""
    raw, b64 = png_b64(im)
    body = {'model': model, 'temperature': 0, 'max_tokens': 32, 'stream': True,
            'stream_options': {'include_usage': True},
            'chat_template_kwargs': {'enable_thinking': False},
            'messages': [{'role': 'user', 'content': [
                {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + b64}},
                {'type': 'text', 'text': question}]}]}
    req = urllib.request.Request(base.rstrip('/') + '/v1/chat/completions',
                                 json.dumps(body).encode(), {'Content-Type': 'application/json'})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for rawline in r:
            line = rawline.decode('utf-8', 'replace').strip()
            if not line.startswith('data:') or line == 'data: [DONE]':
                continue
            try:
                dd = json.loads(line[5:])
            except ValueError:
                continue
            ch = (dd.get('choices') or [{}])[0]
            d = ch.get('delta') or {}
            seg = d.get('content') or ''
            if isinstance(seg, list):
                seg = ''.join(p.get('text', '') for p in seg if isinstance(p, dict))
            if seg:
                return 1000.0 * (time.time() - t0)
    return -1.0


# ---------------- 主流程 ----------------

def generate(qs, imgdir):
    os.makedirs(imgdir, exist_ok=True)
    out = []
    for qid, im, q, ans, kind in qs:
        p = os.path.join(imgdir, '%s.png' % qid)
        im.save(p)
        raw = open(p, 'rb').read()
        px = im.size
        assert px[0] * px[1] <= 1048576, (qid, px)
        print('VIS IMG id=%s px=%dx%d md5=%s path=%s' % (
            qid, px[0], px[1], hashlib.md5(raw).hexdigest(), p), flush=True)
        out.append((qid, im, q, ans, kind, hashlib.md5(raw).hexdigest()))
    return out


def run_vl(base, model, items, reps, out_json):
    res = {'questions': [], 'ttft_ms': [], 'vram': {}}
    v0 = vram_mib()
    print('VIS VRAM stage=start MiB=%d' % v0, flush=True)
    peak = v0
    okn = 0
    for qid, im, q, ans, kind, md5 in items:
        try:
            out = ask(base, model, im, q)
        except Exception as e:                          # 单题失败不中断，计入 0
            out = ''
            print('VIS QERR id=%s %s: %s' % (qid, type(e).__name__, one_line(str(e), 100)), flush=True)
        ok = judged(out, ans, kind)
        okn += int(ok)
        peak = max(peak, vram_mib())
        print('VIS Q id=%s ans=%s out=%r ok=%d' % (qid, ans, one_line(out), ok), flush=True)
        res['questions'].append({'id': qid, 'ans': ans, 'out': out, 'ok': bool(ok), 'md5': md5})
    print('VIS QSUM ok=%d/%d' % (okn, len(items)), flush=True)
    res['qsum'] = okn
    res['nq'] = len(items)

    tt = []
    q0 = items[0]
    for i in range(reps):
        try:
            ms = stream_ttft(base, model, q0[1], q0[2])
        except Exception as e:
            ms = -1.0
            print('VIS QERR ttft rep=%d %s: %s' % (i, type(e).__name__, one_line(str(e), 100)), flush=True)
        tt.append(round(ms, 1))
        peak = max(peak, vram_mib())
        print('VIS TTFT rep=%d ms=%.1f' % (i, ms), flush=True)
    good = sorted(x for x in tt if x > 0)
    med = good[len(good) // 2] if good else -1.0
    print('VIS TTFT med=%.1fms' % med, flush=True)
    res['ttft_ms'] = tt
    res['ttft_med'] = round(med, 1)

    vend = vram_mib()
    print('VIS VRAM stage=peak MiB=%d' % peak, flush=True)
    print('VIS VRAM stage=end MiB=%d' % vend, flush=True)
    res['vram'] = {'start': v0, 'peak': peak, 'end': vend}
    if out_json:
        os.makedirs(os.path.dirname(out_json) or '.', exist_ok=True)
        with open(out_json, 'w', encoding='utf-8') as f:
            json.dump(res, f, ensure_ascii=False)
        print('VIS JSON %s' % out_json, flush=True)
    return res


# ---------------- 假服务自测 ----------------

def serve(mapping, port=0, wrong=False, oom_at=0):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            d = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(d)))
            self.end_headers()
            self.wfile.write(d)

        def _b64_of(self, body):
            for m in body.get('messages') or []:
                for c in m.get('content') or []:
                    if isinstance(c, dict) and c.get('type') == 'image_url':
                        u = (c.get('image_url') or {}).get('url') or ''
                        return u.split('base64,', 1)[-1]
            return ''

        def do_POST(self):
            n = int(self.headers.get('Content-Length') or 0)
            body = json.loads(self.rfile.read(n) or b'{}')
            if self.path == '/tokenize':
                return self._json({'count': len(body.get('prompt') or ''),
                                   'max_model_len': 204800,
                                   'tokens': list(range(len(body.get('prompt') or '')))})
            if self.path == '/detokenize':
                return self._json({'prompt': 'x' * len(body.get('tokens') or [])})
            if self.path == '/v1/completions':
                plen = len(body.get('prompt') or [])
                if oom_at and plen >= oom_at:
                    return self._json({'error': {'message': 'CUDA out of memory (fake)'}}, 500)
                gen = int(body.get('max_tokens') or 1)
                return self._json({'id': 'x', 'object': 'text_completion',
                                   'choices': [{'index': 0, 'text': 'x' * gen,
                                                'finish_reason': 'length'}],
                                   'usage': {'prompt_tokens': plen, 'completion_tokens': gen,
                                             'total_tokens': plen + gen}})
            b64 = self._b64_of(body)
            key = hashlib.md5(base64.b64decode(b64) if b64 else b'').hexdigest()
            txt = 'nonsense' if wrong else mapping.get(key, 'nonsense')
            if body.get('stream'):
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.end_headers()
                ch = {'id': 'x', 'choices': [{'index': 0, 'delta': {'content': txt}, 'finish_reason': None}]}
                try:
                    self.wfile.write(('data: ' + json.dumps(ch) + '\n\n').encode())
                    self.wfile.write(('data: ' + json.dumps({'choices': [], 'usage': {
                        'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2}}) + '\n\n').encode())
                    self.wfile.write(b'data: [DONE]\n\n')
                except (BrokenPipeError, ConnectionResetError):                 # 客户端拿到首字就关了，正常
                    pass
                return
            out = {'id': 'x', 'object': 'chat.completion', 'model': body.get('model', 'x'),
                   'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': txt},
                                'finish_reason': 'stop'}],
                   'usage': {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2}}
            d = json.dumps(out).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(d)))
            self.end_headers()
            self.wfile.write(d)

    srv = ThreadingHTTPServer(('127.0.0.1', port), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def self_test(imgdir):
    qs = build_questions()
    items = generate(qs, imgdir)
    mapping = {md5: (str(ans) if kind == 'count' else ans) for _, _, _, ans, kind, md5 in items}
    s1 = serve(mapping, 0)
    base1 = 'http://127.0.0.1:%d' % s1.server_address[1]
    r1 = run_vl(base1, 'fake', items, 3, '')
    s1.shutdown()
    s2 = serve(mapping, 0, wrong=True)
    base2 = 'http://127.0.0.1:%d' % s2.server_address[1]
    r2 = run_vl(base2, 'fake', items, 1, '')
    s2.shutdown()
    s3 = serve(mapping, 0)
    base3 = 'http://127.0.0.1:%d' % s3.server_address[1]
    r3 = run_stress(base3, 'fake', imgdir, '')
    s3.shutdown()
    s4 = serve(mapping, 0, oom_at=100000)                  # 模拟 100K 请求 OOM
    base4 = 'http://127.0.0.1:%d' % s4.server_address[1]
    r4 = run_stress(base4, 'fake', imgdir, '')
    s4.shutdown()
    ok = (r1['qsum'] == len(items) and r1['ttft_med'] > 0 and r2['qsum'] == 0
          and all(x['ok'] for x in r1['questions'])
          and r3['ok'] == 4 and r4['ok'] == 3)
    print('VIS SELFTEST %s（正确服务 %d/%d，TTFT med=%.1fms，错答服务 %d/%d；'
          '压力 正常 %d/4、100K OOM %d/4）' % (
              'PASS' if ok else 'FAIL', r1['qsum'], len(items), r1['ttft_med'],
              r2['qsum'], len(items), r3['ok'], r4['ok']), flush=True)
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default='http://127.0.0.1:18982')
    ap.add_argument('--model', default='Qwen3.8-Flash-Next')
    ap.add_argument('--imgdir', default='/var/lib/vstra/r13/visdiag_imgs')
    ap.add_argument('--out', default='')
    ap.add_argument('--reps', type=int, default=5, help='首字测试次数（诊断文档：5）')
    ap.add_argument('--stress', action='store_true',
                    help='§5 跑完图后的压力顺序：32K、100K、带图、32K')
    ap.add_argument('--self-test', action='store_true')
    a = ap.parse_args()
    if a.self_test:
        return self_test(a.imgdir)
    if a.stress:
        return 0 if run_stress(a.base, a.model, a.imgdir, a.out)['ok'] == 4 else 1
    items = generate(build_questions(), a.imgdir)
    run_vl(a.base, a.model, items, a.reps, a.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
