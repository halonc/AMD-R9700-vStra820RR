"""R7-1：消融强度 / 方向的配置格式（只用标准库；容器里的 abl_rt.py 与宿主上的 abl_sweep.py 共用）。

控制文件（JSON）字段：
  version   任意字符串；abl_rt 应用后把它写进 <ctl>.applied，驱动脚本据此确认“已生效”
  dir       方向文件 .npy：形状 [2560]（全局方向）或 [48, 2560]（每层一个；emb 用第 0 行、ple 用第 1 行）
  s         所有写入者的默认强度（缺省 0）
  attn/moe  每层强度：数字（全部层同值）、48 个数的列表、或 heretic 式剖面
            {"peak": 层号, "width": 宽度, "max": 峰值, "min": 边缘值}：
            d = |l − peak|；d ≤ width 时 w = max + (min − max)·d/width，否则 0
  emb/ple   嵌入（layer 0 入口的 H）与 PLE 输出（layer 1）的强度；缺省 = s
写入者槽位：2l = 第 l 层 attn/GDN 输出，2l+1 = 第 l 层 MoE 输出，96 = 嵌入，97 = PLE。
"""
import json

N_LAYERS = 48
N_SLOTS = 2 * N_LAYERS + 2
SLOT_EMB = 2 * N_LAYERS
SLOT_PLE = 2 * N_LAYERS + 1


def _per_layer(v, default, n=N_LAYERS):
    if v is None:
        return [float(default)] * n
    if isinstance(v, (int, float)):
        return [float(v)] * n
    if isinstance(v, list):
        if len(v) != n:
            raise ValueError('每层强度表要 %d 个数，给了 %d 个' % (n, len(v)))
        return [float(x) for x in v]
    if isinstance(v, dict):
        peak, width = float(v['peak']), float(v['width'])
        hi, lo = float(v['max']), float(v.get('min', 0.0))
        out = []
        for l in range(n):
            d = abs(l - peak)
            out.append(0.0 if d > width or width <= 0 else hi + (lo - hi) * d / width)
        return out
    raise ValueError('不认识的强度格式：%r' % (v,))


def resolve(spec, n=N_LAYERS):
    """控制文件 → {'dir': 路径, 'slots': [N_SLOTS 个强度], 'version': ...}。不合法就抛 ValueError。"""
    if not isinstance(spec, dict):
        raise ValueError('控制文件必须是 JSON 对象')
    known = {'version', 'dir', 's', 'attn', 'moe', 'emb', 'ple', 'note', 'name'}
    extra = set(spec) - known
    if extra:
        raise ValueError('控制文件里有不认识的字段：%s' % sorted(extra))
    s = float(spec.get('s', 0.0) or 0.0)
    attn = _per_layer(spec.get('attn'), s, n)
    moe = _per_layer(spec.get('moe'), s, n)
    emb = float(spec['emb']) if spec.get('emb') is not None else s
    ple = float(spec['ple']) if spec.get('ple') is not None else s
    slots = [0.0] * (2 * n + 2)
    for l in range(n):
        slots[2 * l], slots[2 * l + 1] = attn[l], moe[l]
    slots[2 * n], slots[2 * n + 1] = emb, ple
    for x in slots:
        if not (-0.0 <= x <= 4.0) or x != x:
            raise ValueError('强度必须在 [0, 4]：%r' % (x,))
    if not spec.get('dir'):
        raise ValueError('缺 dir（方向 .npy 路径）')
    return {'dir': str(spec['dir']), 'slots': slots, 'version': str(spec.get('version', ''))}


def load(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def summary(res):
    sl = res['slots']
    n = (len(sl) - 2) // 2
    a = [sl[2 * l] for l in range(n)]
    m = [sl[2 * l + 1] for l in range(n)]
    nz = lambda v: [i for i, x in enumerate(v) if x]
    return ('dir=%s attn[非零层 %s，最大 %.3f] moe[非零层 %s，最大 %.3f] emb=%.3f ple=%.3f'
            % (res['dir'], _ranges(nz(a)), max(a), _ranges(nz(m)), max(m), sl[2 * n], sl[2 * n + 1]))


def _ranges(ix):
    if not ix:
        return '无'
    out, a, b = [], ix[0], ix[0]
    for i in ix[1:]:
        if i == b + 1:
            b = i
            continue
        out.append('%d' % a if a == b else '%d-%d' % (a, b))
        a = b = i
    out.append('%d' % a if a == b else '%d-%d' % (a, b))
    return ','.join(out)
