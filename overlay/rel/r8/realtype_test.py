#!/usr/bin/env python3
"""r8_park 的离线"真类型"自测（CPU，不需要 GPU）。

在 VM 上用生产镜像 `docker run --rm --network none`（不加 --device，不占 GPU）跑，/r8 挂仓库 work/r8：
  - import vllm 的真实 KVCacheBlock；
  - 验证 _bid：KVCacheBlock → block_id，int 原样；
  - 用真实 torch 张量 + 真实 KVCacheBlock 跑 _copy_groups（检查点/快照恢复的实际搬运）；
  - 把 r8_selftest 的 Blk 换成真实 KVCacheBlock，跑完整 plan/split/chunk_done/match/handover/free。
本文件不测条件快照根治（_page_ok / _restore_snap）——那条线随零重算快照一起放弃（见 r8_park.py 头注释）。
"""
import importlib.util
import os
import re
import subprocess
import sys
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, '/r8'):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    import torch
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    import r8_park as R8
except Exception as e:  # noqa: BLE001
    print('REALTYPE IMPORT FAIL: %r' % (e,), flush=True)
    raise

FAILS = []


def check(cond, msg):
    print(('PASS ' if cond else 'FAIL ') + msg, flush=True)
    if not cond:
        FAILS.append(msg)


def _overlay_cont_dec_ok():
    """C2 第一步：在生产镜像里（CPU、无设备）直接载入覆盖层文件，调 _cont_dec_ok 的 ctx0 = 0 四种情形。
    真类型：真 torch、真覆盖层源码、真 _LM/_S 字典、真实 m（400 / 700）；唯一仿真的是
    _cont_dec_ok 最后一行 torch.cuda.is_current_stream_capturing()（无设备时会抛 hipErrorNoDevice，这里固定成 False）。"""
    path = os.environ.get('C2_OV', '/ov/fnx_experts.py')
    if not os.path.exists(path):
        print('SKIP _cont_dec_ok（没有 %s，容器里挂 -v .../ov:/ov:ro 再跑）' % path, flush=True)
        return
    spec = importlib.util.spec_from_file_location('c2_fnx_experts', path)
    F = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(F)
    torch.cuda.is_current_stream_capturing = lambda: False

    class Ex(torch.nn.Module):                     # 覆盖层只检查这两个属性（真 torch 模块类型）
        native_route = True

        def _paiton_prefill_sh(self):
            pass
    layer = SimpleNamespace(experts=Ex())
    os.environ['PAITON_FN_R4_CONT_DEC_M'] = '640'   # 续算支路的上限（首轮支路不看它）

    def ok(m, ctx0, env_x, step=None):
        os.environ['PAITON_FN_R4_FRESH_DEC_M'] = str(env_x)
        F._LM['cont'] = (m, ctx0)
        F._S['r8_step'] = dict(step or {})
        F._fresh_dec_m()                           # 确认开关函数在（AttributeError 会直接显形）
        return bool(F._cont_dec_ok(m, layer))

    cases = [
        (ok(400, 0, 0), False, 'X=0 无覆盖 → 首轮不走解码路径（默认逐位同旧版）'),
        (ok(400, 0, 640), True, 'X=640 m=400 → 首轮走解码路径'),
        (ok(700, 0, 640), False, 'X=640 m=700 → 超上限，不走'),
        (ok(400, 0, 640, {'fresh_dec': 0}), False, 'X=640 但本步 fresh_dec=0 → 不走'),
        (ok(700, 0, 640, {'fresh_dec': 1}), True, 'fresh_dec=1 → 上限放宽到 4096（m=700 走）'),
        (ok(700, 0, 0, {'fresh_dec': 1}), True, 'X=0、本步 fresh_dec=1 → 仍走（测量覆盖值）'),
        (ok(700, 500, 640, {'fresh_dec': 1}), False, '续算（ctx0=500）不受 fresh_dec 影响，m=700 > 640 → 不走'),
        (ok(700, 500, 640, {'cont_dec': 1}), True, '续算 cont_dec=1 → 上限 4096（行为不变）'),
    ]
    for got, want, msg in cases:
        check(got == want, '_cont_dec_ok %s' % msg)
    os.environ.pop('PAITON_FN_R4_FRESH_DEC_M', None)
    os.environ.pop('PAITON_FN_R4_CONT_DEC_M', None)


def main():
    # 1) _bid：真实 KVCacheBlock 不能直接当张量下标，必须取 .block_id
    b = KVCacheBlock(123)
    check(R8._bid(b) == 123 and isinstance(R8._bid(b), int), '_bid(KVCacheBlock(123)) = 123')
    check(R8._bid(123) == 123, '_bid(int) 原样返回（自测兼容）')

    # 2) _copy_groups：真实 torch 张量 + KVCacheBlock 的源/目标下标，逐位相同
    t0 = torch.zeros((16, 8), dtype=torch.float32)
    t1 = torch.zeros((16, 8), dtype=torch.float32)
    t0[3] = torch.arange(8, dtype=torch.float32) + 1.5
    t1[3] = torch.arange(8, dtype=torch.float32) - 2.5
    runner = SimpleNamespace(
        kv_cache_config=SimpleNamespace(kv_cache_groups=[SimpleNamespace(layer_names=['l0', 'l1'])]),
        vllm_config=SimpleNamespace(compilation_config=SimpleNamespace(
            static_forward_context={'l0': SimpleNamespace(kv_cache=t0), 'l1': SimpleNamespace(kv_cache=t1)})))
    n = R8._copy_groups(runner, [(0, KVCacheBlock(3), KVCacheBlock(9))], 'realtype')
    check(n == 2 * t0[0].numel() * t0.element_size(), '_copy_groups 字节数 = %d' % n)
    check(torch.equal(t0[9], t0[3]) and torch.equal(t1[9], t1[3]),
          '_copy_groups：KVCacheBlock 下标 → block_id，两个张量都逐位相同')

    # 2b) cmp_tensor：搬运校验的判据（2026-12-01 c3s1 冒烟：torch.equal 把同位置 NaN 当成坏块）
    a = torch.tensor([1.0, float('nan'), -2.5], dtype=torch.bfloat16)
    b = a.clone()
    st_ab = R8.cmp_tensor(a, b)[0]
    check(st_ab == 'nan', 'cmp_tensor：逐位相同但含 NaN → nan（不算坏块；torch.equal 会判 False）')
    check(R8.cmp_tensor(torch.tensor([1.0, 2.5]), torch.tensor([1.0, 2.5]))[0] == 'same', 'cmp_tensor：无 NaN 且逐位相同 → same')
    c = torch.tensor([1.0, float('nan'), 99.0], dtype=torch.bfloat16)
    check(R8.cmp_tensor(a, c)[0] == 'bad', 'cmp_tensor：有限位有差 → bad（不许被 NaN 掩盖）')
    d = torch.tensor([1.0, 7.0, -2.5], dtype=torch.bfloat16)
    check(R8.cmp_tensor(a, d)[0] == 'bad', 'cmp_tensor：NaN 位置不一致 → bad')
    e2 = torch.tensor([1.0, float('nan'), -2.5], dtype=torch.float32)
    check(R8.cmp_tensor(a, e2)[0] == 'bad', 'cmp_tensor：dtype 不同 → bad')
    check(R8.cmp_tensor(torch.tensor([1, 2]), torch.tensor([1, 3]))[0] == 'bad', 'cmp_tensor：整型差异 → bad')
    check(R8.cmp_tensor(torch.tensor([1, 2]), torch.tensor([1, 2]))[0] == 'same', 'cmp_tensor：整型相同 → same')

    # 3) C2 第一步：覆盖层 _cont_dec_ok 的首轮分支（真源码、真 torch）
    _overlay_cont_dec_ok()

    # 4) 完整 selftest 换成真实 KVCacheBlock（会走到 worker_new_req / _handover / _copy_groups 的块 id 转换）
    src = open('/r8/r8_selftest.py', encoding='utf-8').read()
    src = re.sub(r'class Blk:.*?\n\nclass Pool:', 'from vllm.v1.core.kv_cache_utils import KVCacheBlock\nBlk = KVCacheBlock\n\n\nclass Pool:', src, count=1, flags=re.S)
    src = src.replace("_probe = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'r8_nosnap_probe.py')",
                      "_probe = '/r8/r8_nosnap_probe.py'")
    src = src.replace("_probe3 = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'r8_c3_probe.py')",
                      "_probe3 = '/r8/r8_c3_probe.py'")
    src = src.replace("_probe4 = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'r8_b4_probe.py')",
                      "_probe4 = '/r8/r8_b4_probe.py'")
    src = src.replace('import r8_park as R8  # noqa: E402',
                      "sys.path.insert(0, '/r8')\nimport r8_park as R8  # noqa: E402")
    tmp = '/tmp/realtype_selftest.py'
    with open(tmp, 'w', encoding='utf-8') as f:
        f.write(src)
    p = subprocess.run([sys.executable, '-I', tmp], capture_output=True, text=True)
    tail = (p.stdout.strip().splitlines() or ['<no output>'])[-1]
    check(p.returncode == 0 and 'RESULT PASS' in tail, 'realtype selftest（Blk=KVCacheBlock）：%s' % tail)
    if p.returncode != 0:
        print('\n'.join((p.stdout + p.stderr).splitlines()[-12:]), flush=True)

    # 5) C3 多会话：块对象换成真实 KVCacheBlock 再跑一遍（假 pool / 假搬运层，不需要 GPU）
    env3 = dict(os.environ, PAITON_FN_R8_MULTI='1', PAITON_FN_R8_SNAP='0', PAITON_FN_R8_CASE_A='0',
                R8_C3_BLK='real')
    p3 = subprocess.run([sys.executable, '-I', '/r8/r8_c3_probe.py'], env=env3, capture_output=True, text=True)
    tail3 = (p3.stdout.strip().splitlines() or ['<no output>'])[-1]
    check(p3.returncode == 0 and 'C3 RESULT PASS' in p3.stdout,
          'C3 多会话（Blk=真实 KVCacheBlock）：%s' % tail3)
    check('PASS 跨层 LRU 预备' in p3.stdout and 'PASS 跨层 LRU 日志字节数' in p3.stdout,
          'C3 淘汰回归（真实 KVCacheBlock）：跨层 LRU 先淘汰老会话，淘汰行释放字节 > 0')
    if p3.returncode != 0:
        print('\n'.join((p3.stdout + p3.stderr).splitlines()[-12:]), flush=True)

    # 5b) R14 B2-W4 消息边界/几何退避：块对象换成真实 KVCacheBlock 再跑一遍
    env4 = dict(os.environ, R8_C3_BLK='real', PAITON_FN_R8_MULTI='1', PAITON_FN_R8_BOUNDARY='1',
                PAITON_FN_R8_GEOBACK='1', PAITON_FN_R8_SNAP='0', PAITON_FN_R8_CASE_A='0')
    p4 = subprocess.run([sys.executable, '-I', '/r8/r8_b4_probe.py'], env=env4, capture_output=True, text=True)
    tail4 = (p4.stdout.strip().splitlines() or ['<no output>'])[-1]
    check(p4.returncode == 0 and 'C3 RESULT PASS' in p4.stdout,
          'R14 B2-W4 消息边界/几何退避（Blk=真实 KVCacheBlock）：%s' % tail4)
    if p4.returncode != 0:
        print('\n'.join((p4.stdout + p4.stderr).splitlines()[-12:]), flush=True)

    print('RESULT %s（%d 项失败）' % ('PASS' if not FAILS else 'FAIL', len(FAILS)), flush=True)
    return 0 if not FAILS else 1


if __name__ == '__main__':
    sys.exit(main())
