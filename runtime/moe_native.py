"""R4-4b: overlay moe_native.py so moe.py builds OUR expert class (fnx_experts.make_experts),
and install the per-step boundary hook for the adaptive residency (R4-4b).

The image's `paiton_vllm_plugin/flashnext/moe_native.py` is mounted read-only; this file is mounted *over* it.
It loads the image's own module source (a copy mounted at $PAITON_MOE_NATIVE_SRC) and then rebinds `NativeExperts`
to our factory, so every helper the capsule exposes (grouped / ExpertSrc / fmt / lut_dwords / AROW) stays Paiton's
byte-identical code and `moe.py` is untouched.
"""
import importlib.util
import os
import sys

_SRC = os.environ.get('PAITON_MOE_NATIVE_SRC', '/opt/r4/moe_native_paiton.py')
if not os.path.exists(_SRC):                      # 同一目录下的副本（离线 import 检查用）
    _SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'moe_native_paiton.py')
_spec = importlib.util.spec_from_file_location(__name__ + '_paiton', _SRC)
_p = importlib.util.module_from_spec(_spec)
_p.__package__ = __name__.rpartition('.')[0]
sys.modules[_spec.name] = _p
_spec.loader.exec_module(_p)

globals().update({k: v for k, v in _p.__dict__.items() if not k.startswith('__')})

PAITON_NATIVE = _p.NativeExperts          # 非 3-bit 层退回 Paiton 原生（本模型用不到）

from .fnx_experts import make_experts as NativeExperts  # noqa: E402,F401

print('[r4ov] moe_native overlaid: NativeExperts -> fnx_experts.make_experts (Paiton 热池 + A2 冷专家)',
      file=sys.stderr, flush=True)

# R4-4b: 自适应驻留需要"每个解码步一次、在图外"的边界。装不上只影响驻留，不影响服务（仪表类原则）。
try:
    from . import fnx_experts as _fx
    _fx.install_step_hook()
except Exception as _e:                   # noqa: BLE001
    print(f'[r4ov] step hook install failed: {_e!r}', file=sys.stderr, flush=True)
