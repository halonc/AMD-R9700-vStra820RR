"""libr4.so 的 ctypes 包装：v4 专家段 -> Paiton 槽。"""
import ctypes as C
import os

V = C.c_void_p
_LIB = None
SIZES = (1228800, 51200, 1, 614400, 30720, 1)          # Paiton 目的段每专家字节
def SIZES_V4():  # 源段（v4）每专家字节：gw, gs, ge(float), dw, ds, de(float)
    return (1228800, 51200, 4, 614400, 25600, 4)


def lib(path=None):
    path = path or os.environ.get('R4_LIB', '/opt/vstra/r4/libr4.so')
    global _LIB
    if _LIB is None:
        L = C.CDLL(path)
        L.r4_sizes.argtypes = [C.POINTER(C.c_long)]
        L.transcode_v4_to_paiton.argtypes = [C.POINTER(V), C.POINTER(C.c_long), C.POINTER(V),
                                             C.POINTER(C.c_long), C.c_int, V]
        L.transcode_v4_to_paiton.restype = C.c_int
        L.r4_build_info.restype = C.c_char_p
        _LIB = L
    return _LIB


def sizes():
    L = lib()
    out = (C.c_long * 6)()
    assert L.r4_sizes(out) == 0
    return list(out)


def transcode(src, dst, n, src_stride=None, dst_stride=None, stream=0):
    """src/dst: 各 6 个整数地址（或带 .data_ptr() 的对象），顺序：
    src = gw, gs, ge, dw, ds, de;  dst = gu_codes, gu_scales, gu_exp2, dn_codes, dn_scales, dn_exp2。"""
    L = lib()
    p = lambda x: int(x.data_ptr()) if hasattr(x, 'data_ptr') else int(x)
    ss = src_stride or list(SIZES_V4())
    ds = dst_stride or list(SIZES)
    a = (V * 6)(*[p(x) for x in src])
    b = (V * 6)(*[p(x) for x in dst])
    sa = (C.c_long * 6)(*ss)
    da = (C.c_long * 6)(*ds)
    r = L.transcode_v4_to_paiton(a, sa, b, da, int(n), V(int(stream)) if stream else None)
    if r:
        raise RuntimeError(f'transcode_v4_to_paiton: {r}')
    return 0
