"""R7-1：运行期拒答方向消融（abliteration，权重不动）。只在 PAITON_FN_ABL=1 时由 zzzzzzz_paiton_abl.pth 引导加载。

做法（设计 A，“投影所有写入者”）：替换 vllm/models/qwen4_exp/amd/model.py 的 Qwen4ExpDecoderLayer.forward（:274-327，
源码哈希锁定），在 4 类写入残差流的地方做秩 1 投影 b ← b − s·(b·u)u（每路流共用 2560 维方向 u；10240 宽的写入按 4 × 2560 做）：
  layer 0 入口的 H（= 嵌入复制 4 份，model.py:488-489）、layer 1 的 PLE 输出（model.py:297）、每层 attn/GDN 输出（:313-318）、
  每层 MoE 输出（:326，= routed + σ·共享专家）。最终 mixer 读到的是第 47 层（已投影的）MoE 输出，所以不用另外处理。
  u 全局、s 全 1 时，每个读点看到的 H 都与 u 正交（= Arditi 式全程消融）；强度可按（层，attn|moe）分开 = heretic 式剖面；
  attn 强度全 0 = 设计 B（只投 MoE 输出）。
数值：点积 fp32，回写 bf16；强度为 0（或该元素的修正量为 0）时原样返回输入的比特（torch.where），所以 s=0 与“没装”逐位相同
  （例外：输入含 inf/NaN 时 0·inf=NaN，会把 inf 变成 NaN —— 正常激活不会出现）。
图：投影与捕获都是注册的自定义算子（vllm::abl_proj / vllm::abl_cap），方向 / 强度 / 捕获都在常驻显存缓冲里（注册成各层 buffer）；
  图里只有地址。改强度 = 在步边界（图外）往缓冲里 copy_，不重新捕获；被追踪的代码里没有任何依赖强度的 Python 分支。
运行期切换：PAITON_FN_ABL_CTL=<json>（格式见 abl_spec.py）；每步开头看 mtime，变了就读、校验、写缓冲、写 <ctl>.applied。
捕获（W1）：PAITON_FN_ABL_CAPTURE=<目录>。每层在 attn 读之前、MoE 读之前各把“最后一个提示位置”的物化 H（[10240]）拷进常驻缓冲
  （行号由步边界写进一个设备标量，图内 clamp）；单请求、整段 prefill 的步结束后在图外读出，存 cap-NNNNNN.npz。图模式可用，不需要 eager。
安装前检查（任何一条不满足 → 大声报错并拒绝安装；默认 PAITON_FN_ABL_STRICT=1 直接抛异常让引擎起不来，绝不半装）：
  原 forward 源码哈希、TP=1、PP=1、MOE_FIN 未开、没有被推迟的 o_proj（fn_defer）/ MoE 融合（fn_in_moe*）、48 层、hc=4、hidden=2560、
  只有 layer 1 有 PLE；追踪时每个写入者必须是 bf16 [..., 2560]（attn_out 物化的证据）；运行时每次前向必须恰好执行 98 次投影。

== 0.8.7（vStra820RR，r15 分支 work/r15/abl/）：支持被推迟的 o_proj（PAITON_FN_HC_FUSE=1）==
HC_FUSE=1 时插件把 attn/GDN 的 o_proj/out_proj 推迟（fn_defer）：模块返回未投影的输入 x [m, ks]（ks=6144），
投影 W·x 在下一处 HC 融合核 paiton_fn_hc_cmix_row 里和 combine+mix 一起做，2560 维的 attn_out 根本不物化。
做法：在 x 上做等价的秩 1 修正，融合核不动：
    x' = x − s·(x·v)·w，   v = Wᵀu，   W·w = u（w 取最小范数解 Wᵀ(WWᵀ)⁻¹u）
    ⇒ W·x' = W·x − s·(W·x·u)·u = b − s·(b·u)·u    （与原设计对物化的 b 做投影在实数上完全相同）
W 是融合核实际用的权重（fp8/int6 反量化后）：起服务时（load_model 结束、分配 KV 之前）用插件自己的 row 算子
paiton_fn_row_native 对单位阵做前向量出来（W8A16：x 保持 bf16，输出 = 反量化权重的 bf16 值），每层解一次 2560 维线性方程；
方向文件变了在步边界重量。每层再用真实 row 算子拿随机 x 自检（W·x' 对 b − s(b·u)u 的相对误差、投影后残余 |b'·u|/|b·u|）。
x' 回写 bf16 的舍入误差与 x 自身的 bf16 舍入同量级。没被推迟的层照旧对物化的 attn_out 投影。
算子：秩 1 更新统一为一个 Triton 核（每行一个程序：先点积、再写 x − c·w；失败或 PAITON_FN_ABL_TRITON=0 时退回 torch 分块实现）；
  修正量为 0 的元素原样写 x 的比特（含 −0，s=0 逐位等于 x）。图外（>16 行的 prefill）该槽位强度为 0 时只拷贝（主机侧镜像 HOST_S，
  捕获 CUDA graph 时不走这条捷径，保证图里总有完整算子，运行中改强度仍生效）。
"""
import hashlib
import importlib.abc
import importlib.util
import inspect
import json
import os
import sys
import threading
import time

import torch

H = 2560
HC = 4
N_LAYERS = 48
N_SLOTS = 2 * N_LAYERS + 2
SLOT_EMB, SLOT_PLE = 2 * N_LAYERS, 2 * N_LAYERS + 1
PER_FORWARD = 2 * N_LAYERS + 2               # 每次完整前向应执行的投影次数（98）
EXPECT_FWD_SHA = 'aa93247aa1c24019578a0c626fde4196ba0f8344d72899521d3d52fdcd0ec41c'   # 镜像 20261017-r1 的原 forward
CHUNK = int(os.environ.get('PAITON_FN_ABL_CHUNK', '2048'))   # 算子内部按行分块，限制 fp32 临时显存

ENV = os.environ
CAP_DIR = ENV.get('PAITON_FN_ABL_CAPTURE', '')
CTL = ENV.get('PAITON_FN_ABL_CTL', '')
STRICT = ENV.get('PAITON_FN_ABL_STRICT', '1') == '1'
LM_ROWS = int(ENV.get('PAITON_FN_R4_LM_ROWS', '4096') or 4096)

PROBE_ROWS = int(ENV.get('PAITON_FN_ABL_PROBE_ROWS', '64'))   # 量 W 时单位阵每批行数上限；实际再取插件 GEMV 上限（见 _probe_rows）
USE_TRITON = ENV.get('PAITON_FN_ABL_TRITON', '1') == '1'

_ORIG = {}
_N = {'proj': 0, 'cap': 0, 'steps': 0, 'last_check': 0, 'refused': None, 'installed': False, 'writer_ok': None}
HOST_S = {}                                   # 强度缓冲 data_ptr → 主机侧的值（只用于图外强度 0 的捷径）
_TRI = {'k': None, 'err': None}
ST = {}                                       # 设备缓冲：U[k] [2560] f32、S[k] [1] f32（k = 98 个槽位，各自独立的张量，互不别名），
#                                               CAP[(0|1, l)] [10240] f32，IDX [1] i64（所有层共用同一个张量）
_LOCK = threading.Lock()


def _log(*a):
    print('[abl]', *a, file=sys.stderr, flush=True)


class Refused(RuntimeError):
    pass


def _refuse(msg):
    """拒绝安装：恢复原 forward，记下原因；STRICT 时抛出（引擎起不来，窗口脚本会看到）。"""
    _N['refused'] = msg
    _log('!!! [abl] REFUSED：%s' % msg)
    try:
        M = sys.modules.get('vllm.models.qwen4_exp.amd.model')
        if M is not None and 'fwd' in _ORIG:
            M.Qwen4ExpDecoderLayer.forward = _ORIG['fwd']
    except Exception:                                # noqa: BLE001
        pass
    if STRICT:
        raise Refused(msg)


# ---------------------------------------------------------------- 算子本体（图外 = 每次执行；图内 = 只在捕获时执行一次）
def _triton_kernel():
    """秩 1 更新的 Triton 核（懒编译；不可用时返回 None → torch 实现）。每行一个程序：c = s·Σ x·v，再写 x − c·w（fp32 算、bf16 存）。"""
    if _TRI['k'] is not None or _TRI['err'] is not None:
        return _TRI['k']
    if not USE_TRITON:
        _TRI['err'] = 'PAITON_FN_ABL_TRITON=0'
        return None
    try:
        import triton
        import triton.language as tl

        @triton.jit
        def _abl_rank1(X, V, W, S, O, K, BLOCK: tl.constexpr):
            row = tl.program_id(0).to(tl.int64)
            offs = tl.arange(0, BLOCK)
            xb = X + row * K
            ob = O + row * K
            acc = tl.zeros([BLOCK], dtype=tl.float32)
            for k0 in range(0, K, BLOCK):
                msk = (k0 + offs) < K
                xv = tl.load(xb + k0 + offs, mask=msk, other=0.0).to(tl.float32)
                vv = tl.load(V + k0 + offs, mask=msk, other=0.0)
                acc += xv * vv
            c = tl.sum(acc, axis=0) * tl.load(S)
            for k0 in range(0, K, BLOCK):
                msk = (k0 + offs) < K
                xr = tl.load(xb + k0 + offs, mask=msk, other=0.0)
                wv = tl.load(W + k0 + offs, mask=msk, other=0.0)
                d = c * wv
                y = (xr.to(tl.float32) - d).to(tl.bfloat16, fp_downcast_rounding='rtne')
                tl.store(ob + k0 + offs, tl.where(d == 0.0, xr, y), mask=msk)   # 修正量 0 → 原比特（含 −0）
        _TRI['k'] = _abl_rank1
        _log('秩 1 算子：Triton')
    except Exception as e:                           # noqa: BLE001
        _TRI['err'] = repr(e)[:200]
        _log('秩 1 算子：Triton 不可用（%s），用 torch 分块实现' % _TRI['err'])
    return _TRI['k']


def _rank1_torch(x, v, w, s, out):
    m = x.shape[0]
    for a in range(0, m, CHUNK):
        b = min(m, a + CHUNK)
        xs = x[a:b]
        xf = xs.float()
        d = torch.outer(torch.mv(xf, v) * s, w)          # fp32 [rows, K]
        y = (xf - d).to(x.dtype)
        torch.where(d == 0, xs, y, out=out[a:b])         # 修正量 0 → 原比特（与发布版逐位相同的语义）


def _rank1(x, v, w, s, out):
    """out = x − s·(x·v)·w，按行；x/out bf16 [M, K] 连续，v/w f32 [K]，s f32 [1]。修正量为 0 的元素原样拷 x 的比特（s=0 逐位等于 x）。"""
    _N['proj'] += 1
    m = x.shape[0]
    if m == 0:
        return
    if HOST_S.get(s.data_ptr()) == 0.0 and not (x.is_cuda and torch.cuda.is_current_stream_capturing()):
        out.copy_(x)                                     # 图外强度 0：只拷贝（与完整计算逐位相同）
        return
    k = _triton_kernel() if x.is_cuda else None
    if k is not None and not _TRI.get('checked') and not torch.cuda.is_current_stream_capturing():
        _triton_first(k, x, v, w, s, out)                # 第一次（图外）：与 torch 实现比对，不行就永久退回 torch
        return
    if k is not None:
        k[(m,)](x, v, w, s, out, x.shape[1], BLOCK=1024, num_warps=4)
    else:
        _rank1_torch(x, v, w, s, out)


def _triton_first(k, x, v, w, s, out):
    ref = torch.empty_like(out)
    _rank1_torch(x, v, w, s, ref)
    try:
        k[(x.shape[0],)](x, v, w, s, out, x.shape[1], BLOCK=1024, num_warps=4)
        a, b = out.float(), ref.float()
        diff = (a - b).abs()
        big = int((diff > b.abs().clamp_min(1e-30) * 2.0 ** -7).sum())
        nd = int((out.view(torch.int16) != ref.view(torch.int16)).sum())
        ok = big == 0 and nd <= out.numel() * 0.01
        _TRI['checked'] = True
        _TRI['first'] = '%d 行×%d：与 torch 不同元素 %d / %d，超 1 ulp %d' % (x.shape[0], x.shape[1], nd, out.numel(), big)
        if ok:
            _log('秩 1 算子 Triton 首次比对通过（%s）' % _TRI['first'])
            return
        _log('!!! [abl] Triton 秩 1 与 torch 不符（%s）→ 改用 torch 实现' % _TRI['first'])
    except Exception as e:                               # noqa: BLE001
        _TRI['checked'] = True
        _log('!!! [abl] Triton 秩 1 首次运行失败（%r）→ 改用 torch 实现' % (e,))
    _TRI['k'] = None
    _TRI['err'] = 'Triton 首次比对/运行失败'
    out.copy_(ref)


def _proj_impl(x: torch.Tensor, u: torch.Tensor, s: torch.Tensor, out: torch.Tensor) -> None:
    """out = x − s·(x·u)u，按行；x/out bf16 [M, 2560]，u f32 [2560]（单位向量），s f32 [1]。"""
    _rank1(x, u, u, s, out)


def _proj_fake(x: torch.Tensor, u: torch.Tensor, s: torch.Tensor, out: torch.Tensor) -> None:
    return None


def _projd_impl(x: torch.Tensor, v: torch.Tensor, w: torch.Tensor, s: torch.Tensor, out: torch.Tensor) -> None:
    """推迟的 o_proj：out = x − s·(x·v)·w；x/out bf16 [M, ks]（o_proj 的输入），v/w f32 [ks]。"""
    _rank1(x, v, w, s, out)


def _projd_fake(x: torch.Tensor, v: torch.Tensor, w: torch.Tensor, s: torch.Tensor, out: torch.Tensor) -> None:
    return None


def _cap_impl(h: torch.Tensor, idx: torch.Tensor, dst: torch.Tensor) -> None:
    """dst[10240] f32 ← h[clamp(idx, 0, T−1)]（h bf16 [T, 10240]）。"""
    _N['cap'] += 1
    t = h.shape[0]
    if t == 0:
        return
    i = idx.clamp(0, t - 1)
    dst.copy_(h.index_select(0, i).reshape(-1).float())


def _cap_fake(h: torch.Tensor, idx: torch.Tensor, dst: torch.Tensor) -> None:
    return None


OPS = {'proj': _proj_impl, 'projd': _projd_impl, 'cap': _cap_impl}   # 生产里换成 torch.ops.vllm.*（自测里直接用 Python 实现）


def _register_ops():
    from vllm.utils.torch_utils import direct_register_custom_op
    direct_register_custom_op(op_name='abl_proj', op_func=_proj_impl, mutates_args=['out'], fake_impl=_proj_fake)
    direct_register_custom_op(op_name='abl_projd', op_func=_projd_impl, mutates_args=['out'], fake_impl=_projd_fake)
    direct_register_custom_op(op_name='abl_cap', op_func=_cap_impl, mutates_args=['dst'], fake_impl=_cap_fake)
    OPS['proj'] = torch.ops.vllm.abl_proj
    OPS['projd'] = torch.ops.vllm.abl_projd
    OPS['cap'] = torch.ops.vllm.abl_cap


# ---------------------------------------------------------------- 被追踪的代码（只依赖形状 / dtype / 模块属性，不依赖强度的值）
def _proj(b, u, s):
    if b.dtype != torch.bfloat16 or b.shape[-1] % H != 0:
        raise RuntimeError('[abl] 写入者不是 bf16 [..., k·2560]：dtype=%s shape=%s' % (b.dtype, tuple(b.shape)))
    x = b.reshape(-1, H).contiguous()
    out = torch.empty_like(x)
    OPS['proj'](x, u, s, out)
    return out.reshape(b.shape)


def _projd(x, v, w, s):
    """推迟的 o_proj：对 o_proj 的输入 x [..., ks] 做等价修正（见文件头）。"""
    if x.dtype != torch.bfloat16 or x.shape[-1] != v.shape[0]:
        raise RuntimeError('[abl] 推迟的 o_proj 输入不是 bf16 [..., %d]：dtype=%s shape=%s' % (v.shape[0], x.dtype, tuple(x.shape)))
    x2 = x.reshape(-1, x.shape[-1]).contiguous()
    out = torch.empty_like(x2)
    OPS['projd'](x2, v, w, s, out)
    return out.reshape(x.shape)


def _deferred_row(layer):
    """该层 attn/GDN 的 o_proj 是否被推迟到 mlp_hyper_connection 的融合核（hc_native._wire_fuse + trunk_native fn_defer）。"""
    row = layer.mlp_hyper_connection.__dict__.get('fn_in_row')
    return row if (row is not None and getattr(row, 'fn_defer', False)) else None


def _check_writer(b, what):
    if b.shape[-1] != H:
        raise RuntimeError('[abl] %s 的最后一维是 %d（不是 2560）：o_proj 输出没有物化（HC_FUSE 推迟？）' % (what, b.shape[-1]))
    return b


def abl_forward(self, hidden_states, prev_block_output, prev_injection, positions, *,
                input_ids, query_start_loc, ngram_context):
    """amd/model.py:274-327 的逐行拷贝 + 4 处投影 + 可选捕获。没有 _abl_li 的层（MTP 草稿层）走原 forward。"""
    li = getattr(self, '_abl_li', None)
    if li is None:
        return _ORIG['fwd'](self, hidden_states, prev_block_output, prev_injection, positions,
                            input_ids=input_ids, query_start_loc=query_start_loc, ngram_context=ngram_context)
    attn_hc = self.attn_hyper_connection
    if li == 0:
        if prev_block_output is not None:
            raise RuntimeError('[abl] layer 0 不应有待合并的块输出')
        hidden_states = _proj(hidden_states, self._abl_u_emb, self._abl_s_emb)      # 嵌入（4 路相同）
    if self.ple is not None:
        if prev_block_output is not None and prev_injection is not None:
            hidden_states = attn_hc.combine(hidden_states, prev_block_output, prev_injection)
            prev_block_output = prev_injection = None
        if input_ids is None or query_start_loc is None or ngram_context is None:
            raise RuntimeError("PLE inputs were not prepared")
        hidden_states = hidden_states + _proj(self.ple(hidden_states, input_ids, query_start_loc, ngram_context),
                                              self._abl_u_ple, self._abl_s_ple)
    if prev_block_output is not None and prev_injection is not None:
        hidden_states, block_input, injection = attn_hc.combine_and_mix(hidden_states, prev_block_output, prev_injection)
    else:
        hidden_states, block_input, injection = attn_hc.mix(hidden_states)
    if self._abl_cap:
        OPS['cap'](hidden_states, self._abl_idx, self._abl_cap_attn)
    if self.layer_type == "linear_attention":
        attn_out = self.linear_attn(hidden_states=block_input)
    elif self.layer_type == "full_attention":
        attn_out = self.self_attn(hidden_states=block_input, positions=positions)
    else:
        raise ValueError("Invalid layer_type")
    if _deferred_row(self) is not None:                  # 0.8.7：o_proj 被推迟 → attn_out 是 o_proj 的输入 [m, ks]
        attn_out = _projd(attn_out, self._abl_v_attn, self._abl_w_attn, self._abl_s_attn)
    else:
        attn_out = _proj(_check_writer(attn_out, 'attn_out'), self._abl_u_attn, self._abl_s_attn)
    mlp_hc = self.mlp_hyper_connection
    hidden_states, block_input, injection = mlp_hc.combine_and_mix(hidden_states, attn_out, injection)
    if self._abl_cap:
        OPS['cap'](hidden_states, self._abl_idx, self._abl_cap_moe)
    mlp_out = self.mlp(block_input)
    mlp_out = _proj(_check_writer(mlp_out, 'mlp_out'), self._abl_u_moe, self._abl_s_moe)
    return hidden_states, mlp_out, injection


# ---------------------------------------------------------------- 缓冲 / 控制
def alloc(device, capture, ks_list=None):
    """每个槽位一个独立张量（不用大张量的切片视图：避免编译器看到互相别名、且被改写的输入）。
    0.8.7：每层另有 V[l]/W[l] f32 [ks]（推迟 o_proj 用；初值 0 = 修正量 0，量出 W 之前不改变任何输出）。"""
    e0 = torch.zeros(H, dtype=torch.float32)
    e0[0] = 1.0                                          # 任意单位向量（强度 0 时无所谓）
    ST['U'] = [e0.clone().to(device) for _ in range(N_SLOTS)]
    ST['S'] = [torch.zeros(1, dtype=torch.float32, device=device) for _ in range(N_SLOTS)]
    ST['IDX'] = torch.zeros(1, dtype=torch.int64, device=device)
    ST['CAP'] = ({(k, l): torch.zeros(HC * H, dtype=torch.float32, device=device) for k in (0, 1) for l in range(N_LAYERS)}
                 if capture else None)
    ks_list = ks_list or [6144] * N_LAYERS
    ST['V'] = [torch.zeros(int(k), dtype=torch.float32, device=device) for k in ks_list]
    ST['W'] = [torch.zeros(int(k), dtype=torch.float32, device=device) for k in ks_list]
    ST['defer_sha'] = None                               # V/W 是按哪个方向（dir_sha）算的
    ST['defer_layers'] = None
    ST['defer_check'] = None
    ST['device'] = device
    ST['ctl_mtime'] = None
    ST['dir_path'] = None
    ST['applied'] = None


def bind_layer(layer, l, capture):
    """把缓冲注册成该层的 buffer（地址固定；改值 = 对这些张量就地 copy_）。嵌入槽只挂在 layer 0，PLE 槽只挂在 layer 1。"""
    U, S = ST['U'], ST['S']
    reg = lambda n, t: layer.register_buffer(n, t, persistent=False)
    reg('_abl_u_attn', U[2 * l]); reg('_abl_s_attn', S[2 * l])
    reg('_abl_u_moe', U[2 * l + 1]); reg('_abl_s_moe', S[2 * l + 1])
    reg('_abl_v_attn', ST['V'][l]); reg('_abl_w_attn', ST['W'][l])
    if l == 0:
        reg('_abl_u_emb', U[SLOT_EMB]); reg('_abl_s_emb', S[SLOT_EMB])
    if l == 1:
        reg('_abl_u_ple', U[SLOT_PLE]); reg('_abl_s_ple', S[SLOT_PLE])
    reg('_abl_idx', ST['IDX'])
    if capture:
        reg('_abl_cap_attn', ST['CAP'][(0, l)]); reg('_abl_cap_moe', ST['CAP'][(1, l)])
    layer._abl_cap = bool(capture)
    layer._abl_li = l                                    # 最后设：有它才走 abl_forward


def _load_dir(path):
    import numpy as np
    a = np.load(path, allow_pickle=False).astype(np.float64)
    if a.shape == (H,):
        a = np.tile(a[None], (N_LAYERS, 1))
    if a.shape != (N_LAYERS, H):
        raise ValueError('方向文件形状 %s（要 [2560] 或 [48, 2560]）' % (a.shape,))
    n = np.linalg.norm(a, axis=1, keepdims=True)
    if not np.all(np.isfinite(a)) or np.any(n < 1e-8):
        raise ValueError('方向文件里有非有限值或零向量')
    a = a / n
    rows = np.zeros((N_SLOTS, H), np.float32)
    for l in range(N_LAYERS):
        rows[2 * l] = rows[2 * l + 1] = a[l]
    rows[SLOT_EMB], rows[SLOT_PLE] = a[0], a[1]
    return rows, hashlib.sha256(a.astype(np.float32).tobytes()).hexdigest()[:16]


def apply_spec(spec):
    """校验 → 写缓冲（就地 copy_，地址不变）。调用方保证此时没有在飞的前向（步边界、先同步）。"""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    try:
        import abl_spec
    finally:
        sys.path.pop(0)
    res = abl_spec.resolve(spec, N_LAYERS)
    rows, dsha = _load_dir(res['dir'])
    dev = ST['device']
    if dev.type == 'cuda':
        torch.cuda.synchronize(dev)
    ru = torch.from_numpy(rows).to(dev)
    rs = torch.tensor(res['slots'], dtype=torch.float32).to(dev)
    for k in range(N_SLOTS):                             # 就地写，地址不变
        ST['U'][k].copy_(ru[k])
        ST['S'][k].copy_(rs[k:k + 1])
    if dev.type == 'cuda':
        torch.cuda.synchronize(dev)
    for k in range(N_SLOTS):
        HOST_S[ST['S'][k].data_ptr()] = float(res['slots'][k])
    ST['dir_path'] = res['dir']
    ST['applied'] = {'version': res['version'], 'dir': res['dir'], 'dir_sha': dsha, 'summary': abl_spec.summary(res),
                     'slots': res['slots']}
    if ST.get('defer_sha') is not None and ST['defer_sha'] != dsha:
        _log('方向变了（%s → %s）：推迟 o_proj 的 v/w 在下一个步边界重量；之前修正量先清 0' % (ST['defer_sha'], dsha))
        for l in range(N_LAYERS):
            ST['V'][l].zero_(); ST['W'][l].zero_()
        ST['defer_sha'] = None
    return ST['applied']


def _write_applied(extra):
    if not CTL:
        return
    rec = dict(ST.get('applied') or {}, **extra)
    rec.update(step=_N['steps'], proj_calls=_N['proj'], cap_calls=_N['cap'], when=time.strftime('%H:%M:%S'),
               writer_ok=_N['writer_ok'], defer_layers=ST.get('defer_layers'), defer_sha=ST.get('defer_sha'),
               defer_check=ST.get('defer_check'), rank1=('triton' if _TRI['k'] is not None else (_TRI['err'] or '未用')))
    tmp = CTL + '.applied.tmp'
    with open(tmp, 'w') as f:
        json.dump(rec, f, ensure_ascii=False)
    os.replace(tmp, CTL + '.applied')


def poll_ctl(force=False):
    if not CTL:
        return
    try:
        mt = os.stat(CTL).st_mtime_ns
    except FileNotFoundError:
        return
    if not force and mt == ST.get('ctl_mtime'):
        return
    ST['ctl_mtime'] = mt
    try:
        with open(CTL, encoding='utf-8') as f:
            spec = json.load(f)
        a = apply_spec(spec)
        _log('控制文件已应用：version=%s %s（dir sha %s）' % (a['version'], a['summary'], a['dir_sha']))
        _write_applied({'error': None})
    except Exception as e:                           # noqa: BLE001
        _log('!!! [abl] 控制文件不合法，保持原状态：%r' % (e,))
        _write_applied({'error': repr(e)[:300], 'rejected_mtime': mt})


# ---------------------------------------------------------------- 安装
def on_stock_model(M):
    """vllm.models.qwen4_exp.amd.model 刚导入：核对源码哈希，注册算子，替换 forward。"""
    if 'fwd' in _ORIG:
        return
    src = inspect.getsource(M.Qwen4ExpDecoderLayer.forward)
    sha = hashlib.sha256(src.encode()).hexdigest()
    if sha != EXPECT_FWD_SHA:
        return _refuse('Qwen4ExpDecoderLayer.forward 源码哈希 %s ≠ 期望 %s（镜像变了，先重新核对 abl_forward）' % (sha, EXPECT_FWD_SHA))
    if ENV.get('PAITON_FN_MOE_FIN', '0') == '1' or ENV.get('PAITON_FN_MOE_HC_FUSE', '0') == '1':
        return _refuse('PAITON_FN_MOE_FIN / MOE_HC_FUSE 开着（厂商会替换 forward / 融合 MoE 输出）')
    _register_ops()
    _ORIG['fwd'] = M.Qwen4ExpDecoderLayer.forward
    M.Qwen4ExpDecoderLayer.forward = abl_forward
    _log('forward 已替换（源码哈希核对通过）；算子 vllm::abl_proj / vllm::abl_cap 已注册')


def setup_model(model):
    """PaitonFlashNextForConditionalGeneration.load_weights 返回之后：全部检查 → 分配缓冲 → 绑到各层 → 读初始控制文件。"""
    M = sys.modules['vllm.models.qwen4_exp.amd.model']
    if _N['refused']:
        return
    try:
        from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size
        why = []
        if get_tensor_model_parallel_world_size() != 1:
            why.append('TP != 1')
        if get_pp_group().world_size != 1:
            why.append('PP != 1')
        if M.Qwen4ExpDecoderLayer.forward is not abl_forward:
            why.append('Qwen4ExpDecoderLayer.forward 被别人换掉了（%r）' % (M.Qwen4ExpDecoderLayer.forward,))
        layers = list(model.language_model.model.layers)
        if len(layers) != N_LAYERS:
            why.append('层数 %d' % len(layers))
        cfg = model.language_model.model.config
        if int(cfg.hc_count) != HC or int(cfg.hidden_size) != H:
            why.append('hc=%s hidden=%s' % (cfg.hc_count, cfg.hidden_size))
        for l, layer in enumerate(layers):
            if not isinstance(layer, M.Qwen4ExpDecoderLayer):
                why.append('layer %d 类型 %s' % (l, type(layer).__name__))
            if (layer.ple is not None) != (l == 1):
                why.append('PLE 位置不对（layer %d）' % l)
            for hc in (layer.attn_hyper_connection, layer.mlp_hyper_connection):
                if hc.__dict__.get('fn_in_moe') is not None or hc.__dict__.get('fn_in_moe_fin'):
                    why.append('layer %d 的 HC 与 MoE 融合（fn_in_moe*）' % l)
            if layer.attn_hyper_connection.__dict__.get('fn_in_row') is not None:
                why.append('layer %d 的 attn_hyper_connection 上挂着 fn_in_row（未知的融合位置）' % l)
        ks_list = []
        for l, layer in enumerate(layers):               # 0.8.7：推迟的 o_proj 允许（在 x 上做等价修正）；这里只取输入维度
            blk = getattr(layer, 'linear_attn', None) or getattr(layer, 'self_attn', None)
            row = None if blk is None else (getattr(blk, 'out_proj', None) or getattr(blk, 'o_proj', None))
            ks = getattr(row, 'input_size_per_partition', None)
            if not ks:
                why.append('layer %d 取不到 o_proj 输入维度' % l)
                ks = 0
            ks_list.append(int(ks))
        if why:
            return _refuse('；'.join(why[:6]))
        dev = torch.device('cuda', torch.cuda.current_device())
        ST['layers'] = layers
        alloc(dev, bool(CAP_DIR), ks_list)
        for l, layer in enumerate(layers):
            bind_layer(layer, l, bool(CAP_DIR))
        if CAP_DIR:
            os.makedirs(CAP_DIR, exist_ok=True)
        _N['installed'] = True
        _log('已装：%d 层、%d 个写入者槽位；o_proj 输入维度 %s；捕获=%s；控制文件=%s；严格=%s'
             % (len(layers), N_SLOTS, sorted(set(ks_list)), CAP_DIR or '关', CTL or '无（强度恒为 0）', STRICT))
        poll_ctl(force=True)
    except Refused:
        raise
    except Exception as e:                           # noqa: BLE001
        _refuse('安装时出错：%r' % (e,))


def _solve(G, u):
    """G y = u（fp64；GPU 不行就 CPU）。"""
    try:
        return torch.linalg.solve(G, u)
    except Exception as e:                               # noqa: BLE001
        _log('GPU fp64 求解失败（%r），改用 CPU' % (e,))
        return torch.linalg.solve(G.cpu(), u.cpu()).to(G.device)


def _sync(dev):
    if dev.type == 'cuda':
        torch.cuda.synchronize(dev)


def _mk_ctx(runner):
    from vllm.forward_context import create_forward_context
    return create_forward_context(None, runner.vllm_config)


def _row_apply(row, x, ctx):
    """用插件自己的 row 算子算 W·x（x bf16 [m, ks] → [m, 2560]）。"""
    from vllm.forward_context import override_forward_context
    out = torch.empty(x.shape[0], H, dtype=torch.bfloat16, device=x.device)
    with override_forward_context(ctx):
        torch.ops.vllm.paiton_fn_row_native(x.contiguous(), out, row.fn_native_name)
    return out


def defer_vw(Wt, u):
    """Wt = Wᵀ [ks, 2560] f32（第 i 行 = W 的第 i 列），u [2560] 单位向量 → v = Wᵀu、w = Wᵀ(WWᵀ)⁻¹u（W·w = u 的最小范数解）。"""
    v = Wt @ u
    G = (Wt.t() @ Wt).double()                           # 2560×2560；fp32 乘积再转 fp64，下面两步迭代修正补回精度
    w = Wt @ _solve(G, u.double()).float()
    for _ in range(2):
        r = u - Wt.t() @ w
        w = w + Wt @ _solve(G, r.double()).float()
    resid = float((Wt.t() @ w - u).norm())
    return v, w, resid


def _probe_rows(row):
    """量 W 必须走解码用的 GEMV 路径（bf16 线传、输出即反量化权重）：大批量 prefill 路径可能 fp8 线传，量出来带 fp8 误差。"""
    try:
        from paiton_vllm_plugin.flashnext.trunk_native import MAX_M, wfmt_of
        lim = int(MAX_M)
        if wfmt_of(row.fn_w_native) == 2:
            from paiton_vllm_plugin.flashnext import int6 as I6
            lim = min(lim, int(I6.gemv_max_m()))
    except Exception:                                    # noqa: BLE001
        lim = 16
    return max(1, min(PROBE_ROWS, lim))


def probe_defer(runner, why):
    """量出每个被推迟 o_proj 的实际权重 W，按当前方向写 V[l]/W[l]，并用真实 row 算子自检。调用方保证在步边界（图外、没有在飞的前向）。"""
    layers = ST['layers']
    rows = [(l, _deferred_row(layer)) for l, layer in enumerate(layers)]
    rows = [(l, r) for l, r in rows if r is not None]
    ST['defer_layers'] = [l for l, _ in rows]
    dsha = (ST.get('applied') or {}).get('dir_sha')
    if not rows:
        ST['defer_sha'] = dsha
        _log('推迟的 o_proj：0 层（%s）—— 全部走物化 attn_out 的投影' % why)
        return
    ctx = _mk_ctx(runner)
    dev = ST['device']
    _sync(dev)
    t0 = time.time()
    worst = {'resid': 0.0, 'wnorm': 0.0, 'rel': 0.0, 'left': 0.0, 'rows': 0}
    g = torch.Generator(device=dev)
    g.manual_seed(1234)
    for l, row in rows:
        ks = ST['V'][l].numel()
        Wt = torch.empty(ks, H, dtype=torch.float32, device=dev)
        pr = _probe_rows(row)
        worst['rows'] = pr
        for r0 in range(0, ks, pr):
            n = min(pr, ks - r0)
            xi = torch.zeros(n, ks, dtype=torch.bfloat16, device=dev)
            ar = torch.arange(n, device=dev)
            xi[ar, r0 + ar] = 1.0
            Wt[r0:r0 + n] = _row_apply(row, xi, ctx).float()
            del xi
        u = ST['U'][2 * l]
        v, w, resid = defer_vw(Wt, u)
        del Wt
        ST['V'][l].copy_(v)
        ST['W'][l].copy_(w)
        # 自检（真实 row 算子，强度按 1 算）：W·x' 对 b − (b·u)u；投影后残余 |b'·u| / |b·u|
        x = (torch.randn(8, ks, generator=g, device=dev) * 0.5).to(torch.bfloat16)
        b = _row_apply(row, x, ctx).float()
        one = torch.ones(1, dtype=torch.float32, device=dev)
        xp = torch.empty_like(x)
        _rank1_torch(x, ST['V'][l], ST['W'][l], one, xp)
        bp = _row_apply(row, xp, ctx).float()
        tgt = b - torch.outer(b @ u, u)
        rel = float((bp - tgt).norm() / b.norm().clamp_min(1e-30))
        left = float((bp @ u).abs().sum() / (b @ u).abs().sum().clamp_min(1e-30))
        for k, val in (('resid', resid), ('wnorm', float(w.norm())), ('rel', rel), ('left', left)):
            worst[k] = max(worst[k], val)
    _sync(dev)
    ST['defer_sha'] = dsha
    ST['defer_check'] = {k: float('%.3g' % v) for k, v in worst.items()}
    _log('推迟的 o_proj：%d 层（%s，%.1f s，每批 %d 行）已量出 W、写好 v/w；自检最坏：解残差 %.2e、|w| %.3g、W·x\' 相对误差 %.2e、'
         '投影后残余 |b\'·u|/|b·u| %.2e（方向 %s）' % (len(rows), why, time.time() - t0, worst['rows'], worst['resid'], worst['wnorm'],
                                                   worst['rel'], worst['left'], dsha))
    if not (worst['rel'] < 0.05 and worst['left'] < 0.05 and worst['resid'] < 1e-3):
        raise RuntimeError('[abl] 推迟 o_proj 自检不过：%r' % (ST['defer_check'],))


def on_plugin_model(PM):
    cls = PM.PaitonFlashNextForConditionalGeneration
    if getattr(cls.load_weights, '_abl', False):
        return
    orig = cls.load_weights

    def load_weights(self, weights):
        r = orig(self, weights)
        setup_model(self)
        return r
    load_weights._abl = True
    cls.load_weights = load_weights
    _log('load_weights 钩子已装')


def _save_capture(so):
    nst = dict(getattr(so, 'num_scheduled_tokens', {}) or {})
    if len(nst) != 1:
        return
    rid, n = next(iter(nst.items()))
    new = [r for r in (getattr(so, 'scheduled_new_reqs', None) or []) if r.req_id == rid]
    if not new:
        return
    ids = list(new[0].prompt_token_ids or [])
    if n != len(ids) or n < 2:
        _log('捕获跳过：%s 这一步 %d 行 ≠ 提示 %d 个 token（分块 prefill？）' % (rid, n, len(ids)))
        return
    if n > LM_ROWS:
        _log('捕获跳过：%s 有 %d 个 token > 按层分段长度 %d' % (rid, n, LM_ROWS))
        return
    import numpy as np
    torch.cuda.synchronize(ST['device'])
    cap = ST['CAP']
    arr = torch.stack([torch.stack([cap[(k, l)] for l in range(N_LAYERS)]) for k in (0, 1)]).cpu().numpy()
    seq = ST.setdefault('cap_seq', 0)
    ST['cap_seq'] = seq + 1
    p = os.path.join(CAP_DIR, 'cap-%06d.npz' % seq)
    tmp = p + '.tmp.npz'
    np.savez(tmp, pre_attn=arr[0], pre_moe=arr[1], n=np.int64(n), req_id=np.array(rid),
             last_ids=np.array(ids[-12:], dtype=np.int64))
    os.replace(tmp, p)
    side = {'file': os.path.basename(p), 'seq': seq, 'req_id': rid, 'n': int(n), 'last_ids': [int(x) for x in ids[-12:]],
            'step': _N['steps']}
    with open(p[:-4] + '.json.tmp', 'w') as f:
        json.dump(side, f)
    os.replace(p[:-4] + '.json.tmp', p[:-4] + '.json')     # 宿主上的驱动只读这个（宿主 python 没有 numpy）


def on_runner(MR):
    cls = MR.GPUModelRunner
    if getattr(cls, '_abl_hooked', False):
        return
    orig = cls.execute_model
    orig_load = cls.load_model

    def load_model(self, *a, **kw):
        r = orig_load(self, *a, **kw)
        if _N['installed'] and not _N['refused']:
            try:
                probe_defer(self, 'load_model 之后')
            except Exception as e:                   # noqa: BLE001
                _refuse('推迟 o_proj 量权重 / 自检失败：%r' % (e,))
        return r
    cls.load_model = load_model

    def execute_model(self, scheduler_output, *a, **kw):
        dummy = kw.get('dummy_run', a[1] if len(a) > 1 else False)
        live = _N['installed'] and scheduler_output is not None and not dummy
        ntok = int(getattr(scheduler_output, 'total_num_scheduled_tokens', 0) or 0) if live else 0
        if live:
            _N['steps'] += 1
            try:
                poll_ctl()
                if _N['steps'] <= 8 and ST.get('layers') is not None:     # 前 8 步复核：推迟是否在 load_model 之后才生效
                    cur = [l for l, layer in enumerate(ST['layers']) if _deferred_row(layer) is not None]
                    if _N['steps'] == 1:
                        _log('首个请求前复核：推迟的 o_proj %d 层（load_model 之后量过的 %s 层）' % (len(cur), len(ST.get('defer_layers') or [])))
                    if cur != ST.get('defer_layers'):
                        _log('推迟的 o_proj 层变了（%s → %s）：重量 v/w' % (ST.get('defer_layers'), cur))
                        ST['defer_sha'] = None
                if ST.get('applied') and ST.get('defer_sha') != ST['applied'].get('dir_sha'):
                    try:
                        probe_defer(self, '步边界（方向变了）')
                    except Exception as e:           # noqa: BLE001
                        for l in range(N_LAYERS):     # 量不出来就让推迟层的修正量保持 0（= 这些层的 attn 不消融），大声报
                            ST['V'][l].zero_(); ST['W'][l].zero_()
                        ST['defer_sha'] = ST['applied'].get('dir_sha')
                        _log('!!! [abl] 推迟 o_proj 重量失败，推迟层的 attn 消融暂停：%r' % (e,))
                    _write_applied({})
                if ST.get('CAP') is not None:
                    ST['IDX'].fill_(max(ntok - 1, 0))
                    torch.cuda.synchronize(ST['device'])     # 只在捕获模式：保证前向读到的是这一步的行号
            except Exception as e:                   # noqa: BLE001
                _log('!!! [abl] 步边界出错：%r' % (e,))
        p0 = _N['proj']
        r = orig(self, scheduler_output, *a, **kw)
        if live:
            dp = _N['proj'] - p0
            if ntok > 16 and _N['writer_ok'] is None:           # >16 行不走 CUDA graph → 算子本体每次都执行
                if dp > 0 and dp % PER_FORWARD == 0:
                    _N['writer_ok'] = True
                    _log('写入者核对通过：%d 行的前向执行了 %d 次投影（= %d × %d）' % (ntok, dp, dp // PER_FORWARD, PER_FORWARD))
                else:
                    _N['writer_ok'] = False
                    _log('!!! [abl] 写入者核对失败：%d 行的前向执行了 %d 次投影（应为 %d 的正整数倍）—— 编译产物里可能没有 abl 算子（旧编译缓存？）'
                         % (ntok, dp, PER_FORWARD))
                _write_applied({})
            if ST.get('CAP') is not None:
                try:
                    _save_capture(scheduler_output)
                except Exception as e:               # noqa: BLE001
                    _log('!!! [abl] 捕获保存失败：%r' % (e,))
            if _N['steps'] % 2000 == 0:
                _log('状态：第 %d 步，投影算子执行 %d 次，捕获 %d 次' % (_N['steps'], _N['proj'], _N['cap']))
        return r
    cls.execute_model = execute_model
    cls._abl_hooked = True
    _log('execute_model 步边界钩子、load_model 量权重钩子已装')


HOOKS = {
    'vllm.models.qwen4_exp.amd.model': on_stock_model,
    'paiton_vllm_plugin.flashnext.model': on_plugin_model,
    'vllm.v1.worker.gpu.model_runner': on_runner,
}


class _PostImportFinder(importlib.abc.MetaPathFinder):
    """目标模块执行完之后调用钩子（不改模块源码）。"""

    _busy = threading.local()

    def find_spec(self, name, path=None, target=None):
        if name not in HOOKS:
            return None
        # 0.8.7：重入保护。r8_park 也装了同样写法的导入后查找器、也挂 vllm.v1.worker.gpu.model_runner：
        # 两个查找器各自遍历 sys.meta_path 时会互相调用对方 → 无限递归（W1 s8a ABLb RecursionError）。
        # 同一模块名正在本查找器里查找时直接返回 None，让对方继续找真正的加载器；两边的 exec_module 包装都还会装上。
        busy = getattr(self._busy, 'names', None)
        if busy is None:
            busy = self._busy.names = set()
        if name in busy:
            return None
        busy.add(name)
        try:
            for f in sys.meta_path:
                if f is self or not hasattr(f, 'find_spec'):
                    continue
                spec = f.find_spec(name, path, target)
                if spec is not None and spec.loader is not None:
                    break
            else:
                return None
        finally:
            busy.discard(name)
        loader = spec.loader
        orig_exec = loader.exec_module             # 每个模块一个 loader 实例：只包它的 exec_module，其余方法不动

        def exec_module(module):
            orig_exec(module)
            HOOKS[name](module)
        loader.exec_module = exec_module
        return spec


def bootstrap():
    if ENV.get('PAITON_FN_ABL', '0') != '1':
        return
    if any(isinstance(f, _PostImportFinder) for f in sys.meta_path):
        return
    sys.meta_path.insert(0, _PostImportFinder())
    for name, fn in HOOKS.items():                   # 已经导入过的（一般不会）直接补装
        if name in sys.modules:
            fn(sys.modules[name])
    _log('bootstrap OK（pid %d，ctl=%s，capture=%s）' % (os.getpid(), CTL or '-', CAP_DIR or '-'))
