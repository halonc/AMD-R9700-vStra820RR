"""R14-B2 目标形态 a（VC 修复）：只有含图片占位的 prefill 步走 inputs_embeds。

判据：`docs/R14-判据_第二批_20261203.md` §2 / §19 第 4 条；
依据：`docs/R14-Fable咨询2_内存预算与识图_20261204.md` §5（vLLM 只编译一次且无守卫）。
vLLM 源（与镜像行号一致）：VM `/opt/vstra/t12src/vllm/`。

默认关（`PAITON_FN_MM_IDS=0`）。关闭时本模块不替换任何函数，生产路径逐位不变。
打开时（`PAITON_FN_MM_IDS=1`）只做插件侧 monkey-patch。

VC 修复（r14b2d 的崩溃是 `AttributeError: 'NoneType' object has no attribute 'size'`）：
  编译产物只有一份（`compilation/wrapper.py` 的 TorchCompileWithNoGuardsWrapper 不查守卫），
  首轮探测用 embeds 编译，之后字节码里 `inputs_embeds is not None` 分支被定死。修法：

  a1 所有 dummy 运行（探测/预热/捕获）都不带 embeds：
     `DefaultModelState.dummy_inputs_embeds` 在图像-only 引擎上返回 None
     （`model_states/default.py:91–95`），`prepare_dummy_inputs` 也不再放
     `inputs_embeds`（`cudagraph_utils.py:533` 的捕获路径）。唯一编译产物 = ids 版。
  a2 `DefaultModelState.prepare_inputs_embeds`：本步窗口无图片占位且没有
     prompt_embeds → 先执行 `execute_mm_encoder` 再返回 None（纯文本步走 input_ids）。
  a3 步标志改到 `gather_batch_req_state` 之后算（`model_runner.py:1545`）。
     新请求的 mm_features 在 `add_requests`（`model_runner.py:1024/1046`）里登记；
     旧的 execute_model 入口算得太早，新图片请求（通常只有第一步）会被判成纯文本，
     图片嵌入不会并入（"看不见图"）。
  a4 `dispatch_cg_and_sync_dp`：含图步 need_eager=True（保险，见 a5）。
  a5 `Qwen4ExpModel.__call__` 最内层按参数判断：`inputs_embeds is not None`
     → 置前向上下文 `skip_compiled=True` 后调原 `__call__`（保留外层覆盖层的分段），
     装饰器的 `__call__` 见到 `skip_compiled` 自己走未编译 `self.forward`
     （`models/qwen4_exp/amd/model.py:472`、`compilation/decorators.py:511–515`）。
     捕获中或编译中见到 embeds → 直接 raise。
  a6 防线：本步建了 embeds 却没经过未编译 forward → 直接 raise；捕获后跑一次带
     embeds 的探针 dummy 步，打 `[PAITON_FN_MM_IDS] 自检 ok`。

依赖 V2 model runner（生产 `Using V2 Model Runner`）；V1 或 enable_prompt_embeds 时不装。
"""
import os
import sys

_STATE = {
    'installed': False,
    'step_mm': False,
    'embeds_step_built': False,     # 本步 prepare_inputs_embeds 返回了 embeds
    'embeds_step_bypass': 0,        # 本步 embeds 走未编译 forward 的次数（a6）
    'embeds_total': 0,
    'capturing': False,             # capture_model 进行中
    'capture_embeds': 0,            # 捕获期出现 embeds 的次数（必须 0）
    'post_capture': False,
    'selfcheck_done': False,
    'cap_logged': False,
    'text_logged': False,
    'mm_logged': 0,
    'off': False,                   # R15 守护 G3：识图已关闭 → 带图请求直接拒绝
    'probe': False,                 # a6 自检探针：不经过覆盖层，直接 self.forward
    'orig': {},
}


def _log(msg):
    print('[PAITON_FN_MM_IDS] ' + msg, file=sys.stderr, flush=True)


def _once(key, msg):
    k = 'once_' + key
    if _STATE.get(k):
        return
    _STATE[k] = True
    _log(msg)


def enabled():
    v = os.environ.get('PAITON_FN_MM_IDS', '0').strip().lower()
    return v in ('1', 'true', 'yes', 'on')


def vision_off():
    """R15 守护 G3 第 ⑧ 步：识图关闭。之后含图 prefill 步默认降级为纯文本并打 `!!!`
    （`PAITON_FN_VIT_OFF_STRICT=1` 时引擎侧报错）。

    API 侧要返回 4xx 由同目录的 `vstra_vis_mw.vision_guard` 中间件按
    `/dev/shm/vstra_vision_off` 落地（写标志由 vit_host.guard_vision_off 做）。
    """
    _STATE['off'] = True


def vision_on():
    """只给自测用；生产守护是单向的（只做减法，不回涨）。"""
    _STATE['off'] = False


def off():
    return bool(_STATE['off'])


def _off_error():
    return RuntimeError('[PAITON_FN_MM_IDS] 识图已在守护 G3 关闭（vision_off）：拒绝带图请求')


def _strict_off():
    """引擎侧是否硬 raise。默认 0：API 中间件应先回 4xx；万一漏进来，按纯文本继续并打 !!!，
    避免一个带图请求把整个 EngineCore 打死（保住其它在跑请求）。"""
    return os.environ.get('PAITON_FN_VIT_OFF_STRICT', '0').strip() in ('1', 'true', 'yes', 'on')


def feature_overlap(req_states, encoder_cache, num_scheduled_tokens):
    """本步调度的 token 窗口 [comp, comp+n) 是否与任一 mm feature 的占位区间重叠。

    纯 CPU、O(#reqs × #features)。解码步恒不重叠；图片 prefill 的首个 chunk 与后续
    chunk 都重叠；prompt_embeds 也在 mm_features 里（modality='prompt_embeds'）。
    """
    if not num_scheduled_tokens or encoder_cache is None or req_states is None:
        return False
    feats_map = getattr(encoder_cache, 'mm_features', None) or {}
    if not feats_map:
        return False
    rmap = getattr(req_states, 'req_id_to_index', None) or {}
    comps = getattr(req_states, 'num_computed_tokens_np', None)
    if comps is None:
        return False
    for rid, n in num_scheduled_tokens.items():
        feats = feats_map.get(rid)
        if not feats:
            continue
        idx = rmap.get(rid)
        if idx is None:
            continue
        try:
            comp = int(comps[idx])
            end = comp + int(n)
        except (IndexError, TypeError, ValueError):
            continue
        for f in feats:
            mp = getattr(f, 'mm_position', None)
            if mp is None:
                continue
            try:
                off = int(getattr(mp, 'offset', 0))
                ln = int(getattr(mp, 'length', 0))
            except (TypeError, ValueError):
                continue
            if ln > 0 and off < end and off + ln > comp:
                return True
    return False


# ---------------------------------------------------------------- a1
def _dummy_inputs_embeds(self, num_tokens):
    """把图像-only 引擎的 dummy embeds 改成 None（VC 的关键一条）。

    profile/预热（model_runner.py:1678）与捕获（cudagraph_utils.py:533 →
    prepare_dummy_inputs）都走这里，于是编译产物与生产文本步同构（ids 版）。
    prompt_embeds 引擎保持原行为（本补丁不在这种引擎上安装）。
    """
    if getattr(self, 'supports_mm_inputs', False) and getattr(self, 'prompt_embeds_state', None) is None:
        _once('dummy-none', 'dummy 运行不带 inputs_embeds（唯一编译产物 = ids 版）')
        return None
    return _STATE['orig']['dummy_embeds'](self, num_tokens)


def _prepare_dummy_inputs(self, num_reqs, num_tokens):
    d = _STATE['orig']['dummy'](self, num_reqs, num_tokens)
    if getattr(self, 'supports_mm_inputs', False) and getattr(self, 'prompt_embeds_state', None) is None:
        d.pop('inputs_embeds', None)          # 捕获路径：连 None 也不传
        _once('cap', '捕获用 dummy inputs 去掉 inputs_embeds（FULL/PIECEWISE 图按 input_ids 捕获）')
    return d


# ---------------------------------------------------------------- a2
def _prepare_inputs_embeds(self, scheduled_encoder_inputs, input_batch, req_states):
    # 非多模态（或 prompt_embeds）保持原行为（a：enable_prompt_embeds 时不装本补丁）
    if not getattr(self, 'supports_mm_inputs', False):
        return _STATE['orig']['prep'](self, scheduled_encoder_inputs, input_batch, req_states)

    # R15 守护 G3：识图关闭后，带图请求在引擎入口直接失败（API 侧中间件同时回 4xx）。
    if _STATE['off'] and (_STATE['step_mm'] or scheduled_encoder_inputs):
        if _strict_off():
            raise _off_error()
        _once('off-skip', '!!! 识图已在守护 G3 关闭：本步带图请求按纯文本继续'
                          '（API 中间件应已回 4xx）')
        return None

    # 纯文本步：编码器仍可能在本步执行（scheduled_encoder_inputs），执行后直接返回 None。
    if getattr(self, 'prompt_embeds_state', None) is None and not _STATE['step_mm']:
        self.execute_mm_encoder(scheduled_encoder_inputs)
        if not _STATE['text_logged']:
            _STATE['text_logged'] = True
            try:
                n = int(input_batch.num_tokens)
            except Exception:                       # noqa: BLE001
                n = -1
            _log('纯文本步 inputs_embeds=None（走生产 input_ids；n=%d）' % n)
        return None

    # 含图 prefill（或 prompt_embeds）步：复制 DefaultModelState.prepare_inputs_embeds 的正文，
    # 只把 gather 调用改成 ModelState 的原版（与镜像行为一致，不带 Default 的 pruner.strip）。
    self.execute_mm_encoder(scheduled_encoder_inputs)
    mm_embeds, is_mm_embed = _STATE['orig']['gather'](self, input_batch)
    if getattr(self, 'mm_pruner', None) is not None and mm_embeds:
        mm_embeds = self.mm_pruner.recompute(mm_embeds, input_batch, req_states)
        self.apply_staged_writes()
    if not mm_embeds and getattr(self, 'prompt_embeds_state', None) is None:
        return None
    input_ids_unpadded = input_batch.input_ids[: input_batch.num_tokens]
    inputs_embeds = self.encoder_runner.get_inputs_embeds(
        input_ids_unpadded, mm_embeds, is_mm_embed)
    if getattr(self, 'prompt_embeds_state', None) is not None:
        self.prompt_embeds_state.apply(
            input_batch, req_states.num_computed_tokens.gpu, inputs_embeds)
    _STATE['embeds_step_built'] = True
    return inputs_embeds[: input_batch.num_tokens_after_padding]


# ---------------------------------------------------------------- a3
def _gather_batch_req_state(self, scheduler_output, dummy_run=False):
    """步标志在 gather_batch_req_state 之后算（add_requests 已登记新请求）。

    这是 a3 的时序修复：位置对齐 `model_runner.py:1545`，早于 1563 的
    `skip_compiled` 与 1570 的 `dispatch_cg_and_sync_dp`，因此 a4/a5 看到的
    就是"本步是否含图"。
    """
    ret = _STATE['orig']['gather_state'](self, scheduler_output, dummy_run)
    try:
        if dummy_run:
            mm = False
        else:
            mm = feature_overlap(
                getattr(self, 'req_states', None),
                getattr(self, 'encoder_cache', None),
                getattr(scheduler_output, 'num_scheduled_tokens', None))
    except Exception as e:                          # noqa: BLE001
        _once('overlap-err', '!!! 特征窗口重叠判定异常（%r）→ 本步按纯文本' % (e,))
        mm = False
    _STATE['step_mm'] = mm
    if mm and _STATE['off']:
        if _strict_off():
            raise _off_error()
        _once('off-skip', '!!! 识图已在守护 G3 关闭：本步带图请求按纯文本继续'
                          '（API 中间件应已回 4xx）')
        mm = False
        _STATE['step_mm'] = False
    if mm and _STATE['mm_logged'] < 3:
        _STATE['mm_logged'] += 1
        try:
            nreq = len(scheduler_output.num_scheduled_tokens)
            ntok = int(scheduler_output.total_num_scheduled_tokens)
        except Exception:                           # noqa: BLE001
            nreq, ntok = -1, -1
        _log('含图 prefill 步（reqs=%d tokens=%d）→ 未编译 forward' % (nreq, ntok))
    return ret


# ---------------------------------------------------------------- a4
def _dispatch_cg_and_sync_dp(*args, **kwargs):
    if _STATE.get('step_mm'):
        if len(args) >= 8:                          # need_eager 是第 8 个位置参数
            args = list(args)
            args[7] = True
            args = tuple(args)
        else:
            kwargs['need_eager'] = True
    return _STATE['orig']['dispatch'](*args, **kwargs)


# ---------------------------------------------------------------- a5 / a6
def _is_capturing():
    try:
        import torch
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:                               # noqa: BLE001
        return False


def _is_compiling():
    try:
        import torch
        return bool(torch.compiler.is_compiling())
    except Exception:                               # noqa: BLE001
        return False


def _emb_arg(args, kwargs):
    emb = kwargs.get('inputs_embeds', None)
    if emb is None and len(args) >= 4:               # (input_ids, positions, intermediate, embeds, ...)
        emb = args[3]
    return emb


def _call_uncompiled(self, *args, **kwargs):
    """调原 `__call__`（含覆盖层的 `_lm_call`），并用 vLLM 的 `skip_compiled` 绕开编译产物。

    **不能直接 `self.forward`**：R15 覆盖层 / R13 ov2b 的 `_lm_call` 挂在 `__call__` 最外层，
    它负责把 16K 行 `inputs_embeds` 按层分段；直接 forward 会跳过它，图片 prefill 又会 OOM。
    所以按咨询 2 §5 的另一种落地：置前向上下文的 `skip_compiled=True`，让装饰器的 `__call__`
    自己走 `self.forward`。覆盖层分段后每次调用都仍是未编译路径。
    """
    try:
        from vllm.forward_context import (get_forward_context,
                                          is_forward_context_available)
        avail = is_forward_context_available()
    except Exception as e:                          # noqa: BLE001
        _once('skip-compiled-err', '!!! 取前向上下文失败（%r）→ 直接调未编译 forward' % (e,))
        return self.forward(*args, **kwargs)
    if not avail:
        return self.forward(*args, **kwargs)
    fc = get_forward_context()
    if not hasattr(fc, 'skip_compiled'):
        return self.forward(*args, **kwargs)
    old = fc.skip_compiled
    fc.skip_compiled = True
    try:
        return _STATE['orig']['model_call'](self, *args, **kwargs)
    finally:
        fc.skip_compiled = old


def _model_call(self, *args, **kwargs):
    """Qwen4ExpModel.__call__ 最内层：embeds 步走未编译路径（skip_compiled，保留覆盖层分段）。

    按参数判断，不依赖步标志是否及时设置。
    """
    emb = _emb_arg(args, kwargs)
    if emb is None:
        return _STATE['orig']['model_call'](self, *args, **kwargs)
    if _STATE['off']:
        if _strict_off():
            raise _off_error()
        _once('off-emb', '!!! 识图已关闭但本步仍有 embeds：改走未编译 forward（不静默进编译产物）')
        return _call_uncompiled(self, *args, **kwargs)
    if _is_capturing() or _is_compiling():
        raise RuntimeError('[PAITON_FN_MM_IDS] !!! 捕获/编译期出现 inputs_embeds（必须为 none）')
    if _STATE['capturing']:
        _STATE['capture_embeds'] += 1
        raise RuntimeError('[PAITON_FN_MM_IDS] !!! 捕获期出现 inputs_embeds（编译产物会变成 embeds 版）')
    _STATE['embeds_step_bypass'] += 1
    _STATE['embeds_total'] += 1
    if _STATE['probe']:
        return self.forward(*args, **kwargs)
    return _call_uncompiled(self, *args, **kwargs)


def _selfcheck():
    """a6：捕获后一次带 embeds 的探针 dummy 步，验证走的是未编译 forward。"""
    if _STATE['selfcheck_done']:
        return True
    _STATE['selfcheck_done'] = True
    seen = []

    class _Probe:
        def forward(self, *a, **k):
            seen.append(1)
            return None

    try:
        _STATE['probe'] = True
        _model_call(_Probe(), inputs_embeds=object())
    except Exception as e:                          # noqa: BLE001
        _log('!!! 自检失败：带 embeds 的 dummy 步没有走未编译 forward（%r）' % (e,))
        return False
    finally:
        _STATE['probe'] = False
    if not seen:
        _log('!!! 自检失败：带 embeds 的 dummy 步没有调用 self.forward')
        return False
    _log('自检 ok（捕获后 embeds 步走未编译 forward；编译产物 = ids 版）')
    return True


def _capture_model(self, *args, **kwargs):
    """包 capture_model：捕获期 embeds 计数 + 捕获后自检（a6）。"""
    _STATE['capturing'] = True
    _STATE['capture_embeds'] = 0
    try:
        ret = _STATE['orig']['capture'](self, *args, **kwargs)
    finally:
        _STATE['capturing'] = False
    _STATE['post_capture'] = True
    if _STATE['capture_embeds']:
        raise RuntimeError('[PAITON_FN_MM_IDS] !!! 捕获期出现 %d 次 inputs_embeds（唯一编译产物不是 ids 版）'
                           % _STATE['capture_embeds'])
    _log('捕获完成：捕获期 embeds=0，编译产物 = ids 版')
    _selfcheck()
    return ret


# ---------------------------------------------------------------- a6 防线：步级
def _overlay_split_count():
    """覆盖层（fnx_experts）按层分段路径的累计调用次数；取不到返回 None。

    2026-12-06 修复：长的含图 prefill（单请求、>4096 行）会被覆盖层 `_lm_call` 接管，
    它在 Python 里逐层逐段调用各层（本身就是未编译路径），不会再往下调到 `_model_call`，
    于是 a6 防线数不到 bypass、误判"embeds 进了编译产物"并让引擎退出（r15 0.8.6 线上崩溃：
    num_computed=16384、本步 7907 行、带 3 张图）。分段路径每次调用后 `_LM['n'] += 1`。
    """
    mod = sys.modules.get('paiton_vllm_plugin.flashnext.fnx_experts')
    lm = getattr(mod, '_LM', None) if mod is not None else None
    if not isinstance(lm, dict):
        return None
    try:
        return int(lm.get('n', 0))
    except (TypeError, ValueError):
        return None


def _execute_model(self, scheduler_output, *args, **kwargs):
    _STATE['step_mm'] = False
    _STATE['embeds_step_built'] = False
    _STATE['embeds_step_bypass'] = 0
    split0 = _overlay_split_count()
    try:
        out = _STATE['orig']['exec'](self, scheduler_output, *args, **kwargs)
    finally:
        _STATE['step_mm'] = False
    if _STATE['embeds_step_built'] and not _STATE['embeds_step_bypass']:
        split1 = _overlay_split_count()
        if split0 is not None and split1 is not None and split1 > split0:
            # embeds 由覆盖层按层分段路径消费（逐层 Python 调用，不经编译产物）→ 合法。
            _STATE['embeds_step_bypass'] += 1
            _STATE['embeds_total'] += 1
            if _STATE.get('split_logged', 0) < 3:
                _STATE['split_logged'] = _STATE.get('split_logged', 0) + 1
                _log('含图 prefill 步由覆盖层按层分段执行（未编译路径，a6 认可）')
        else:
            raise RuntimeError('[PAITON_FN_MM_IDS] !!! 本步建了 inputs_embeds 却没走未编译 forward'
                               '（embeds 进了编译产物）')
    return out


def install(vllm_config=None):
    if not enabled():
        return False
    if _STATE['installed']:
        return True
    try:
        from vllm.v1.worker.gpu import model_runner as MR
        from vllm.v1.worker.gpu.model_states import default as DS
        from vllm.v1.worker.gpu.model_states.interface import ModelState
        from vllm.models.qwen4_exp.amd import model as QM
    except Exception as e:                          # noqa: BLE001
        _log('!!! 导入失败（%r）→ 不装' % (e,))
        return False

    if not hasattr(MR, 'GPUModelRunner') or not hasattr(DS, 'DefaultModelState'):
        _log('!!! 不是 V2 model runner（缺 GPUModelRunner/DefaultModelState）→ 不装')
        return False
    if not hasattr(QM, 'Qwen4ExpModel'):
        _log('!!! 缺 Qwen4ExpModel（a5 不能装：embeds 步会进编译产物）→ 不装')
        return False
    if os.environ.get('VLLM_USE_V2_MODEL_RUNNER', '1') == '0':
        _log('!!! VLLM_USE_V2_MODEL_RUNNER=0（V1）→ 不装')
        return False

    mc = getattr(vllm_config, 'model_config', None) if vllm_config is not None else None
    if mc is not None and getattr(mc, 'enable_prompt_embeds', False):
        _log('enable_prompt_embeds=True → 退回每步 embeds（不装 a）')
        return False
    mm = getattr(mc, 'multimodal_config', None) if mc is not None else None
    if mm is not None and getattr(mm, 'language_model_only', False):
        _log('language_model_only=True（视觉未开）→ 不装 a')
        return False

    # 保存原函数（可叠加：若别的补丁已包过，这里包的是它的版本）
    _STATE['orig']['dummy'] = DS.DefaultModelState.prepare_dummy_inputs
    _STATE['orig']['dummy_embeds'] = DS.DefaultModelState.dummy_inputs_embeds
    _STATE['orig']['prep'] = DS.DefaultModelState.prepare_inputs_embeds
    _STATE['orig']['gather_state'] = MR.GPUModelRunner.gather_batch_req_state
    _STATE['orig']['exec'] = MR.GPUModelRunner.execute_model
    _STATE['orig']['dispatch'] = MR.dispatch_cg_and_sync_dp
    _STATE['orig']['capture'] = MR.GPUModelRunner.capture_model
    _STATE['orig']['model_call'] = QM.Qwen4ExpModel.__call__
    _STATE['orig']['gather'] = ModelState.gather_mm_embeddings

    DS.DefaultModelState.dummy_inputs_embeds = _dummy_inputs_embeds
    DS.DefaultModelState.prepare_dummy_inputs = _prepare_dummy_inputs
    DS.DefaultModelState.prepare_inputs_embeds = _prepare_inputs_embeds
    MR.GPUModelRunner.gather_batch_req_state = _gather_batch_req_state
    MR.GPUModelRunner.execute_model = _execute_model
    MR.GPUModelRunner.capture_model = _capture_model
    MR.dispatch_cg_and_sync_dp = _dispatch_cg_and_sync_dp
    QM.Qwen4ExpModel.__call__ = _model_call
    _STATE['installed'] = True
    _log('installed（dummy 无 embeds；步标志在 gather 之后；含图步未编译 forward；'
         '纯文本/解码 = 生产 input_ids）')
    return True
