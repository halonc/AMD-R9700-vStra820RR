import ctypes as C
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
import torch
from torch import nn
from .moe_order import ENABLED as ORDER, order_for
H, I = (2560, 640)
DECODE_MAX_M = 64
DECODE_VIA_PREFILL = os.environ.get('PAITON_FN_MOE_DECODE_VIA_PREFILL', '0') == '1'
PF_DOWN_FUSED = os.environ.get('PAITON_FN_MOE_PF_DOWN_FUSED', '0') == '1'
_LOCK = threading.Lock()
_MG = None
_SCRATCH = {}
_HOST_LAYERS = {}
_TOPK = {'dir': os.environ.get('PAITON_FN_DUMP_TOPK', ''), 'ms': {int(x) for x in os.environ.get('PAITON_FN_DUMP_TOPK_M', '4').split(',') if x.strip()}, 'st': {}}

def _topk_state(m):
    if m not in _TOPK['st']:
        _TOPK['st'][m] = {'order': [], 'ids': [], 'loc': [], 'done': False}
    return _TOPK['st'][m]

def _dump_topk(ex, ids, loc_map, m):
    if m not in _TOPK['ms']:
        return
    st = _topk_state(m)
    if st['done']:
        return
    if torch.cuda.is_available() and ids.is_cuda and torch.cuda.is_current_stream_capturing():
        return
    key = id(ex)
    if key in st['order']:
        _flush_topk(getattr(getattr(ex, 'nat', None), 'rank', 0), m)
        return
    if ids.is_cuda:
        torch.cuda.current_stream().synchronize()
    st['order'].append(key)
    st['ids'].append(ids.detach().cpu().clone())
    st['loc'].append(loc_map.detach().cpu().clone())

def _flush_topk(rank, m):
    import numpy as np
    st = _topk_state(m)
    d = _TOPK['dir']
    os.makedirs(d, exist_ok=True)
    ids = torch.stack(st['ids']).numpy()
    loc = torch.stack(st['loc']).numpy()
    np.save(os.path.join(d, f'topk_ids_m{m}_rank{rank}.npy'), ids)
    np.save(os.path.join(d, f'loc_map_rank{rank}.npy'), loc)
    uniq = [int(len({int(e) for e in row.reshape(-1) if lm[int(e)] >= 0})) for row, lm in zip(ids, loc)]
    print(f'[PAITON_FN_DUMP_TOPK] rank {rank}: m {m}: {ids.shape[0]} layers x {ids.shape[1]} rows x {ids.shape[2]} -> {d}; distinct LOCAL experts per layer: mean {sum(uniq) / len(uniq):.1f}, min {min(uniq)}, max {max(uniq)}', file=sys.stderr, flush=True)
    st['done'] = True

def grouped():
    global _MG
    with _LOCK:
        if _MG is None:
            root = os.environ.get('PAITON_MOE_GROUPED_PATH', '/opt/paiton/runtime/moe-grouped')
            try:
                import paiton_moe_grouped as M
            except ImportError:
                sys.path.insert(0, os.path.join(root, 'python'))
                import paiton_moe_grouped as M
            _MG = (M, M.MoeGrouped(root))
    return _MG

def kind_bytes(fmt):
    _, g = grouped()
    return [g.code_bytes(fmt['bits_gu'], 2 * I, H), g.scale_bytes(2 * I, H), g.code_bytes(fmt['bits_dn'], H, I), g.scale_bytes(H, I)]
_T6 = {}

def t6_config():
    if 'cfg' not in _T6:
        spec = os.environ.get('PAITON_FN_T6', '')
        cfg = None
        if spec:
            mode, tau, path = spec.split(':', 2)
            if mode not in ('T', 'Tlast'):
                raise ValueError(f'PAITON_FN_T6={spec!r}: mode T or Tlast')
            import numpy as np
            core = np.load(path).astype(bool)
            if core.ndim != 2 or core.shape[1] != 512:
                raise ValueError(f'PAITON_FN_T6: core map {path} has shape {core.shape}, expected [layers, 512]')
            cfg = {'mode': mode, 'variant': 1 if mode == 'T' else 2, 'tau': float(tau), 'core': core, 'path': path}
        _T6['cfg'] = cfg
    return _T6['cfg']

def t6_core_bool(layer, device):
    cfg = t6_config()
    if cfg is None or layer is None or (not 0 <= layer < cfg['core'].shape[0]):
        return None
    key = ('bool', layer, str(device))
    if key not in _T6:
        _T6[key] = torch.as_tensor(cfg['core'][layer], device=device)
    return _T6[key]

def t6_core_bits(layer, device):
    cfg = t6_config()
    if cfg is None or layer is None or (not 0 <= layer < cfg['core'].shape[0]):
        return None
    key = ('bits', layer, str(device))
    if key not in _T6:
        import numpy as np
        row = cfg['core'][layer]
        words = np.zeros(16, dtype=np.uint32)
        for e in np.nonzero(row)[0]:
            words[e >> 5] |= np.uint32(1) << np.uint32(e & 31)
        _T6[key] = torch.as_tensor(words.view(np.int32), device=device)
    return _T6[key]

def t6_route(w, ids, layer):
    core = t6_core_bool(layer, w.device)
    if core is None:
        return (w, ids)
    cfg = _T6['cfg']
    drop = ~core[ids.long()] & (w < cfg['tau'])
    if cfg['mode'] == 'Tlast':
        low = torch.zeros_like(drop).scatter_(1, w.argmin(-1, keepdim=True), True)
        drop = drop & low
    wk = w.masked_fill(drop, 0.0)
    return (torch.where(drop.any(-1, keepdim=True), wk / wk.sum(-1, keepdim=True), w), ids)

def t6_plan_ids(w, ids):
    if t6_config() is None:
        return ids
    return ids.masked_fill(w == 0, -1)

def scratch(device, max_tokens, top_k, e_loc):
    key = str(device)
    if key not in _SCRATCH:
        M, g = grouped()
        cnt = torch.zeros(max(g.counter_bytes(max(max_tokens, DECODE_MAX_M), H), 4) // 4, dtype=torch.int32, device=device)
        sync = torch.zeros(max(g.layer_sync_bytes(DECODE_MAX_M, top_k, e_loc), 4) // 4, dtype=torch.int32, device=device)
        _SCRATCH[key] = {'cnt': cnt, 'sync': sync, 'max_tokens': max_tokens}
    return _SCRATCH[key]

class NativeExperts(nn.Module):

    def __init__(self, n_local, fmt, max_tokens, top_k, tier=None):
        super().__init__()
        M, g = grouped()
        self.smode = int(fmt.get('smode', 0))
        mixed = fmt['bits_gu'] != fmt['bits_dn']
        if self.smode == 0 and fmt['group'] != 128 or (self.smode == 1 and fmt['group'] != 64) or self.smode not in (0, 1) or (mixed and (fmt['bits_gu'], fmt['bits_dn']) not in ((3, 4), (4, 5), (5, 4))):
            raise ValueError(f'native MoE: unsupported expert format {fmt}')
        if mixed and (not hasattr(M, 'fmt_down')):
            raise ValueError('native MoE: mixed-width layer needs a capsule with fmt_down (KMOE >= c0a0e2db; INT4 + INT5 down: >= dc6a277a; INT5 gate_up + INT4 down: >= a0ba1fe0)')
        self.bits, self.bits_dn, self.n = (fmt['bits_gu'], fmt['bits_dn'], n_local)
        self.fmt_id = M.fmt(self.bits, self.smode)
        self.fmt_dn = M.fmt(self.bits_dn, self.smode)
        self.fmt_layer = self.fmt_id | (M.fmt_down(self.bits_dn, self.smode) if self.bits_dn != self.bits else 0)
        self.levels = [int(v) for v in fmt['table_gu']]
        self.levels_dn = [int(v) for v in fmt['table_dn']]
        self.gu_cb, self.gu_sb = (g.code_bytes(self.bits, 2 * I, H), g.scale_bytes(2 * I, H))
        self.dn_cb, self.dn_sb = (g.code_bytes(self.bits_dn, H, I), g.scale_bytes(H, I))
        dev = torch.device('cuda', torch.cuda.current_device())
        kinds = (('gu_codes', self.gu_cb), ('gu_scales', self.gu_sb), ('dn_codes', self.dn_cb), ('dn_scales', self.dn_sb))
        host = [False] * n_local
        cold = [False] * n_local
        self.cold_tier = None
        self.tier_receipt = {'tier': 'off'}
        pool_bytes = 0
        self.n_dyn, self.feed, self.seq_dev, self.dyn_rt, self.layer = (0, None, None, None, None)
        self.n_dyn_w3 = 0
        self.seed_local = []
        if tier is not None and 'host_mask' in tier:
            from .expert_tier import ExpertHostPool
            host = [bool(h) for h in tier['host_mask']]
            pool_bytes = tier.get('pool_bytes') or sum(((sum(host) * b + 255) // 256 * 256 for _, b in kinds))
            self.tier_receipt = {'tier': 'forced mask', 'host_experts': sum(host)}
            self.n_dyn = int(tier.get('dyn_slots', 0))
            self.layer = tier.get('layer')
        elif tier is not None:
            from .expert_tier import ExpertHostPool, tier_for
            lkb = tier.get('layer_kind_bytes')
            ebytes = {li: sum(v) for li, v in lkb.items()} if lkb else sum((b for _, b in kinds))
            emap = tier.get('expert_bytes_map')
            if emap:
                per_layer = ebytes if isinstance(ebytes, dict) else {}
                ebytes = {li: dict(m) for li, m in emap.items()}
                for li, b in per_layer.items():
                    ebytes.setdefault(li, {e: b for e in range(tier['num_experts'])})
            plan = tier_for(tier['num_experts'], top_k, tier['placement'], tier['rank'], ebytes, tier['num_layers'])
            if plan.enabled:
                self.layer = tier['layer']
                host = plan.host_mask(tier['layer'], tier['local_ids'])
                if getattr(plan, 'cold', 0):
                    cold = plan.cold_mask(tier['layer'], tier['local_ids'])
                    if any(cold):
                        from .expert_cold import cold_tier
                        self.cold_tier = cold_tier(plan, tier['rank'], [b for _, b in kinds], dev)
                self.tier_receipt = plan.receipt()
                pool_bytes = plan.host_pool_bytes(lkb if lkb else [b for _, b in kinds])
                if plan.dyn['slots']:
                    from .expert_dyn import runtime_for
                    self.dyn_rt = runtime_for(plan, tier['num_layers'], top_k)
                    self.layer = tier['layer']
                    self.n_dyn = plan.dyn_slots(tier['layer'])
                    if isinstance(self.n_dyn, dict):
                        self.n_dyn_w3 = int(self.n_dyn.get('w3', 0))
                        self.n_dyn = int(self.n_dyn.get('w4', 0)) + self.n_dyn_w3
                    self.seed_local = plan.seed(tier['layer'], tier['local_ids'])[:self.n_dyn]
                    if self.n_dyn:
                        self.feed = self.dyn_rt.feed_row(tier['layer'])
                    if tier['layer'] == tier['num_layers'] - 1:
                        self.seq_dev = self.dyn_rt.seq_dev
        self.cold_local = [i for i, c in enumerate(cold) if c]
        host = [h and (not c) for h, c in zip(host, cold)]
        n_host = sum(host)
        rows = {False: 0, True: 0}
        self.slot = []
        for h, c in zip(host, cold):
            if c:
                self.slot.append((False, None))
                continue
            self.slot.append((h, rows[h]))
            rows[h] += 1
        self.n_vram, self.n_host = (n_local - n_host - len(self.cold_local), n_host)
        if self.n_dyn_w3 and (not fmt.get('hybrid')):
            raise ValueError('native MoE: W3-sized dynamic slots need a hybrid container')
        self.n_dyn_w4 = self.n_dyn - self.n_dyn_w3
        for name, nbytes in kinds:
            self.register_buffer(name, torch.empty(max(self.n_vram + self.n_dyn_w4, 1), nbytes, dtype=torch.uint8, device=dev), persistent=False)
        if self.n_dyn_w3:
            for name, nbytes in zip([k for k, _ in kinds], kind_bytes({'bits_gu': 3, 'bits_dn': 3})):
                self.register_buffer(name + '_w3', torch.empty(self.n_dyn_w3, nbytes, dtype=torch.uint8, device=dev), persistent=False)
        self.host_rows = {}
        if n_host:
            for name, nbytes in kinds:
                cpu, dv = ExpertHostPool.take(n_host * nbytes, pool_bytes)
                self.host_rows[name] = (cpu.view(n_host, nbytes), dv.view(n_host, nbytes))
        self.register_buffer('src', torch.zeros(n_local * C.sizeof(M.ExpertSrc), dtype=torch.uint8, device=dev), persistent=False)
        self.max_tokens, self.top_k = (max_tokens, top_k)
        self.router = None
        self.scratch = scratch(dev, max_tokens, top_k, n_local)
        contract = g.manifest.get('contract', '')
        self.y_dtype = torch.float32 if contract.endswith('-v1') else torch.bfloat16
        self.contract = contract
        self.amode = int(os.environ.get('PAITON_FN_MOE_AMODE', fmt.get('amode', 0)))
        if self.amode not in (0, 1) or (self.amode and (not hasattr(M, 'AROW'))):
            raise ValueError(f'native MoE: amode {self.amode} not supported by this capsule')
        self.fmt_gu = self.fmt_layer | (M.AROW if self.amode else 0)
        self.fmt_pgu = self.fmt_id | (M.AROW if self.amode else 0)
        self.hybrid = fmt.get('hybrid')
        if self.hybrid:
            w4, w3 = (self.hybrid['w4'], self.hybrid['w3'])
            if (w4['bits_gu'], w4['bits_dn'], w4['smode'], w4['group']) != (4, 4, 0, 128) or (w3['bits_gu'], w3['bits_dn'], w3['smode'], w3['group']) != (3, 3, 1, 64):
                raise ValueError(f'native MoE: hybrid kinds {w4} / {w3} not instantiated (W4 g128 + CB3E64)')
            if not hasattr(M, 'fmt_alt') or not self.amode:
                raise ValueError('native MoE: a hybrid layer needs a capsule with fmt_alt (KMOE S44) and amode 1 (v3a)')
            alt = M.fmt_alt(3, 1)
            self.fmt_layer |= alt
            self.fmt_gu |= alt
            self.fmt_pgu |= alt
            self.fmt_dn |= alt
        self.ready = False

    def update_expert_map(self):
        return None

    def kind_sizes(self, local):
        if not getattr(self, 'hybrid', None) or not self.local_alt[local]:
            return (self.gu_cb, self.gu_sb, self.dn_cb, self.dn_sb)
        _, g = grouped()
        return (g.code_bytes(3, 2 * I, H), g.scale_bytes(2 * I, H), g.code_bytes(3, H, I), g.scale_bytes(H, I))

    def expert_bytes(self):
        return {int(e): int(sum(self.kind_sizes(i))) for i, e in enumerate(self.local_global)}

    def expert_kind(self, local):
        return 1 if getattr(self, 'hybrid', None) and self.local_alt[local] else 0

    def slot_kind(self, s):
        return 1 if s >= self.n_dyn_w4 else 0

    def slot_rows(self, s):
        if s < self.n_dyn_w4:
            return {k: getattr(self, k)[self.n_vram + s] for k in ('gu_codes', 'gu_scales', 'dn_codes', 'dn_scales')}
        return {k: getattr(self, k + '_w3')[s - self.n_dyn_w4] for k in ('gu_codes', 'gu_scales', 'dn_codes', 'dn_scales')}

    def slot_ptrs(self):
        return [[self.slot_rows(s)[k].data_ptr() for k in ('gu_codes', 'gu_scales', 'dn_codes', 'dn_scales')] for s in range(self.n_dyn)]

    def slot_sizes(self):
        return [[int(self.slot_rows(s)[k].shape[0]) for k in ('gu_codes', 'gu_scales', 'dn_codes', 'dn_scales')] for s in range(self.n_dyn)]

    def load_fnq_hybrid(self, t, local_ids, threads=16):
        M, g = grouped()
        src = {k: v.contiguous() for k, v in t.items()}
        efmt = src['expert_format'].view(torch.uint8).tolist()
        eslot = src['expert_slot'].view(torch.int32).tolist()
        self.local_global = list(local_ids)
        self.local_alt = [int(efmt[e]) == 1 for e in local_ids]
        staging = {k: torch.zeros(self.n, getattr(self, k).shape[1], dtype=torch.uint8) for k in ('gu_codes', 'gu_scales', 'dn_codes', 'dn_scales')}

        def one(i):
            e = local_ids[i]
            kind, s = ('w3', eslot[e]) if self.local_alt[i] else ('w4', eslot[e])
            f = M.fmt(3, 1) if kind == 'w3' else M.fmt(4, 0)
            g.repack_fnq_expert(f, H, I, src[kind + '.gu_codes'][s].data_ptr(), src[kind + '.gu_scales'][s].data_ptr(), src[kind + '.dn_codes'][s].data_ptr(), src[kind + '.dn_scales'][s].data_ptr(), staging['gu_codes'][i].data_ptr(), staging['gu_scales'][i].data_ptr(), staging['dn_codes'][i].data_ptr(), staging['dn_scales'][i].data_ptr())
        with ThreadPoolExecutor(threads) as pool:
            list(pool.map(one, range(self.n)))
        lv = {k: M.lut_dwords([int(v) for v in self.hybrid[k]['table_gu']]) for k in ('w4', 'w3')}
        lvd = {k: M.lut_dwords([int(v) for v in self.hybrid[k]['table_dn']]) for k in ('w4', 'w3')}
        x2 = {p: src['w3.' + p + '_exp2'].view(torch.int8).tolist() for p in ('gu', 'dn')}
        meta = {'gate_up': ([], [], []), 'down': ([], [], [])}
        for i, e in enumerate(local_ids):
            k = 'w3' if self.local_alt[i] else 'w4'
            f = M.fmt(3, 1) if k == 'w3' else M.fmt(4, 0)
            meta['gate_up'][0].append(lv[k])
            meta['gate_up'][1].append(f)
            meta['gate_up'][2].append(int(x2['gu'][eslot[e]]) if k == 'w3' else 0)
            meta['down'][0].append(lvd[k])
            meta['down'][1].append(f)
            meta['down'][2].append(int(x2['dn'][eslot[e]]) if k == 'w3' else 0)
        self._place_and_publish(staging, local_ids, per_expert_meta=meta)

    def load_fnq(self, t, local_ids, threads=16):
        M, g = grouped()
        src = {k: v.contiguous() for k, v in t.items()}
        staging = {k: torch.empty(self.n, getattr(self, k).shape[1], dtype=torch.uint8) for k in ('gu_codes', 'gu_scales', 'dn_codes', 'dn_scales')}
        if self.smode:
            one = self._cb_repacker(src, local_ids, staging)
        else:

            def one(i):
                e = local_ids[i]
                g.repack_fnq_expert(self.fmt_layer, H, I, src['gu_codes'][e].data_ptr(), src['gu_scales'][e].data_ptr(), src['dn_codes'][e].data_ptr(), src['dn_scales'][e].data_ptr(), staging['gu_codes'][i].data_ptr(), staging['gu_scales'][i].data_ptr(), staging['dn_codes'][i].data_ptr(), staging['dn_scales'][i].data_ptr())
        with ThreadPoolExecutor(threads) as pool:
            list(pool.map(one, range(self.n)))
        lut_gu, lut_dn = (M.lut_dwords(self.levels), M.lut_dwords(self.levels_dn))
        e2 = {k: src[k].view(torch.int8).tolist() if k in src else None for k in ('gu_exp2', 'dn_exp2')}
        self.local_global = list(local_ids)
        self.local_alt = [False] * self.n
        meta = {proj: ([lut] * self.n, [f] * self.n, [int(x[local_ids[i]]) if self.smode and x is not None else 0 for i in range(self.n)]) for proj, lut, f, x in (('gate_up', lut_gu, self.fmt_id, e2['gu_exp2']), ('down', lut_dn, self.fmt_dn, e2['dn_exp2']))}
        self._place_and_publish(staging, local_ids, per_expert_meta=meta)

    def _place_and_publish(self, staging, local_ids, per_expert_meta):
        vram_idx = torch.tensor([i for i, (h, r) in enumerate(self.slot) if not h and r is not None], dtype=torch.long)
        host_idx = torch.tensor([i for i, (h, _) in enumerate(self.slot) if h], dtype=torch.long)
        for k, v in staging.items():
            if self.n_vram:
                getattr(self, k)[:self.n_vram].copy_(v.index_select(0, vram_idx))
            if self.n_host:
                self.host_rows[k][0].copy_(v.index_select(0, host_idx))
            if self.seed_local and (not self.n_dyn_w3):
                rows = torch.tensor(self.seed_local, dtype=torch.long)
                getattr(self, k)[self.n_vram:self.n_vram + len(self.seed_local)].copy_(v.index_select(0, rows))
        if self.seed_local and self.n_dyn_w3:
            free = {0: list(range(self.n_dyn_w4)), 1: list(range(self.n_dyn_w4, self.n_dyn))}
            self.seed_slots = [-1] * self.n_dyn
            for i in self.seed_local:
                c = self.expert_kind(i)
                if free[c]:
                    s = free[c].pop(0)
                    self.seed_slots[s] = i
                    rows = self.slot_rows(s)
                    for k, n in zip(('gu_codes', 'gu_scales', 'dn_codes', 'dn_scales'), self.kind_sizes(i)):
                        rows[k][:n].copy_(staging[k][i][:n])
            self.seed_local = [i for i in self.seed_slots if i >= 0]
        if self.cold_local:
            self.cold_tier.add_layer(self.layer, staging, self.cold_local, local_ids)
        M, _ = grouped()
        tab = (M.ExpertSrc * self.n)()
        self._entry_meta = per_expert_meta
        if self.n_dyn_w3 and getattr(self, 'seed_slots', None):
            seeded = {e: s for s, e in enumerate(self.seed_slots) if e >= 0}
        else:
            seeded = {e: s for s, e in enumerate(self.seed_local)}
        for i in range(self.n):
            if i in seeded and self.n_dyn_w3:
                tab[i] = type(tab[i]).from_buffer_copy(self.entry_image_at(i, self.slot_rows(seeded[i])))
            elif i in seeded:
                self._fill(tab[i], False, self.n_vram + seeded[i], i)
            else:
                self._fill(tab[i], *self.slot[i], i)
        self.entry_cache = bytearray(bytes(tab))
        self.src.copy_(torch.frombuffer(bytearray(self.entry_cache), dtype=torch.uint8))
        self.ready = True
        if self.n_host and self.layer is not None:
            _HOST_LAYERS[self.layer] = self
        if self.dyn_rt is not None and self.n_dyn:
            self.dyn_rt.register(self.layer, self, local_ids)

    @property
    def entry_bytes(self):
        M, _ = grouped()
        return C.sizeof(M.ExpertSrc)

    def _fill(self, e, on_host, row, local):
        for proj, ck, sk in (('gate_up', 'gu_codes', 'gu_scales'), ('down', 'dn_codes', 'dn_scales')):
            luts, fmts, exps = self._entry_meta[proj]
            p = getattr(e, proj)
            if row is None:
                p.codes, p.scales = (0, 0)
            else:
                codes = self.host_rows[ck][1] if on_host else getattr(self, ck)
                scales = self.host_rows[sk][1] if on_host else getattr(self, sk)
                p.codes, p.scales = (codes[row].data_ptr(), scales[row].data_ptr())
            p.lut[:] = luts[local]
            p.exp2, p.fmt = (exps[local], fmts[local])

    def entry_image(self, local, dyn_slot):
        M, _ = grouped()
        e = M.ExpertSrc()
        on_host, row = self.slot[local]
        if not on_host:
            raise ValueError(f'expert {local} is VRAM-resident or cold; only pooled host-homed experts take dynamic slots')
        if dyn_slot is None:
            self._fill(e, True, row, local)
        elif self.n_dyn_w3:
            if self.slot_kind(int(dyn_slot)) != self.expert_kind(local):
                raise ValueError(f'expert {local} (kind {self.expert_kind(local)}) in slot {dyn_slot} of another class')
            return self.entry_image_at(local, self.slot_rows(int(dyn_slot)))
        else:
            self._fill(e, False, self.n_vram + int(dyn_slot), local)
        return bytes(e)

    def promotion_copies(self, local, dyn_slot):
        on_host, row = self.slot[local]
        if not on_host or not 0 <= int(dyn_slot) < self.n_dyn:
            raise ValueError(f'promotion of expert {local} into slot {dyn_slot}: not a host-homed expert or no slot')
        if getattr(self, 'hybrid', None):
            if self.n_dyn_w3 and self.slot_kind(int(dyn_slot)) != self.expert_kind(local):
                raise ValueError(f'expert {local} (kind {self.expert_kind(local)}) into slot {dyn_slot} of another class')
            rows = self.slot_rows(int(dyn_slot))
            return [(rows[k].data_ptr(), self.host_rows[k][0][row].data_ptr(), n) for k, n in zip(('gu_codes', 'gu_scales', 'dn_codes', 'dn_scales'), self.kind_sizes(local))]
        return [(getattr(self, k)[self.n_vram + int(dyn_slot)].data_ptr(), self.host_rows[k][0][row].data_ptr(), getattr(self, k).shape[1]) for k in ('gu_codes', 'gu_scales', 'dn_codes', 'dn_scales')]

    def entry_image_at(self, local, rows):
        M, _ = grouped()
        e = M.ExpertSrc()
        for proj, ck, sk in (('gate_up', 'gu_codes', 'gu_scales'), ('down', 'dn_codes', 'dn_scales')):
            luts, fmts, exps = self._entry_meta[proj]
            p = getattr(e, proj)
            p.codes, p.scales = (rows[ck].data_ptr(), rows[sk].data_ptr())
            p.lut[:] = luts[local]
            p.exp2, p.fmt = (exps[local], fmts[local])
        return bytes(e)

    def src_image(self):
        rt = self.dyn_rt
        if rt is not None and rt.native is not None and (self.layer in rt.experts):
            return rt.native_entry_image(self.layer)
        return bytes(self.entry_cache)

    def host_pointing(self):
        in_vram = set()
        heat = None
        tier = getattr(self.dyn_rt, 'tier', None) if self.dyn_rt is not None else None
        if tier is not None and self.layer in tier.layers:
            ls = tier.layers[self.layer]
            in_vram = {ls.local[s] for s in range(ls.n) if ls.state[s] == 'live'}
            heat = ls.heat
        else:
            in_vram = set(self.seed_local)
        cand = [i for i, (h, _) in enumerate(self.slot) if h and i not in in_vram]
        if heat is not None:
            cand.sort(key=lambda i: (-float(heat[i]), i))
        return cand

    def _feed(self, ids):
        if self.feed is not None:
            n = ids.numel()
            self.feed[:n].copy_(ids.view(-1))
            self.feed[n:n + 1].fill_(-1)

    def _tick(self):
        if self.seq_dev is not None:
            self.seq_dev.add_(1)
            if self.dyn_rt is not None and getattr(self.dyn_rt, 'flip_args', None) is not None:
                self.dyn_rt.flip(torch.cuda.current_stream().cuda_stream)

    def _cb_repacker(self, src, local_ids, staging):
        import numpy as np
        M, g = grouped()
        npv = {k: (v.view(torch.uint8) if v.dtype == torch.float8_e4m3fn else v).numpy() for k, v in src.items() if k in ('gu_codes', 'gu_scales', 'dn_codes', 'dn_scales')}
        bits_gu, bits_dn = (self.bits, self.bits_dn)

        def unpack(words, bits, k):
            b = np.unpackbits(np.ascontiguousarray(words).view(np.uint8), axis=-1, bitorder='little')
            b = b[..., :k * bits].reshape(*words.shape[:-1], k, bits)
            return (b * (1 << np.arange(bits, dtype=np.uint8))).sum(-1, dtype=np.uint8)

        def one(i):
            e = local_ids[i]
            cg = np.ascontiguousarray(unpack(npv['gu_codes'][e], bits_gu, H).transpose(1, 0, 2, 3).reshape(2 * I, H))
            sg = np.ascontiguousarray(npv['gu_scales'][e].transpose(1, 0, 2, 3).reshape(2 * I, H // 64))
            cd = np.ascontiguousarray(unpack(npv['dn_codes'][e], bits_dn, 128).transpose(1, 0, 2).reshape(H, I))
            sd = np.ascontiguousarray(npv['dn_scales'][e].reshape(5, H, 2).transpose(1, 0, 2).reshape(H, I // 64))
            for f, c, sc, n, k, oc, os_ in ((self.fmt_id, cg, sg, 2 * I, H, staging['gu_codes'][i], staging['gu_scales'][i]), (self.fmt_dn, cd, sd, H, I, staging['dn_codes'][i], staging['dn_scales'][i])):
                g.repack_host(f, c.ctypes.data, sc.ctypes.data, n, k, oc.data_ptr(), os_.data_ptr())
        return one

    def setup_router(self, w_rows, top_k, renormalize, layer=None):
        M, g = grouped()
        if not hasattr(g, 'route_plan') or w_rows.shape != (513, H) or (not w_rows.is_contiguous()):
            return False
        self.router_rows = w_rows
        self.router = M.Router(w=w_rows.data_ptr(), n_routed=512, top_k=top_k, renormalize=int(renormalize), shared_gate_row=1, mode=0)
        bits = t6_core_bits(layer, w_rows.device)
        if bits is not None:
            if not hasattr(M, 'RouterCore') or not renormalize:
                raise ValueError('PAITON_FN_T6 needs a KMOE capsule with RouterCore (S45) and norm_topk_prob')
            cfg = t6_config()
            self.router_core = M.RouterCore(r=self.router, core=bits.data_ptr(), tau=cfg['tau'], core_k0=0)
            self.router_core.r.core_variant = cfg['variant']
            self.t6_bits = bits
            self.router = self.router_core.r
        key = 'route:' + str(w_rows.device)
        if key not in _SCRATCH:
            buf = torch.empty(max(int(g.route_scratch_bytes(DECODE_MAX_M, 513)), 64), dtype=torch.uint8, device=w_rows.device)
            buf[:64].zero_()
            _SCRATCH[key] = buf
        self.route_scratch = _SCRATCH[key]
        return True

    def setup_fused(self, moe):
        M, g = grouped()
        from paiton_vllm_plugin.execution.tp_collective import native_instance
        nat = native_instance()
        if self.router is None or not hasattr(g, 'layer_sh') or (not hasattr(g, 'route_plan_ex')) or (nat is None) or (getattr(nat.lib, 'abi_minor', 0) < 3) or (nat.world != 2) or (not moe.shared_fp8) or (moe.shared_w13.numel() == 0) or (moe.shared_w2.numel() == 0):
            return False
        self.nat, self.si = (nat, moe.shared_local)
        self.sh_w = (moe.shared_w13.data, moe.shared_w13_scale.data, moe.shared_w2.data.contiguous(), moe.shared_w2_scale.data)
        self.site = int(os.environ.get('PAITON_FN_MOE_SITE', '9'))
        nat.counters.setdefault('native_moe_finish', 0)
        from .expert_prefetch import prefetch_instance
        self.pf = prefetch_instance()
        if self.pf is not None and (not hasattr(g, 'route_plan_pf') or not hasattr(g, 'layer_sh_pf')):
            raise RuntimeError('PAITON_FN_EXPERT_PF needs a KMOE capsule with route_plan_pf / layer_sh_pf')
        self.pf_on = self.pf is not None and self.layer is not None
        from .expert_s40 import stage_instance
        self.s40 = stage_instance()
        if self.s40 is not None and (not hasattr(g, 'layer_sh_stage') or not hasattr(g, 'stage_slot_bytes')):
            raise RuntimeError('PAITON_FN_EXPERT_S40 needs a KMOE capsule with layer_sh_stage / stage_slot_bytes')
        self.s40_on = self.s40 is not None and self.layer is not None and (getattr(self, 'n_host', 0) > 0)
        if self.s40_on:
            self.s40.register(self.layer, g.stage_slot_bytes(self.fmt_layer, H, I), self.n)
        if self.pf_on:
            self.pf.register(self.layer, self, moe.expert_map, self.router_rows, {k: getattr(self, k).shape[1] for k in ('gu_codes', 'gu_scales', 'dn_codes', 'dn_scales')})
        return True

    def _route(self, g, x, ids, w, gate, loc_map, m, plan, ex, a_q, a_scales, st):
        ra = self.pf.router_ahead(self.layer, x.device) if getattr(self, 'pf_on', False) else None
        od = order_for(self, grouped()[0], g) if ra is None and ORDER else None
        if od is not None:
            g.route_plan_ord(self.router, x.data_ptr(), None, ids.data_ptr(), w.data_ptr(), gate.data_ptr(), None, loc_map.data_ptr(), loc_map.shape[0], m, self.n, plan.data_ptr(), H, ex, a_q, a_scales, self.amode, self.route_scratch.data_ptr(), od, stream=st)
        elif ra is None:
            g.route_plan_ex(self.router, x.data_ptr(), None, ids.data_ptr(), w.data_ptr(), gate.data_ptr(), None, loc_map.data_ptr(), loc_map.shape[0], m, self.n, plan.data_ptr(), None, H, ex=ex, a_q=a_q, a_scales=a_scales, amode=self.amode, scratch=self.route_scratch.data_ptr(), stream=st)
        else:
            g.route_plan_pf(self.router, x.data_ptr(), None, ids.data_ptr(), w.data_ptr(), gate.data_ptr(), None, loc_map.data_ptr(), loc_map.shape[0], m, self.n, plan.data_ptr(), None, H, ex=ex, a_q=a_q, a_scales=a_scales, amode=self.amode, ahead=ra, scratch=self.route_scratch.data_ptr(), stream=st)

    def _cold(self, ids, n_ids, loc_map, table, st):
        if self.cold_local:
            M, _ = grouped()
            self.cold_tier.gate(self.layer, ids.data_ptr(), n_ids, loc_map, table, st, M.ExpertSrc.down.offset)

    def _staged(self, dev, m):
        return self.s40.stage(self.layer, dev, m) if getattr(self, 's40_on', False) else None

    def _consumer(self, dev):
        return self.pf.prefetch(self.layer, dev) if getattr(self, 'pf_on', False) else None

    def fused_reduced(self, x, loc_map, out, finish=True):
        M, g = grouped()
        from paiton_vllm_plugin.execution.tp_collective import ArArgs, OUT_PLAIN, WIRE_BF16
        m, s, dev = (x.shape[0], self.top_k, x.device)
        st = torch.cuda.current_stream().cuda_stream
        ids = torch.empty(m, s, dtype=torch.int32, device=dev)
        w = torch.empty(m, s, dtype=torch.float32, device=dev)
        gate = torch.empty(m, dtype=torch.float32, device=dev)
        plan = torch.empty(g.plan_words(m, s, self.n), dtype=torch.int32, device=dev)
        v3a = getattr(self, 'fn_v3a', None)
        ex = M.ArExt(rv=self.nat.view, site=self.site, wire=1, shared=None, shared_gate=gate.data_ptr(), world=2)
        if v3a is not None:
            a, sa = (v3a[0][:m], v3a[1][:m])
            self._route(g, x, ids, w, gate, loc_map, m, plan, ex, None, None, st)
        else:
            a = torch.empty(m, H, dtype=torch.uint8, device=dev)
            sa = torch.empty((m,) if self.amode else (m, H // 128), dtype=torch.float32, device=dev)
            self._route(g, x, ids, w, gate, loc_map, m, plan, ex, a.data_ptr(), sa.data_ptr(), st)
        if _TOPK['dir']:
            _dump_topk(self, ids, loc_map, m)
        self._cold(ids, m * s, loc_map, self.src.data_ptr(), st)
        hb = torch.empty(m, self.si, dtype=torch.bfloat16, device=dev)
        yb = torch.empty(m, H, dtype=torch.float32, device=dev)
        gw, gs, dw, ds = self.sh_w
        sh = M.SharedSrc(gu_w8=gw.data_ptr(), gu_scale=gs.data_ptr(), dn_w8=dw.data_ptr(), dn_scale=ds.data_ptr(), x=x.data_ptr(), h=hb.data_ptr(), y=yb.data_ptr(), inter=self.si, mode=0)
        x2 = torch.empty(m * s, I, dtype=torch.uint8, device=dev)
        s2 = torch.empty(m * s, I // 128, dtype=torch.float32, device=dev)
        y = torch.empty(m * s, H, dtype=self.y_dtype, device=dev)
        part = out if not finish else torch.empty(m, H, dtype=torch.bfloat16, device=dev)
        pf, stg = (self._consumer(dev), self._staged(dev, m))
        if stg is not None:
            g.layer_sh_stage(self.fmt_gu, plan.data_ptr(), self.src.data_ptr(), a.data_ptr(), sa.data_ptr(), x2.data_ptr(), s2.data_ptr(), w.data_ptr(), y.data_ptr(), self.scratch['cnt'].data_ptr(), part.data_ptr(), self.scratch['sync'].data_ptr(), m, s, self.n, H, I, ex, sh, fin=None, pf=pf, stage=stg, stream=st)
        elif pf is None:
            g.layer_sh(self.fmt_gu, plan.data_ptr(), self.src.data_ptr(), a.data_ptr(), sa.data_ptr(), x2.data_ptr(), s2.data_ptr(), w.data_ptr(), y.data_ptr(), self.scratch['cnt'].data_ptr(), part.data_ptr(), self.scratch['sync'].data_ptr(), m, s, self.n, H, I, ex, sh, stream=st)
        else:
            g.layer_sh_pf(self.fmt_gu, plan.data_ptr(), self.src.data_ptr(), a.data_ptr(), sa.data_ptr(), x2.data_ptr(), s2.data_ptr(), w.data_ptr(), y.data_ptr(), self.scratch['cnt'].data_ptr(), part.data_ptr(), self.scratch['sync'].data_ptr(), m, s, self.n, H, I, ex, sh, fin=None, pf=pf, stream=st)
        self._feed(ids)
        self._tick()
        if not finish:
            return out
        ar = ArArgs()
        ar.partial, ar.out, ar.m, ar.k, ar.site, ar.wire, ar.out_kind = (part.data_ptr(), out.data_ptr(), m, H, self.site, WIRE_BF16, OUT_PLAIN)
        ar.drop_rank, ar.test_rank = (-1, -1)
        rc = self.nat.lib.paiton_tp_ar_finish(self.nat.view, self.nat.world, C.byref(ar), st)
        if rc:
            raise RuntimeError(f'paiton_tp_ar_finish (MoE) failed ({rc})')
        self.nat._count('native_moe_finish')
        return out

    def fused_finished_hc(self, x, loc_map, h, inj_in, hc_w, eps, h_new, n):
        M, g = grouped()
        from paiton_vllm_plugin.execution.tp_collective import ArArgs, OUT_HC, WIRE_BF16
        m, s, dev = (x.shape[0], self.top_k, x.device)
        st = torch.cuda.current_stream().cuda_stream
        ids = torch.empty(m, s, dtype=torch.int32, device=dev)
        w = torch.empty(m, s, dtype=torch.float32, device=dev)
        gate = torch.empty(m, dtype=torch.float32, device=dev)
        plan = torch.empty(g.plan_words(m, s, self.n), dtype=torch.int32, device=dev)
        v3a = getattr(self, 'fn_v3a', None)
        ex = M.ArExt(rv=self.nat.view, site=self.site, wire=1, shared=None, shared_gate=gate.data_ptr(), world=2)
        if v3a is not None:
            a, sa = (v3a[0][:m], v3a[1][:m])
            self._route(g, x, ids, w, gate, loc_map, m, plan, ex, None, None, st)
        else:
            a = torch.empty(m, H, dtype=torch.uint8, device=dev)
            sa = torch.empty((m,) if self.amode else (m, H // 128), dtype=torch.float32, device=dev)
            self._route(g, x, ids, w, gate, loc_map, m, plan, ex, a.data_ptr(), sa.data_ptr(), st)
        if _TOPK['dir']:
            _dump_topk(self, ids, loc_map, m)
        self._cold(ids, m * s, loc_map, self.src.data_ptr(), st)
        hb = torch.empty(m, self.si, dtype=torch.bfloat16, device=dev)
        yb = torch.empty(m, H, dtype=torch.float32, device=dev)
        gw, gs, dw, ds = self.sh_w
        sh = M.SharedSrc(gu_w8=gw.data_ptr(), gu_scale=gs.data_ptr(), dn_w8=dw.data_ptr(), dn_scale=ds.data_ptr(), x=x.data_ptr(), h=hb.data_ptr(), y=yb.data_ptr(), inter=self.si, mode=0)
        x2 = torch.empty(m * s, I, dtype=torch.uint8, device=dev)
        s2 = torch.empty(m * s, I // 128, dtype=torch.float32, device=dev)
        y = torch.empty(m * s, H, dtype=self.y_dtype, device=dev)
        part = torch.empty(m, H, dtype=torch.bfloat16, device=dev)
        ar = ArArgs()
        ar.partial, ar.res, ar.w, ar.res_out, ar.out = (part.data_ptr(), h.data_ptr(), hc_w.data_ptr(), h_new.data_ptr(), n.data_ptr())
        ar.m, ar.k, ar.site, ar.wire, ar.out_kind, ar.eps = (m, H, self.site, WIRE_BF16, OUT_HC, eps)
        ar.drop_rank, ar.test_rank = (-1, -1)
        fin = M.Finish(args=C.addressof(ar), hc_inj=inj_in.data_ptr(), hc_inj_rank_stride=0, enable=1)
        pf, stg = (self._consumer(dev), self._staged(dev, m))
        if stg is not None:
            g.layer_sh_stage(self.fmt_gu, plan.data_ptr(), self.src.data_ptr(), a.data_ptr(), sa.data_ptr(), x2.data_ptr(), s2.data_ptr(), w.data_ptr(), y.data_ptr(), self.scratch['cnt'].data_ptr(), part.data_ptr(), self.scratch['sync'].data_ptr(), m, s, self.n, H, I, ex, sh, fin=fin, pf=pf, stage=stg, stream=st)
        elif pf is None:
            g.layer_sh_fin(self.fmt_gu, plan.data_ptr(), self.src.data_ptr(), a.data_ptr(), sa.data_ptr(), x2.data_ptr(), s2.data_ptr(), w.data_ptr(), y.data_ptr(), self.scratch['cnt'].data_ptr(), part.data_ptr(), self.scratch['sync'].data_ptr(), m, s, self.n, H, I, ex, sh, fin, stream=st)
        else:
            g.layer_sh_pf(self.fmt_gu, plan.data_ptr(), self.src.data_ptr(), a.data_ptr(), sa.data_ptr(), x2.data_ptr(), s2.data_ptr(), w.data_ptr(), y.data_ptr(), self.scratch['cnt'].data_ptr(), part.data_ptr(), self.scratch['sync'].data_ptr(), m, s, self.n, H, I, ex, sh, fin=fin, pf=pf, stream=st)
        self._feed(ids)
        self._tick()
        self.nat._count('native_moe_finish_in_kernel')

    def partial_routed(self, x, loc_map, out, shared_gate):
        if self.hybrid:
            raise ValueError('native MoE: partial_routed (paiton_moe_layer) does not take a hybrid layer; use layer_sh')
        M, g = grouped()
        m, s, dev = (x.shape[0], self.top_k, x.device)
        st = torch.cuda.current_stream().cuda_stream
        ids = torch.empty(m, s, dtype=torch.int32, device=dev)
        w = torch.empty(m, s, dtype=torch.float32, device=dev)
        plan = torch.empty(g.plan_words(m, s, self.n), dtype=torch.int32, device=dev)
        g.route_plan(self.router, x.data_ptr(), None, ids.data_ptr(), w.data_ptr(), shared_gate.data_ptr(), None, loc_map.data_ptr(), loc_map.shape[0], m, self.n, plan.data_ptr(), out.data_ptr(), H, None, self.route_scratch.data_ptr(), st)
        self._cold(ids, m * s, loc_map, self.src.data_ptr(), st)
        self._feed(ids)
        a = torch.empty(m, H, dtype=torch.uint8, device=dev)
        if self.amode:
            sa = torch.empty(m, dtype=torch.float32, device=dev)
            g.act_quant_ex(x.data_ptr(), m, H, a.data_ptr(), sa.data_ptr(), 1, st)
        else:
            sa = torch.empty(m, H // 128, dtype=torch.float32, device=dev)
            g.act_quant(x.data_ptr(), m, H, a.data_ptr(), sa.data_ptr(), st)
        x2 = torch.empty(m * s, I, dtype=torch.uint8, device=dev)
        s2 = torch.empty(m * s, I // 128, dtype=torch.float32, device=dev)
        y = torch.empty(m * s, H, dtype=self.y_dtype, device=dev)
        g.layer(self.fmt_gu, plan.data_ptr(), self.src.data_ptr(), 0, self.n, a.data_ptr(), sa.data_ptr(), x2.data_ptr(), s2.data_ptr(), w.data_ptr(), y.data_ptr(), self.scratch['cnt'].data_ptr(), out.data_ptr(), self.scratch['sync'].data_ptr(), m, s, self.n, H, I, st)
        self._tick()
        return out

    def pf_down_fused_ok(self):
        M, g = grouped()
        return hasattr(M, 'PfFuse') and hasattr(g, 'prefill_down_fused') and hasattr(getattr(g, 'lib', None), 'paiton_moe_prefill_down_fused')

    def sh_ok(self):
        return self.n >= 2 and self.y_dtype == torch.bfloat16 and hasattr(grouped()[1], 'prefill_combine_sh')

    def partial_sh(self, x, w, ids, loc_map, shared, gate, out_bf16):
        M, g = grouped()
        m, s = ids.shape
        assert m > DECODE_MAX_M and self.sh_ok()
        x, w, ids = (x.contiguous(), w.contiguous(), ids.contiguous())
        pids = t6_plan_ids(w, ids)
        st = torch.cuda.current_stream().cuda_stream
        dev = x.device
        a = torch.empty(m, H, dtype=torch.uint8, device=dev)
        if self.amode:
            sa = torch.empty(m, dtype=torch.float32, device=dev)
            g.act_quant_ex(x.data_ptr(), m, H, a.data_ptr(), sa.data_ptr(), 1, st)
        else:
            sa = torch.empty(m, H // 128, dtype=torch.float32, device=dev)
            g.act_quant(x.data_ptr(), m, H, a.data_ptr(), sa.data_ptr(), st)
        cnt, n_glob = (self.scratch['cnt'].data_ptr(), loc_map.shape[0])
        step = min(m, max(DECODE_MAX_M + 1, int(os.environ.get('PAITON_FN_MOE_PREFILL_ROWS', '2048'))))
        for r0 in range(0, m, step):
            r1 = min(m, r0 + step)
            mm = r1 - r0
            plan = torch.empty(g.plan_words(mm, s, self.n, prefill=True), dtype=torch.int32, device=dev)
            x2 = torch.empty(mm * s, I, dtype=torch.uint8, device=dev)
            s2 = torch.empty(mm * s, I // 128, dtype=torch.float32, device=dev)
            y = torch.empty(mm * s, H, dtype=torch.bfloat16, device=dev)
            o = out_bf16[r0:r1]
            g.prefill_plan(pids[r0:r1].data_ptr(), loc_map.data_ptr(), n_glob, mm, s, self.n, plan.data_ptr(), 0, H, st)
            self._cold(pids[r0:r1], mm * s, loc_map, self.src.data_ptr(), st)
            g.prefill_gate_up(self.fmt_pgu, plan.data_ptr(), self.src.data_ptr(), 0, self.n, a[r0:r1].data_ptr(), sa[r0:r1].data_ptr(), x2.data_ptr(), s2.data_ptr(), mm, s, self.n, H, I, st)
            if PF_DOWN_FUSED and self.pf_down_fused_ok():
                fuse = M.PfFuse()
                fuse.mode, fuse.no_local_rows = (2, 1)
                fuse.shared, fuse.shared_gate = (shared[r0:r1].data_ptr(), gate[r0:r1].data_ptr())
                g.prefill_down_fused(self.fmt_dn, plan.data_ptr(), self.src.data_ptr(), 0, self.n, x2.data_ptr(), s2.data_ptr(), w[r0:r1].data_ptr(), y.data_ptr(), cnt, o.data_ptr(), mm, s, self.n, H, I, fuse, st)
                continue
            for e_lo, e_hi in ((0, self.n - 1), (self.n - 1, self.n)):
                g.prefill_down(self.fmt_dn, plan.data_ptr(), self.src.data_ptr(), e_lo, e_hi, x2.data_ptr(), s2.data_ptr(), w[r0:r1].data_ptr(), y.data_ptr(), cnt, o.data_ptr(), mm, s, self.n, H, I, st)
            g.prefill_combine_sh(plan.data_ptr(), w[r0:r1].data_ptr(), y.data_ptr(), o.data_ptr(), mm, s, self.n, H, shared[r0:r1].data_ptr(), gate[r0:r1].data_ptr(), st)
        return out_bf16

    def partial(self, x, w, ids, loc_map, out=None):
        M, g = grouped()
        m, s = ids.shape
        x, w, ids = (x.contiguous(), w.contiguous(), ids.contiguous())
        pids = t6_plan_ids(w, ids)
        st = torch.cuda.current_stream().cuda_stream
        dev = x.device
        if out is None:
            out = torch.empty(m, H, dtype=torch.float32, device=dev)
        a = torch.empty(m, H, dtype=torch.uint8, device=dev)
        if self.amode:
            sa = torch.empty(m, dtype=torch.float32, device=dev)
            g.act_quant_ex(x.data_ptr(), m, H, a.data_ptr(), sa.data_ptr(), 1, st)
        else:
            sa = torch.empty(m, H // 128, dtype=torch.float32, device=dev)
            g.act_quant(x.data_ptr(), m, H, a.data_ptr(), sa.data_ptr(), st)
        cnt, n_glob = (self.scratch['cnt'].data_ptr(), loc_map.shape[0])
        if m <= DECODE_MAX_M and (not DECODE_VIA_PREFILL) and (not self.hybrid):
            plan = torch.empty(g.plan_words(m, s, self.n), dtype=torch.int32, device=dev)
            x2 = torch.empty(m * s, I, dtype=torch.uint8, device=dev)
            s2 = torch.empty(m * s, I // 128, dtype=torch.float32, device=dev)
            y = torch.empty(m * s, H, dtype=self.y_dtype, device=dev)
            g.plan(pids.data_ptr(), loc_map.data_ptr(), n_glob, m, s, self.n, plan.data_ptr(), out.data_ptr(), H, st)
            self._cold(pids, m * s, loc_map, self.src.data_ptr(), st)
            g.layer(self.fmt_gu, plan.data_ptr(), self.src.data_ptr(), 0, self.n, a.data_ptr(), sa.data_ptr(), x2.data_ptr(), s2.data_ptr(), w.data_ptr(), y.data_ptr(), cnt, out.data_ptr(), self.scratch['sync'].data_ptr(), m, s, self.n, H, I, st)
            self._feed(ids)
            self._tick()
            return out
        step = min(m, max(DECODE_MAX_M + 1, int(os.environ.get('PAITON_FN_MOE_PREFILL_ROWS', '2048'))))
        stager = None
        if self.n_host and self.layer is not None and (not torch.cuda.is_current_stream_capturing()):
            from .expert_stage import stager_for
            stager = stager_for(_HOST_LAYERS, dev.index)
        staged = stager.before(self.layer, st, m) if stager is not None else None
        src = (staged if staged is not None else self.src).data_ptr()
        for r0 in range(0, m, step):
            r1 = min(m, r0 + step)
            mm = r1 - r0
            plan = torch.empty(g.plan_words(mm, s, self.n, prefill=True), dtype=torch.int32, device=dev)
            x2 = torch.empty(mm * s, I, dtype=torch.uint8, device=dev)
            s2 = torch.empty(mm * s, I // 128, dtype=torch.float32, device=dev)
            y = torch.empty(mm * s, H, dtype=self.y_dtype, device=dev)
            o = out[r0:r1]
            g.prefill_plan(pids[r0:r1].data_ptr(), loc_map.data_ptr(), n_glob, mm, s, self.n, plan.data_ptr(), o.data_ptr(), H, st)
            self._cold(pids[r0:r1], mm * s, loc_map, src, st)
            g.prefill_gate_up(self.fmt_pgu, plan.data_ptr(), src, 0, self.n, a[r0:r1].data_ptr(), sa[r0:r1].data_ptr(), x2.data_ptr(), s2.data_ptr(), mm, s, self.n, H, I, st)
            g.prefill_down(self.fmt_dn, plan.data_ptr(), src, 0, self.n, x2.data_ptr(), s2.data_ptr(), w[r0:r1].data_ptr(), y.data_ptr(), cnt, o.data_ptr(), mm, s, self.n, H, I, st)
        if stager is not None:
            stager.after(self.layer, st)
        self._tick()
        return out
