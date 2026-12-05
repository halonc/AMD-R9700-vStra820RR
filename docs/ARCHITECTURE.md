# Architecture

vStra820RR is three projects joined at two seams. Nothing in vLLM's scheduler, KV
manager or API surface is reimplemented.

```
                    ┌─────────────────────────────────────────────┐
  OpenAI /v1  ─────▶│  vLLM 0.29  (shell)                         │
                    │  scheduler · continuous batching · KV blocks │
                    │  CUDA graphs · OpenAI API · metrics          │
                    └───────────────┬─────────────────────────────┘
                                    │ model forward
                    ┌───────────────▼─────────────────────────────┐
                    │  Paiton plugin image  (compute)             │
                    │  fused MoE · GDN · QSA · PLE · MTP          │
                    └───────────────┬─────────────────────────────┘
                                    │ expert seam (fnx_experts.py)
                    ┌───────────────▼─────────────────────────────┐
                    │  Strata-style tiering  (memory)             │
                    │  hot set in VRAM · cold experts on CPU      │
                    │  per-request residency · KV parking on NVMe │
                    └─────────────────────────────────────────────┘
```

## Seam 1 — the expert module

`overlay/rel/vis_ov2b_fd/fnx_experts.py` is mounted over the plugin's
`paiton_vllm_plugin/flashnext/fnx_experts.py`. It keeps the plugin's public
interface (`load_fnq`, `partial`, `partial_sh`, `setup_router`, `setup_fused`,
`update_expert_map`, ...) and owns:

- **the hot/cold split.** The hot set is a static selection of experts kept in
  VRAM (about 10 GiB, tier 19). Everything else is *cold*: its 3-bit weights stay
  in host pinned memory and are transcoded to the Paiton slot format by the CPU
  (`libgcpu`), then either computed by the CPU or streamed to the GPU.
- **the decode path (m ≤ 64 rows).** Cold experts are computed by the CPU and
  their outputs are added through the A2 mailbox; no per-layer host sync.
- **the prefill path (m > 64 rows).** Cold experts are staged layer by layer over
  PCIe in 4 chunks, transcoded and fed to the Paiton staging slots, overlapped with
  compute. This is what makes 16K prefills possible at all.
- **the per-request residency.** After a request's prefill, the experts it routed
  to are promoted into free VRAM slots and the routing table is rewritten; the hot
  set adapts to the request instead of being globally static.
- **the FD path.** On a batch whose rows are new requests (or a mix of decoding
  rows and new prefill rows, up to `FRESH_DEC_M`), the first step goes through the
  decode path instead of the cold prefill path. This is what brings 4-way TTFT from
  ~3.1 s to ~0.78 s; it is off by default in the base env and on in `V-fd1`.

The 3-bit layout itself (byte-plane, v_perm codebook, WMMA fp8) is Paiton's; the
CPU transcode and the tier logic are ours.

## Seam 2 — session parking (`r8`)

`overlay/rel/r8/r8_park.py` is a vLLM scheduler patch, not a plugin:

- At the end of a request it snapshots the conversation's KV blocks into host
  pinned memory (a *checkpoint*), keeping the VRAM blocks for reuse.
- A new request that shares a prefix with a parked conversation skips the shared
  prefill: it restores the checkpoint and recomputes only the tail (typically 7
  tokens for an exact resend, ~64 for an edit of the last message).
- Multiple checkpoints per conversation (C1) let a long document be resumed from a
  16K boundary even when the new question diverges early.
- C3 extends this to **several conversations at once**: a per-conversation host
  slab, a shared anchor table for common 16K prefixes, LRU eviction, and an
  optional NVMe tier behind the host tier.
- Parking is disabled for short prompts (< 4K tokens) and for the first turn of a
  conversation, where it would only add work.

## Budget and guard (`vstra_*`)

`vstra_plan.py` runs **before** vLLM starts. It probes the host (NUMA nodes and
their free memory, the CPU set, the GPU's node), computes one memory plan (VRAM
hot set, host cold pool, C3 slab, vision tower, workspace) and writes
`/dev/shm/vstra_plan.json`. The overlay and `r8` only read that file; they never
compute their own budgets. If the host does not match (not an R9700, less than
~30.5 GiB free VRAM, unsupported topology), it refuses to start.

`vstra_guard.py` is a runtime thread with four levels:

| level | trigger | action |
|---|---|---|
| G0 | normal | none |
| G1 | memory headroom below the soft line | drop page cache, freeze C3 host writes |
| G2 | hard line, or sustained swap-out | shrink the C3 slab, drop vision |
| G3 | critical | 503 for new requests above 32K, drop vision, keep the running batch |

All levels log a `VSTRA GUARD` line; the actions are reversible (G0 unfreezes C3).

## Vision

The vision tower (0.84 GiB) runs on the host, not in VRAM. `vis/plugin/mm_ids.py`
routes only the prefill steps that contain image placeholder tokens through
`inputs_embeds`; text steps keep the compiled path. `vit_host.py` encodes on the
host and copies into the prefill staging buffer. The `vision_guard` middleware
refuses image requests while the guard is at G3.

## What is model-specific

The kernel constants (expert width 640, hidden 2560, top-10, 512 experts), the
PLE layout (51B n-gram table, 3-gram, layer 2), and the QSA/GDN shapes. A different
Qwen4-family model needs a re-parameterised kernel build and a new expert
geometry; the tiering, parking, budget and guard carry over unchanged.
