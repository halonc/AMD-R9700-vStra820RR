# Roadmap

The project is feature-complete for its original goal: Qwen3.8-Flash-Next on one
R9700, production-shaped, with parking, vision and a memory budget. What follows is
the work that is planned, not speculative wishlist items.

## 1. More concurrent TG (next performance milestone)

**Target: 4-way aggregate 114 → 150 tok/s, then 5–8 streams without leaving the
captured graph.**

The measurement that sets the work: at 4 streams the batch is 16 rows, which fits
the captured graph; the aggregate is 114 tok/s with FD off and 131 with FD on. Above
4 streams vLLM leaves the 1/2/4/8/16 capture and the aggregate flattens at ~127.
The levers, in order:

1. **Mixed-batch FD for four streams.** The FD path currently covers a batch that is
   all-new or decoding-plus-new up to 640 rows; extend it to the 4-way steady state
   so the first token stays ~0.8 s and the batch stays in the graph.
2. **Per-request residency sized for the union.** The hot set is built from one
   request's post-prefill histogram; for four concurrent requests the union is
   larger than any single one. Promote the union after the first step and evict on
   the 4-way LRU rather than per request.
3. **Capture sizes for 20/24/28/32 rows.** The 5th stream currently falls out of the
   graph; adding capture buckets costs VRAM but removes the eager path.
4. **Colder start for short requests.** The first token of a 128-token request still
   pays the cold pass; the FD + `FRESH_DEC_M` path is the mechanism, the work is
   making it the default without the C2 regression.

Acceptance: 4-way ≥ 150 tok/s aggregate, first-token p50 ≤ 1.0 s, PPL exact, no
error lines, 30-minute soak flat. This is a configuration-plus-overlay change; no
kernel rewrite is expected.

## 2. Qwen4-Flash adaptation (after the model ships)

Qwen3.8-Flash-Next is the open preview of the Qwen4 architecture; Qwen4-Flash is the
same family (`qwen4_exp` / `qwen4_moe`). The serving stack carries over; the port is
re-parameterisation:

| Work item | What changes |
|---|---|
| Quantisation | re-export to 3-bit W3A8 (the existing pipeline is model-shaped, not model-specific) |
| Expert kernel | rebuild `w3moe` with the new geometry: top-k, expert count, row blocks (hidden/16), K groups (width/64), GUT/H8 sizes |
| PLE / Engram | rebuild the n-gram table layout and the gather path (the new model's Engram is ~20B, smaller than the current 51B) |
| Planner | recalibrate the VRAM/RAM constants (trunk, workspace, KV per token) — the planner itself is generic |
| Validation | the same judge suite: PPL, GSM8K-300, 200K, 4-way, vision |

Expected class if Qwen4-Flash stays 125B/6B: 60–70 TG single, 4–5K PP, with the same
cold-expert tiering (it will not fit in 32 GB at 3-bit: 125B × 3/8 = 47 GiB).
If it is a 35B-A3B-class model instead, it fits fully resident and the numbers jump
to the 10–12K PP / 150–200 TG class — but then the tiering work is idle and the
value is the smaller model.

Not planned: a second GPU, TP, or other model families.

## 3. Operations and packaging

- **Observability.** Scrape vLLM's `/metrics` and parse the `VSTRA` lines (plan
  digest, guard level, swap, parking hit, cold bytes per step) into Prometheus;
  four dashboards (SLO, memory, experts/parking, capacity) and eight alerts
  (swap, PSI, guard G2/G3, restart, TTFT p95, error rate, plan mismatch).
- **Guard actions.** Today G1–G3 log and act only in the measured build; make the
  503-at-G3 and the vision refusal the default and test them with fault injection.
- **Packaging.** A thin derived image (public base + the 4 MB overlay) for
  one-command deployment, while the compose + Dockerfile-free flow stays the
  source of truth.
- **Soak.** The three defects found in the 2026-12 stress window are fixed; a
  24-hour soak with mixed traffic is the remaining gate before calling the build
  boring.

## Not on the roadmap

- A general-purpose framework (this is a vertical stack for one model and one card).
- Multi-GPU / tensor parallel (Paiton's native TP2 path exists but is out of scope).
- Training or fine-tuning.
