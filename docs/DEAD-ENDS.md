# Dead ends

Things we measured that did **not** help, with the number that killed them. Read this
before spending a night on a flag.

## Speculative decoding

- **MTP k=4.** Parity at c1 (21.9–25.7 vs 24.6–26.2 tok/s, inside the serve spread)
  and **worse at c4** (37.3–40.2 vs 42.0–45.6 aggregate), on three runs and a second
  serve. The extra draft token costs more than its acceptance is worth. Keep k=3.
- **Higher acceptance by widening the draft head.** The draft head is int2/int4 by
  design; widening it costs VRAM that the hot expert set needs more.

## Expert tiers

- **A larger static hot set (tier 25).** It does not fit with a 204.8K KV cache; the
  4K-chunk prefill OOMs. Tier 19 (~10 GiB hot) is the largest that survives the full
  workload.
- **Cold experts over PCIe only.** Without the CPU computing the cold experts, the
  link caps single-stream at ~40–45 tok/s. That is the reason the CPU path exists.
- **Pinning the cold pool to node0 with `MPOL_BIND`.** On a 40 GiB node it fills the
  node, the driver faults pages back, and the box enters a swap storm (observed:
  35 GB swapped during one start; the service failed to boot). The R15 planner
  replaces it with a computed per-node budget and `MPOL_PREFERRED`.

## Parking

- **Zero-recompute snapshots (the "case A" path).** Restoring the full recurrent
  state of an MTP request never became bit-reproducible; several attempts failed on
  the same offset. Abandoned. Parking restores KV and recomputes the tail instead.
- **Parking short prompts (<4K).** The checkpoint cost is larger than the recompute;
  it just adds work.
- **A single checkpoint at the end of the prompt.** An exact resend has no new tokens
  to compute, so it misses; and after a hit the next checkpoint drops positions
  before the resume point, so the request misses again. Multi-checkpoint (C1) and the
  "keep the resume checkpoint" fix are what make resends work.

## Concurrency

- **`--max-num-seqs 4`.** No effect at ≤4 streams; C8 aggregate drops ~10% because
  8 streams need the larger batch. Removed.
- **5+ streams inside the CUDA graph.** vLLM captures batches of 1/2/4/8/16 rows;
  MTP expands each stream to 4 rows, so the 5th stream leaves the captured path. It
  works, it is just slower. Not a bug; a limit of the capture sizes.
- **Disabling vLLM's prefix cache** was deliberate: its block hashing and eviction do
  not match a 200K single-conversation workload; the parking layer replaces it.

## Vision

- **Keeping the vision tower resident in VRAM.** 0.84 GiB is not available next to
  the hot experts; it OOMs under pressure. Host tower + copy into the prefill staging
  buffer is the working form.
- **Letting the compiled graph see `inputs_embeds=None`.** The graph is compiled once
  for the ids path; dummy runs must not pass embeds, and image steps must bypass the
  compiled artifact. Doing it the other way crashes at capture time.

## Guard and budget

- **Acting before the engine is healthy.** The guard saw the boot-time memory spike,
  turned vision off, and the engine then refused the image warm-up and exited. The
  guard now only logs (`(boot) would G2`) until the first schedule.
- **Freezing C3 without an unfreeze.** One memory-tight event froze the host parking
  layer forever. G0 now calls `c3_unfreeze`.
- **Reserving 4 rows for other requests in the mixed-batch limiter.** A 32K prefill
  plus a small new request produced 4,100 rows against a 4,096 budget; harmless in
  VRAM but an error line. Reserve `max(1 + spec, 64)` instead.

## Things that sound good but are not

- **8K prefill chunks.** They pay a full cold-expert pass per chunk; 16K is always
  faster for the same prompt.
- **Bigger prefill chunks than 16K.** The staging buffers and the graph capture make
  it a wash, and the first token gets worse.
- **Moving PLE between `/data` and NVMe.** Same speed; NVMe is chosen for page-cache
  footprint, not throughput.
- **Paiton's native TP2 worker.** It is ~30% faster on two cards, but it has no TP1
  manifest and generating one was judged a bigger job than the tiering work.
