# Weights

**Nothing in this repository is model weights.** Both artifacts below are public,
third-party distributions with their own licenses, and neither is redistributed here.

## What you need

| Artifact | Where | Size | License |
|---|---|---|---|
| Qwen3.8-Flash-Next 3-bit export (`B3h-dnld4m`) | `EliovpAI/Qwen3.8-Flash-Next-W3A8-Paiton-RDNA4` on Hugging Face | 53.9 GiB in 58 files | Qwen Community License 1.0 |
| Shared `common/` (PLE table + bf16 MTP/vision) | same repository, sibling of the export | 54.6 GiB in 129 files | same |
| PLE raw (`codes.e4m3` 51.2 GB + `row_scale.f32` 1.28 GB) | the shared export's PLE directory | 49 GiB | same |

Download the export **and** the shared `common/` directory: the export alone does
not contain the PLE table. Per-file SHA-256 values are in the export's
`manifest.json`; the extra directories carry their own `SHA256SUMS`. Verify before
first start.

## Disk, RAM and layout

- Download size: **~108 GiB**; allow ~120 GiB free.
- System RAM: **64 GB minimum** recommended (the PLE table is page-cached; the cold
  expert pool and the pinned parking slabs live in host memory).
- The PLE table is read on every token; an NVMe path for it is recommended
  (`PLE_DIR`), the rest can sit on a normal SSD.

Map the three directories into the container paths the compose file expects:

| compose variable | container path | contents |
|---|---|---|
| `MODEL_DIR` | `/models/view` | the export's `view48/` (the model the engine loads) |
| `CKPT_DIR` | `/models/ck` | the export root (`manifest.json`, `layers/`, `common/`, ...) |
| `PLE_DIR` | `/models/ple-raw` | the PLE raw table (`codes.e4m3`, `row_scale.f32`) |

```bash
# example only — check the repository's own instructions for the exact commands
huggingface-cli download EliovpAI/Qwen3.8-Flash-Next-W3A8-Paiton-RDNA4 --local-dir ./ck
```

## License note

The weights are under the **Qwen Community License 1.0**. Two clauses matter for
commercial use: (a) products above 100M MAU or US$20M monthly revenue must display
the model name prominently; (b) **Model-as-a-Service and AI Work Assistant
businesses require a separate license from Qwen**. Internal use that does not
expose the model to third parties is exempt. Read the license text shipped with the
weights; this note is not legal advice.

## Why no weights in the repo

108 GiB cannot live in a Git repository, and redistributing them would pull the
Qwen license into this repository's terms. The `Dockerfile`-free compose flow is
designed so that the 4 MB of code here plus the two public downloads reproduce the
measurements exactly.
