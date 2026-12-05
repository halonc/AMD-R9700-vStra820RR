# NOTICE

Copyright (c) 2026 the vStra820RR authors. The original material in this
repository is released under the MIT License (see `LICENSE`).

## Upstream code and runtime this repository depends on

- **Paiton vLLM plugin** (`Eliovp-BV/paiton-vllm-plugin`, Apache-2.0; full text in
  `LICENSES/Apache-2.0.txt`) — the
  inference plugin and the container image this project runs on. The image is
  **not vendored here**; `compose.yaml` pulls it by digest from GHCR.
  `runtime/launch-flashnext.py` and `runtime/moe_native_paiton.py` are copies
  from that project, kept here because our overlays mount over them; they
  remain Apache-2.0, and the modifications made by this project are limited to
  the mounts described in `compose.yaml`.
- **vLLM 0.29** (Apache-2.0) — the serving engine inside the image. Not vendored.
- **PyTorch** (BSD-3-Clause), **Triton** (MIT), **ROCm / HIP** (MIT),
  **transformers** (Apache-2.0), **flash-linear-attention** (MIT),
  **AITER** (MIT), **Composable Kernel** (MIT) — runtime dependencies of the
  image, not redistributed here.
- **Strata** (`Niko1221/Strata`, MIT) and **llama.cpp** (MIT) — the prior art
  whose expert-tiering and conversation-parking ideas this project ports to
  vLLM. Neither is part of the runtime; they are referenced for attribution.

## Model

- **Qwen3.8-Flash-Next** weights and the 3-bit Paiton export are **not
  included** in this repository. They are distributed by Qwen and EliovpAI
  under the **Qwen Community License 1.0** (the HF model card marks the license
  as `other`, `license_name: qwen-community-1.0`). Obtain them from their own
  repositories and comply with that license. In particular:

  1. keep the copyright and permission notice;
  2. if a commercial product or service exceeds 100,000,000 monthly active
     users or US$ 20,000,000 monthly revenue, the model name must be displayed
     prominently in its user interface;
  3. **Model-as-a-Service and AI Work Assistant businesses require a separate
     license from Qwen**; internal use that does not expose the model or its
     outputs to third parties is exempt.

  This repository's MIT license does **not** extend to the weights.

## Evaluation data

- **GSM8K** (MIT) and **MMLU-Pro** (MIT) were used for the quality numbers.
  Only aggregate scores are published here.

## What is ours

- `overlay/rel/` — the expert module, session parking (`r8`), the memory-budget
  planner and guard (`vstra_*.py`), the vision plugins and the `.pth` hooks.
- `runtime/libgcpu.so.r621`, `runtime/libr4.so`, `runtime/libtsmark.so`,
  `runtime/libple_gather_mt2.so` — our small host-side libraries, shipped as
  binaries under the MIT license. Their sources live in our private build tree;
  they are not derived from Paiton or vLLM code.
- `compose.yaml`, `env/`, `config/`, `bench/`, `docs/` and the READMEs.

## Not included

- Model weights, the PLE table (48.88 GiB), the container image (39.5 GB),
  checkpoints and conversation snapshots of the machine this was measured on.
- Any credential, hostname, LAN address or internal path: the published tree is
  scrubbed, and the compose file takes every host path from `.env`.

## Trademarks

Qwen, Radeon, ROCm and Paiton are trademarks of their respective owners. This
repository is an independent engineering record and is not endorsed by them.
