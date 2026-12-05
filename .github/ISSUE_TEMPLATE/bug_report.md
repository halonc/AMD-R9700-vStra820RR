---
name: Bug report
about: Something broke, or the numbers do not match docs/RESULTS.md
title: "[bug] "
labels: bug
---

## What happened

<!-- one paragraph; what you ran, what you saw -->

## Expected

<!-- what you expected instead; if it is a number, quote docs/RESULTS.md -->

## Environment

- GPU / VRAM:
- ROCm and image digest (from `docker inspect`):
- Host RAM and NUMA layout (`numactl -H`, `free -g`):
- Compose / env variant (`V-fd1`, `X-fd1`, ...):
- Model / export revision:

## Evidence

```
# VSTRA plan line
docker logs vstra 2>&1 | grep 'VSTRA PLAN'
# plan-read lines and any !!! lines
docker logs vstra 2>&1 | grep -E 'PLAN-READ|!!! VSTRA|Traceback|EngineDead' | tail -50
# swap and guard
docker logs vstra 2>&1 | grep -E 'GUARD|SWAP' | tail -20
# your benchmark line
python3 bench/bench_api.py --n 128 --conc 1,4
```

## Have you checked the dead ends?

- [ ] I read `docs/DEAD-ENDS.md` and this is not one of the rejected flags
- [ ] I read `docs/HARDWARE.md`; my host is not better/worse than the reference in a way that explains it
