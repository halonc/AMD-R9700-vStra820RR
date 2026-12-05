#!/usr/bin/env python3
"""Minimal benchmark client for a vStra820RR / vLLM OpenAI endpoint.

No dependencies. Measures, per concurrency level:
  - aggregate output tokens/s (wall clock of the whole batch)
  - TTFT p50 (streaming, first content delta)
  - requests that failed to finish

Usage:
  python3 bench/bench_api.py --base http://127.0.0.1:8080 --n 128 --conc 1,4
"""

import argparse
import json
import statistics
import threading
import time
import urllib.request

PROMPTS = [
    "Explain in one paragraph why a hybrid linear-attention model can keep a long context cheap.",
    "Write a short Python function that merges two sorted lists and explain its complexity.",
    "Summarise the trade-off between prefill throughput and decode latency in a batch.",
    "Describe how a KV cache checkpoint can make a repeated conversation cheaper.",
    "What is the capital of France? Answer in one sentence.",
    "Give three reasons why experts are tiered between VRAM and host memory.",
    "Explain what a CUDA graph captures and what it cannot.",
    "Write a haiku about a graphics card that only has 32 GB.",
]


def one_request(base, model, prompt, max_tokens, out, idx):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
    }
    data = json.dumps(body).encode()
    req = urllib.request.Request(
        base.rstrip("/") + "/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.time()
    ttft = None
    tokens = 0
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                chunk = line[5:].strip()
                if chunk == "[DONE]":
                    break
                try:
                    obj = json.loads(chunk)
                except json.JSONDecodeError:
                    continue
                for ch in obj.get("choices", []):
                    delta = ch.get("delta", {})
                    if delta.get("content"):
                        tokens += 1
                        if ttft is None:
                            ttft = time.time() - t0
        out[idx] = {"ok": True, "tokens": tokens, "ttft": ttft, "wall": time.time() - t0}
    except Exception as e:  # noqa: BLE001 - benchmark client, report and continue
        out[idx] = {"ok": False, "err": repr(e), "tokens": 0, "ttft": None, "wall": time.time() - t0}


def run_level(base, model, n, conc, max_tokens):
    out = [None] * n
    threads = []
    t0 = time.time()
    for i in range(n):
        while sum(1 for t in threads if t.is_alive()) >= conc:
            time.sleep(0.005)
        t = threading.Thread(target=one_request, args=(base, model, PROMPTS[i % len(PROMPTS)], max_tokens, out, i))
        t.start()
        threads.append(t)
    for t in threads:
        t.join()
    wall = time.time() - t0
    ok = [r for r in out if r and r["ok"]]
    tokens = sum(r["tokens"] for r in ok)
    ttfts = [r["ttft"] for r in ok if r["ttft"] is not None]
    return {
        "conc": conc,
        "requests": n,
        "ok": len(ok),
        "tokens": tokens,
        "wall_s": round(wall, 2),
        "agg_tok_s": round(tokens / wall, 1) if wall else 0,
        "ttft_p50_ms": round(statistics.median(ttfts) * 1000, 1) if ttfts else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="8080-Q3.8-Flash-N-vStra820RR")
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--conc", default="1,4")
    ap.add_argument("--max-tokens", type=int, default=128)
    args = ap.parse_args()
    for c in [int(x) for x in args.conc.split(",")]:
        r = run_level(args.base, args.model, args.n, c, args.max_tokens)
        print(json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    main()
