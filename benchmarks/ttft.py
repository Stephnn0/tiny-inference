"""
TTFT benchmark: Time To First Token.

What it measures
----------------
TTFT is how long a user waits after sending a request before the first piece
of the answer shows up. In our engine that's mostly PREFILL: one forward pass
over the whole prompt, which fills the KV cache and picks the first token.

    request sent ──► [ prefill ] ──► first token ──► decode, decode, ... ──► done
                     └── TTFT ──┘

Why it matters
--------------
- TTFT sets how responsive the app feels (under ~200 ms feels instant).
- tokens/sec sets how fast the text flows once it starts.
- TTFT grows with prompt length (more tokens to prefill) and with load
  (requests waiting their turn). Batching has to keep it low.

How it works
------------
1. Send a few warm-up requests (the first request after startup pays one-time
   CUDA setup, ~2 s, which no real user should see).
2. Send N requests one at a time and read `ttft_ms` from the /generate response.
   This is measured inside the server, so network time isn't included.
3. Print min / median / p95 / max.

Baseline (step 9, Qwen2.5-0.5B, 1x RTX 3060, single user, ~30-token prompt):
    TTFT ~10 ms, ~115 tok/s, cold first request ~1900 ms

Usage
-----
    python benchmarks/ttft.py
    python benchmarks/ttft.py --url http://10.0.0.236:8000 --n 20
    python benchmarks/ttft.py --engine v1_no_cache
"""

import argparse
import json
import statistics
import urllib.request


def generate(url: str, prompt: str, max_new_tokens: int, engine: str | None = None) -> dict:
    body = json.dumps({"prompt": prompt, "max_new_tokens": max_new_tokens, "engine": engine}).encode()
    req = urllib.request.Request(
        f"{url}/generate", data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.load(resp)


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(p / 100 * (len(ordered) - 1)))]


def main():
    parser = argparse.ArgumentParser(description="Measure TTFT of the /generate endpoint.")
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--n", type=int, default=10, help="measured requests")
    parser.add_argument("--warmup", type=int, default=2, help="unmeasured warm-up requests")
    parser.add_argument("--prompt", default="Explain KV caching in one sentence")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--engine", default=None, help="e.g. v1_no_cache (default: server default)")
    args = parser.parse_args()

    print(f"Warming up ({args.warmup} requests)...")
    for _ in range(args.warmup):
        generate(args.url, args.prompt, args.max_new_tokens, args.engine)

    ttfts, speeds = [], []
    for i in range(args.n):
        r = generate(args.url, args.prompt, args.max_new_tokens, args.engine)
        ttfts.append(r["ttft_ms"])
        speeds.append(r["tokens_per_sec"])
        print(f"  #{i + 1:>2}  ttft={r['ttft_ms']:>4} ms  {r['tokens_per_sec']:>6} tok/s")

    print(f"\nTTFT over {args.n} requests (ms), engine={r['engine']}")
    print(f"  min    {min(ttfts)}")
    print(f"  median {statistics.median(ttfts)}")
    print(f"  p95    {percentile(ttfts, 95)}")
    print(f"  max    {max(ttfts)}")
    print(f"  avg tok/s {statistics.mean(speeds):.1f}")


if __name__ == "__main__":
    main()
