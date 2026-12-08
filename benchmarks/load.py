"""
Load benchmark: how does the server behave when many users hit it at once?

"Load" = how many requests are in flight at the same time (concurrency).
For each level (default 1, 4, 16, 32 users) we fire that many requests at the
same moment at /generate/stream and measure:

- TTFT            time until the first text arrives, measured by the CLIENT,
                  so it includes time spent waiting in line on the server
- tok/s per user  how fast one user's text arrives once the request is sent
- total tok/s     all tokens produced by everyone / wall-clock time
                  (this is the server's real throughput)

Prediction before batching: total tok/s stays ~flat (~115) as users go up,
because the GPU serves one request per step and users just split it.
TTFT climbs because requests wait their turn.

See benchmarks/README.md for the full explanation.

Usage
-----
    python benchmarks/load.py --url http://10.0.0.236:8000
    python benchmarks/load.py --levels 1 4 16 32 --label step9
    python benchmarks/load.py --engine v2_kv_cache --label v2
"""

import argparse
import json
import statistics
import threading
import time
import urllib.request
from pathlib import Path


def stream_request(url: str, prompt: str, max_new_tokens: int, engine: str | None = None) -> dict:
    """Send one request to /generate/stream and time it from the client side."""
    body = json.dumps({"prompt": prompt, "max_new_tokens": max_new_tokens, "engine": engine}).encode()
    req = urllib.request.Request(
        f"{url}/generate/stream", data=body, headers={"Content-Type": "application/json"}
    )

    start = time.perf_counter()
    ttft = None
    tokens = 0
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:                                  # one SSE line at a time
            line = raw.decode().strip()
            if not line.startswith("data: "):
                continue
            event = json.loads(line[len("data: "):])
            if "text" in event and ttft is None:
                ttft = time.perf_counter() - start        # first text arrived
            if event.get("done"):
                tokens = event["tokens"]
    total = time.perf_counter() - start

    return {"ttft_ms": (ttft or total) * 1000, "seconds": total, "tokens": tokens}


def run_level(url: str, users: int, prompt: str, max_new_tokens: int, engine: str | None) -> dict:
    """Fire `users` requests at the same moment and collect their results."""
    results: list[dict] = []
    barrier = threading.Barrier(users)                    # line everyone up first

    def worker():
        barrier.wait()                                    # ...then all go at once
        results.append(stream_request(url, prompt, max_new_tokens, engine))

    threads = [threading.Thread(target=worker) for _ in range(users)]
    wall_start = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - wall_start

    ttfts = sorted(r["ttft_ms"] for r in results)
    per_user = [r["tokens"] / r["seconds"] for r in results]
    total_tokens = sum(r["tokens"] for r in results)

    return {
        "users": users,
        "ttft_p50_ms": round(statistics.median(ttfts)),
        "ttft_p95_ms": round(ttfts[min(len(ttfts) - 1, round(0.95 * (len(ttfts) - 1)))]),
        "per_user_tok_s": round(statistics.mean(per_user), 1),
        "total_tok_s": round(total_tokens / wall, 1),
        "wall_s": round(wall, 2),
    }


def main():
    parser = argparse.ArgumentParser(description="Concurrent-load benchmark.")
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--levels", type=int, nargs="+", default=[1, 4, 16, 32])
    parser.add_argument("--prompt", default="Explain KV caching in one sentence")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--engine", default=None, help="e.g. v1_no_cache (default: server default)")
    parser.add_argument("--label", default=None, help="save results to benchmarks/results/<label>.json")
    args = parser.parse_args()

    print("Warming up...")
    stream_request(args.url, args.prompt, args.max_new_tokens, args.engine)

    print(f"\n{'users':>5} | {'TTFT p50':>9} | {'TTFT p95':>9} | {'tok/s per user':>14} | {'total tok/s':>11}")
    print("-" * 61)
    rows = []
    for users in args.levels:
        r = run_level(args.url, users, args.prompt, args.max_new_tokens, args.engine)
        rows.append(r)
        print(f"{r['users']:>5} | {r['ttft_p50_ms']:>6} ms | {r['ttft_p95_ms']:>6} ms | "
              f"{r['per_user_tok_s']:>14} | {r['total_tok_s']:>11}")

    if args.label:
        out = Path(__file__).parent / "results" / f"{args.label}.json"
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps({"label": args.label, "engine": args.engine, "max_new_tokens": args.max_new_tokens,
                                   "prompt": args.prompt, "levels": rows}, indent=2))
        print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
