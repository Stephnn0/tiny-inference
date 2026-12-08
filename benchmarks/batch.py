"""
Batch benchmark: how much faster is one batched loop than one user at a time?

This talks to the engine DIRECTLY (no server, no HTTP), so we measure only the
GPU work. For each batch size B (default 1, 4, 16, 32) we generate answers for
B prompts in ONE batched loop (app/engines/v4_static_batch.py) and measure:

- total tok/s     all tokens produced / time; compare to ~110 in finding 01
- tok/s per user  total / B; how fast each user's text would arrive
- time            how long the whole batch took

Expected: total tok/s grows almost linearly with B, because each decode step
reads the weights once no matter how many rows it carries.

It loads its own copy of the model. If the server is running on cuda:0, use the
other GPU so they don't fight:

    DEVICE=cuda:1 python3 benchmarks/batch.py
    DEVICE=cuda:1 python3 benchmarks/batch.py --sizes 1 8 32 64 --label step10-static
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # so `import app` works

import torch

from app.engines.v4_static_batch import StaticBatchEngine
from app.model import load_model

PROMPTS = [
    "Explain KV caching in one sentence",
    "What is the capital of France? Answer in a full paragraph.",
    "Write a short story about a robot learning to paint.",
    "List five tips for writing clean Python code.",
    "Why is the sky blue?",
    "Describe how a GPU differs from a CPU.",
    "Give me a recipe for pancakes.",
    "What are the pros and cons of remote work?",
]


def main():
    parser = argparse.ArgumentParser(description="Static batching benchmark (no server).")
    parser.add_argument("--sizes", type=int, nargs="+", default=[1, 4, 16, 32])
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--label", default=None, help="save results to benchmarks/results/<label>.json")
    args = parser.parse_args()

    model, tokenizer = load_model()
    engine = StaticBatchEngine(model, tokenizer)

    print("Warming up...")
    engine.generate_token_ids(PROMPTS[:2], 8)

    print(f"\n{'batch':>5} | {'tokens':>6} | {'time':>7} | {'total tok/s':>11} | {'tok/s per user':>14}")
    print("-" * 57)
    rows = []
    for size in args.sizes:
        prompts = [PROMPTS[i % len(PROMPTS)] for i in range(size)]

        torch.cuda.synchronize() if torch.cuda.is_available() else None
        start = time.perf_counter()
        outputs = engine.generate_token_ids(prompts, args.max_new_tokens)
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        seconds = time.perf_counter() - start

        tokens = sum(len(o) for o in outputs)
        row = {
            "batch": size,
            "tokens": tokens,
            "seconds": round(seconds, 3),
            "total_tok_s": round(tokens / seconds, 1),
            "per_user_tok_s": round(tokens / seconds / size, 1),
        }
        rows.append(row)
        print(f"{size:>5} | {tokens:>6} | {seconds:>6.2f}s | {row['total_tok_s']:>11} | {row['per_user_tok_s']:>14}")

    if args.label:
        out = Path(__file__).parent / "results" / f"{args.label}.json"
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps({"label": args.label, "max_new_tokens": args.max_new_tokens, "sizes": rows}, indent=2))
        print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
