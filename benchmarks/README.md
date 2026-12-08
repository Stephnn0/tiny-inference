# Benchmarks

We measure how fast the server is **before** changing anything, so we can
prove later changes (batching, multi-GPU, Triton) actually made it faster.

## The 3 metrics

| Metric | Plain-English question | Baseline (1 user) |
|---|---|---|
| **TTFT** (Time To First Token) | How long until I see the first word? | ~10 ms |
| **tok/s per user** | Once it starts, how fast does *my* text appear? | ~115 |
| **Total throughput** (total tok/s) | How many tokens/sec is the server producing **for everyone combined**? | ~115 |

With 1 user, the last two are the same number. With many users they split
apart, and that's the interesting part.

### TTFT in more detail

```
request sent ──► [ prefill ] ──► first token ──► decode, decode, ... ──► done
                 └── TTFT ──┘
```

TTFT is mostly **prefill**: one forward pass over the whole prompt that fills
the KV cache and picks the first token. It grows with:
- **prompt length**: more tokens to prefill
- **load**: requests waiting in line before their prefill even starts

Under ~200 ms feels instant to a user.

## What "load" means

**Load** = how many users hit the server **at the same time**.

- 1 user at a time → **low load** (what `ttft.py` tests)
- 32 users sending a request at the same moment → **high load** (what `load.py` tests)

A real app has many users at once. Today's server handles requests one by
one, so user #32 waits for the other 31.

## Prediction for today's server (no batching)

- **Total throughput stays ~115 tok/s** no matter how many users. The GPU
  does one request at a time, so users just split the 115.
- **TTFT goes up** as users are added, because people wait in line.

**Batching** fixes this: the GPU serves many users in **one step** (reading
the weights once for all of them), so total throughput should jump.
`load.py` is the tool that will show it.

## Files

| File | What it does |
|---|---|
| `ttft.py` | 1 user at a time, 10 requests in a row. Reads `ttft_ms` from `/generate` (measured inside the server). Quick single-user check. |
| `load.py` | 1, 4, 16, 32 users **at the same moment** on `/generate/stream`. Measures TTFT **from the client**, so time spent waiting in line is included. Saves results to `results/<label>.json`. |
| `results/` | Saved runs, so we can compare steps (e.g. `step9-baseline.json` vs. after batching). |

## How to run

Start the server first (`source .venv/bin/activate && uvicorn app.main:app --host 0.0.0.0 --port 8000`), then:

```bash
# on the GPU server
python3 benchmarks/ttft.py
python3 benchmarks/load.py --label step9-baseline

# from another machine on the LAN
python3 benchmarks/load.py --url http://10.0.0.236:8000
```

Compare engines with `--engine` (list them at `/engines`):

```bash
python3 benchmarks/load.py --engine v1_no_cache --label v1
python3 benchmarks/load.py --engine v3_streaming --label v3
```

`ttft.py` and `load.py` use only the Python standard library.

## Plan

1. ✅ `ttft.py`: single-user TTFT
2. ✅ `load.py`: the same metrics with many users at once
3. ⏭️ Batching, then rerun `load.py` and compare against `step9-baseline`
