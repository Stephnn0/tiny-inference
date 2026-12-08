# Finding 02: Static batching fills the bus, ~23× more throughput at 32 users

**Step:** 10 (static batching, `app/engines/v4_static_batch.py`)
**Date:** 2026-12-08
**Data:** `benchmarks/results/step10-static.json`
**Setup:** Qwen2.5-0.5B-Instruct (bf16), 1× RTX 3060 (GPU 1, idle), `benchmarks/batch.py`,
64 new tokens max, 8 different prompts cycled. Calls the engine **directly** (no server, no HTTP).

## TL;DR

Putting 32 users in one batch makes each decode step only ~1.2× slower than
serving 1 user, so total throughput jumps from ~110 to **~2,560 tok/s** and each
user gets ~80 tok/s instead of ~3.4. This confirms finding 01: decode is limited
by **reading the weights**, not by the math.

## The numbers (single run)

| batch (users) | time | total tok/s | tok/s per user |
|---|---|---|---|
| 1 | 0.33 s | 99 | 99 |
| 4 | 0.69 s | 322 | 81 |
| 16 | 0.72 s | 1,347 | 84 |
| **32** | **0.75 s** | **2,557** | **80** |
| 64 | 0.96 s | 4,001 | 63 |

## Before vs after (32 users)

| | v3, users take turns (finding 01) | v4, one batch | |
|---|---|---|---|
| total tok/s | ~110 | **2,557** | **~23× more** |
| tok/s per user | ~3.4 | **~80** | each user ~23× faster |
| 32 users × 64 tokens | ~20 s | **0.75 s** | |

## Why: one step now serves everyone

Time per decode step:

```
batch  1:  0.33 s / 33 steps  ≈ 10 ms
batch 32:  0.75 s / 64 steps  ≈ 11.7 ms   ← 32× the work, ~1.2× the time
batch 64:  0.96 s / 64 steps  ≈ 15 ms
```

Each step reads the ~1 GB of weights **once**, whether it carries 1 row or 32.
That read is the slow part, so extra rows are almost free. In finding 01's
terms: the bus now leaves full instead of with one passenger.

At **64** the step grows to ~15 ms: the math is starting to cost time too.
Per-user speed dips (63 tok/s), but total throughput still rises (4,000 tok/s).
We haven't found the ceiling yet; larger batches would show where the GPU
becomes compute-bound.

## What this does NOT mean yet

**API users don't get this speedup.** `batch.py` hands the engine all prompts
at once. Through the server, requests arrive one at a time, so v4 runs a batch
of 1 (same as v2). Static batching also makes everyone wait for the longest
answer, and new requests can't join a running batch.

Bringing batching to the server is the job of **continuous batching** (v5):
a background loop where requests join and leave the batch at every step.

## Caveats

- **Single run**, not averaged.
- **Batch 1 isn't a perfect comparison:** its one prompt stopped at 33 tokens,
  while bigger batches ran all 64 steps.
- **Per-user tok/s is approximate:** rows that finish early keep riding along
  (static batching's waste), and per-user = total / B.
- **Engine only:** no HTTP, no SSE, no queueing. The finding 01 numbers went
  through the API, so they include some overhead this run doesn't.
