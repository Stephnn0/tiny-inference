# Finding 01: Without batching, users share the GPU instead of multiplying it

**Step:** 9 (benchmarks, before batching)
**Date:** 2026-12-08
**Data:** `benchmarks/results/step9-baseline.json`, plus 2 repeat runs
**Setup:** Qwen2.5-0.5B-Instruct (bf16), 1× RTX 3060, `benchmarks/load.py`,
64 new tokens, ~30-token prompt, run from a MacBook over Wi-Fi on the LAN

## TL;DR

The more users connect at once, the slower each user's text arrives, while the
server's **total** output stays flat at ~110 tok/s. The GPU isn't getting
slower. It's being **shared**, because every decode step serves exactly one user.

## The numbers (3 runs, ranges)

| users | TTFT p50 | tok/s per user | total tok/s |
|---|---|---|---|
| 1 | 28–40 ms | 92–103 | **92–103** |
| 4 | 48–168 ms | 34–38 | **134–149** |
| 16 | 188–548 ms | 7–8 | **109–120** |
| 32 | 338–363 ms | **3.2–3.5** | **103–111** |

- **Per-user speed collapses:** ~100 tok/s alone → ~3.4 tok/s with 32 users.
  A 64-token answer takes ~20 s for each of the 32.
- **Total throughput is ~flat:** adding users doesn't make the GPU produce more.
  (The small bump at 4 users is likely threads overlapping each other's Python
  overhead. At 16–32, contention drags it back down.)
- **TTFT grows, but less:** ~30 ms → ~350 ms.

## Why: one decode step = one token for one user

Each decode step in `InferenceEngine.stream_tokens` (now `app/engines/v3_streaming.py`):

1. reads **all ~1 GB of model weights** from GPU memory
2. uses them to produce **1 token for 1 user**
3. takes **~8.7 ms** (measured: (288 ms − 10 ms TTFT) / 32 tokens)

That step can't produce tokens for anyone else. FastAPI runs each request in
its own thread, so with 32 users the GPU rotates between them:

```
step:   1     2     3    ...   32    33    34   ...
user:   A     B     C    ...   Z'    A     B    ...
```

Each user gets a turn once every 32 steps:

```
32 steps × 8.7 ms ≈ 280 ms between my tokens  →  1000 / 280 ≈ 3.6 tok/s
```

That matches the measured **3.4 tok/s** almost exactly.

### Why TTFT goes up too

Your first token needs your **prefill**, and your prefill also has to wait for
a turn between everyone else's decode steps. More users means a longer wait.
It grows less than per-user speed because you need only **one** turn to get
the first token, but 64 turns to finish the answer.

### What I predicted wrong

I expected TTFT to climb to **seconds** because users would wait in a queue.
They don't queue. All 32 threads start immediately and **take turns step by
step**, so the first token comes fairly quickly and then everyone crawls along
together. The damage shows up in **per-user speed**, not TTFT.

## Analogy

The GPU is a bus that can hold 32 people, but it drives **one passenger per
trip**. Every trip costs the same fuel and time (reading 1 GB of weights)
whether it carries 1 person or 32.

## Why batching fixes it

**Batching fills the bus.** One step reads the weights **once** and produces
**1 token for each of the 32 users**. Decode is memory-bandwidth-bound (the
slow part is reading the weights, not the math), so a batch-32 step should
cost only slightly more than a batch-1 step. Expected after batching:

- each user gets a token **every step**, so per-user speed stays near ~100 tok/s
- total throughput goes from ~110 to potentially **thousands** of tok/s

We'll check this by rerunning `load.py` after batching and comparing against
`step9-baseline.json`.

## Caveats

- **Measured from the Mac over Wi-Fi.** Client-side 1-user TTFT is 28–40 ms vs
  ~10 ms measured inside the server. The 548 ms TTFT at 16 users in the saved
  run is likely a noise outlier (the repeats got 188–207 ms).
- **Per-user tok/s is slightly undercounted.** The stream counts text
  *pieces*, and a piece can hold more than one token. Fine for comparing runs,
  a bit low in absolute terms.
  (Fixed after this finding: `/generate/stream` now reports real token counts.)
