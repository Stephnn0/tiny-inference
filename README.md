# tiny-inference

Building a tiny vLLM from first principles: a step-by-step LLM inference server with KV caching, streaming, and dynamic batching, benchmarked on consumer GPUs.

> 🚧 Work in progress. Built one step at a time; every commit is a step.

## Why

Production inference engines like vLLM and TensorRT-LLM are huge. This project rebuilds their core ideas from scratch, small enough to read in an afternoon, so you can see exactly where the speed comes from.

## Roadmap

- [x] **Step 0:** Project skeleton, FastAPI `/health`
- [ ] **Step 1:** Config + load a Hugging Face model onto the GPU
- [ ] **Step 2:** `/generate` endpoint
- [ ] **Step 3:** Hand-written token-by-token generation loop
- [ ] **Step 4:** KV cache
- [ ] **Step 5:** Token streaming
- [ ] **Step 6:** Dynamic batching
- [ ] **Step 7:** Benchmarks (latency, tokens/sec, GPU memory)
- [ ] **Step 8:** Multi-GPU workers + router
- [ ] **Step 9:** Custom Triton kernel

## Hardware

- 2× NVIDIA RTX 3060 (12 GB each)
- CUDA 12.4, Python 3.13

## Quickstart

```bash
git clone git@github.com:Stephnn0/tiny-inference.git
cd tiny-inference
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

```bash
curl http://localhost:8000/health
# {"status":"ok"}
```

## Project structure

```
app/
  main.py      # FastAPI app: endpoints + API logic only
  config.py    # model name, device, default engine, generation settings
  utils/       # small helpers, one function per file
    load_model.py       # load tokenizer + weights onto the GPU
    encode_prompt.py    # chat template -> token IDs
    sse.py              # format one Server-Sent Event
  engines/     # every engine we've built, oldest to newest (one new idea each)
    v0_hf.py            # Hugging Face model.generate() baseline
    v1_no_cache.py      # our own loop, no KV cache
    v2_kv_cache.py      # + KV cache (prefill + decode)
    v3_streaming.py     # + token streaming
    v4_static_batch.py  # + static batching
benchmarks/    # ttft.py, load.py, batch.py + saved results (see benchmarks/README.md)
findings/      # what we learned from the benchmarks
```

Swap engines to compare them:

```bash
ENGINE=v2_kv_cache uvicorn app.main:app --host 0.0.0.0 --port 8000      # server default
curl localhost:8000/engines                                               # list them
curl -X POST localhost:8000/generate -H "Content-Type: application/json" \
  -d '{"prompt": "Hi", "engine": "v1_no_cache"}'                          # per request
python3 benchmarks/load.py --engine v2_kv_cache                           # benchmark one
```

## Benchmarks

Coming in Step 7.
