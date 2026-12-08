"""
All our inference engines, oldest to newest. Each one adds ONE idea:

    v0_hf            Hugging Face model.generate() baseline (the black box)
    v1_no_cache      our own loop, reruns the whole sequence every step
    v2_kv_cache      + KV cache: prefill once, then 1-token decode steps
    v3_streaming     + streams each token as soon as it's picked
    v4_static_batch  + batch dimension: many prompts in one loop

Diff two neighbours to see exactly what an idea costs in code, e.g.
    diff app/engines/v1_no_cache.py app/engines/v2_kv_cache.py

Pick one for the server with ENGINE=<name> (default in app/config.py), or per
request with {"engine": "<name>"} in the JSON body.
"""

from app.engines.base import Engine
from app.engines.v0_hf import HFEngine
from app.engines.v1_no_cache import NoCacheEngine
from app.engines.v2_kv_cache import KVCacheEngine
from app.engines.v3_streaming import StreamingEngine
from app.engines.v4_static_batch import StaticBatchEngine

ENGINES: dict[str, type[Engine]] = {
    cls.name: cls
    for cls in [HFEngine, NoCacheEngine, KVCacheEngine, StreamingEngine, StaticBatchEngine]
}
