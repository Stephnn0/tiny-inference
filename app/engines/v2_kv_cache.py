"""
v2: KV cache, prefill + decode (step 6, commits de1aa0f + a0e514b)

Same loop as v1, but the model's Keys and Values for past tokens are kept in a
cache, so each step only feeds in the ONE newest token.

    PREFILL: model([p1 p2 ... pN])  -> t1   + cache for p1..pN
    DECODE:  model([t1], cache)      -> t2   + cache grows by 1
    DECODE:  model([t2], cache)      -> t3   ...

Measured: ~2.5x faster than v1 at 500 tokens. Cost: ~12 KB of GPU memory per
token (see MODEL_SPECS.md).

New idea:   KV cache; splitting generation into prefill and decode
Streaming:  no
"""

import torch

from app.config import config
from app.engines.base import Engine
from app.utils import encode_prompt


class KVCacheEngine(Engine):
    name = "v2_kv_cache"
    description = "KV cache: one prefill, then one-token decode steps"

    @torch.inference_mode()
    def generate(self, prompt: str, max_new_tokens: int = config.max_new_tokens) -> str:
        input_ids = encode_prompt(self.tokenizer, prompt)

        # PREFILL: run the whole prompt once, fill the cache
        out = self.model(input_ids, use_cache=True)
        cache = getattr(out, "cache", None) or out.past_key_values
        next_token = out.logits[:, -1].argmax(dim=-1, keepdim=True)   # shape (1, 1)

        new_tokens: list[int] = []
        for step in range(max_new_tokens):
            if next_token.item() in self.stop_ids:
                break
            new_tokens.append(next_token.item())

            if step == max_new_tokens - 1:
                break

            # DECODE: only the newest token goes in; the cache supplies the past
            out = self.model(next_token, cache=cache, use_cache=True)
            cache = getattr(out, "cache", None) or out.past_key_values
            next_token = out.logits[:, -1].argmax(dim=-1, keepdim=True)

        return self.tokenizer.decode(new_tokens, skip_special_tokens=True)
