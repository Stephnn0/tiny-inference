"""
v1: hand-written loop, NO KV cache (step 5, commits a5f96d2 + 7c19f18)

Our own token-by-token loop. Every step runs the model on the WHOLE sequence
so far (prompt + every token generated), only to use the last position.

    step 1: model([p1 p2 ... pN])           -> t1
    step 2: model([p1 p2 ... pN t1])        -> t2
    step 3: model([p1 p2 ... pN t1 t2])     -> t3     <- recomputes everything

Work per step grows with length, so long answers get slower and slower.

New idea:   the generation loop itself (logits -> argmax -> append -> repeat)
Streaming:  no
"""

import torch

from app.config import config
from app.engines.base import Engine
from app.utils import encode_prompt


class NoCacheEngine(Engine):
    name = "v1_no_cache"
    description = "Manual loop, no KV cache: reruns the whole sequence every step"

    @torch.inference_mode()
    def generate(self, prompt: str, max_new_tokens: int = config.max_new_tokens) -> str:
        input_ids = encode_prompt(self.tokenizer, prompt)
        prompt_len = input_ids.shape[1]

        for _ in range(max_new_tokens):
            logits = self.model(input_ids).logits             # run the model on ALL tokens so far
            next_token = logits[0, -1].argmax()               # last position, highest score
            if next_token.item() in self.stop_ids:            # stop at end-of-text
                break
            input_ids = torch.cat([input_ids, next_token.view(1, 1)], dim=1)   # append it

        return self.tokenizer.decode(input_ids[0, prompt_len:], skip_special_tokens=True)
