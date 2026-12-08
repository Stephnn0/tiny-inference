"""
v0: Hugging Face baseline (step 3, commit 7b1fb43)

We don't write the loop at all: model.generate() does everything (it even uses
a KV cache internally). This is the "how fast should it be?" reference that our
own engines are measured against.

Note: its text can differ slightly from v1-v4. generate() also applies the
model's own generation_config (e.g. Qwen's repetition penalty), while our
engines are pure greedy argmax.

New idea:   none, this is the black box we're about to open
Streaming:  no (whole answer at the end)
"""

import torch

from app.config import config
from app.engines.base import Engine
from app.utils import encode_prompt


class HFEngine(Engine):
    name = "v0_hf"
    description = "Hugging Face model.generate() baseline"

    @torch.inference_mode()
    def generate(self, prompt: str, max_new_tokens: int = config.max_new_tokens) -> str:
        input_ids = encode_prompt(self.tokenizer, prompt)

        output_ids = self.model.generate(
            input_ids,
            attention_mask=torch.ones_like(input_ids),
            max_new_tokens=max_new_tokens,
            do_sample=False,                 # greedy, same as our engines
        )

        new_tokens = output_ids[0][input_ids.shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True)
