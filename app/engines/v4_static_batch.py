"""
v4: static batching (step 10, commit 798e443)

Same idea as v2/v3 (prefill, then decode with a KV
cache), but every tensor has a batch dimension B instead of 1. Each decode step
reads the model weights ONCE and produces one new token for EVERY prompt.

    v2/v3 (1 user)             v4 (B users)
    input_ids  (1, prompt_len)  input_ids  (B, longest_prompt_len)
    next_token (1, 1)           next_tokens (B, 1)
    logits     (1, vocab)       logits     (B, vocab)

Three things make batching harder than a single sequence:

1. Prompts have different lengths, so we LEFT-pad them into a rectangle:

       A: [pad pad  Explain  KV    caching]
       B: [The sky  is       blue  why?   ]

   Left, so every row's newest token sits at the right edge (logits[:, -1]).
   An attention mask (1 = real token, 0 = padding) tells the model to ignore
   pads, and position ids skip the pads so each prompt starts at position 0.

2. Prompts finish at different times. A finished row keeps riding along
   (feeding pad tokens) until the whole batch is done, and we ignore its output.
   Wasteful, but simple. Continuous batching (next step) fixes this.

3. New requests can't join a batch that is already running. Also fixed by
   continuous batching.

In the API, each request arrives alone, so this engine runs a batch of 1 there
(same speed as v2, no streaming). Its speedup only shows when you hand it many
prompts at once: see benchmarks/batch.py. Making the SERVER batch is the job of
continuous batching (next engine).

New idea:   batch dimension B; left padding, attention mask, position ids
Streaming:  no
"""

import torch

from app.config import config
from app.engines.base import Engine
from app.model import encode_prompt


class StaticBatchEngine(Engine):
    name = "v4_static_batch"
    description = "Static batching: many prompts in one loop (batch of 1 via the API)"

    def __init__(self, model, tokenizer):
        super().__init__(model, tokenizer)
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else next(iter(self.stop_ids))

    def left_pad(self, prompts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Turn B prompts into one (B, max_len) tensor + attention mask, padded on the left."""
        rows = [encode_prompt(self.tokenizer, p)[0] for p in prompts]
        max_len = max(len(r) for r in rows)

        input_ids = torch.full((len(rows), max_len), self.pad_id, dtype=torch.long, device=config.device)
        attention_mask = torch.zeros((len(rows), max_len), dtype=torch.long, device=config.device)
        for i, row in enumerate(rows):
            input_ids[i, max_len - len(row):] = row           # real tokens on the right
            attention_mask[i, max_len - len(row):] = 1        # 1 = real, 0 = pad
        return input_ids, attention_mask

    @torch.inference_mode()
    def generate_token_ids(self, prompts: list[str], max_new_tokens: int) -> list[list[int]]:
        """Run all prompts through one batched loop. Returns the new token IDs per prompt."""
        input_ids, attention_mask = self.left_pad(prompts)
        batch_size = input_ids.shape[0]

        # positions count only real tokens: pads get a dummy position, prompt starts at 0
        position_ids = (attention_mask.cumsum(dim=-1) - 1).clamp(min=0)

        # PREFILL: every prompt in one forward pass, fills the cache for all rows
        out = self.model(input_ids, attention_mask=attention_mask, position_ids=position_ids, use_cache=True)
        cache = getattr(out, "cache", None) or out.past_key_values
        next_tokens = out.logits[:, -1].argmax(dim=-1, keepdim=True)          # (B, 1)

        outputs: list[list[int]] = [[] for _ in range(batch_size)]
        done = [False] * batch_size

        for step in range(max_new_tokens):
            for i, token_id in enumerate(next_tokens[:, 0].tolist()):         # one GPU->CPU copy per step
                if done[i]:
                    continue
                if token_id in self.stop_ids:
                    done[i] = True
                else:
                    outputs[i].append(token_id)

            if all(done) or step == max_new_tokens - 1:
                break

            # finished rows ride along with a pad token; we ignore what they produce
            for i in range(batch_size):
                if done[i]:
                    next_tokens[i, 0] = self.pad_id

            # DECODE: one new token per row; the cache supplies everyone's past
            attention_mask = torch.cat([attention_mask, attention_mask.new_ones((batch_size, 1))], dim=-1)
            position_ids = position_ids[:, -1:] + 1
            out = self.model(
                next_tokens,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                use_cache=True,
            )
            cache = getattr(out, "cache", None) or out.past_key_values
            next_tokens = out.logits[:, -1].argmax(dim=-1, keepdim=True)

        return outputs

    def generate_batch(self, prompts: list[str], max_new_tokens: int = config.max_new_tokens) -> list[str]:
        """B prompts in, B answers out, all generated together."""
        token_lists = self.generate_token_ids(prompts, max_new_tokens)
        return [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in token_lists]

    def generate(self, prompt: str, max_new_tokens: int = config.max_new_tokens) -> str:
        """One prompt (what the API sends) = a batch of 1."""
        return self.generate_batch([prompt], max_new_tokens)[0]
