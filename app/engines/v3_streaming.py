"""
v3: KV cache + streaming (steps 7-8, commits d611e93 + 1679a82)

Same prefill + decode loop as v2, but turned into a GENERATOR: each token is
handed out (yield) the moment it's picked, instead of after the whole answer.
The total time is the same; what changes is TTFT, because the user sees the
first word after the prefill instead of after the last token.

Decoding text piece by piece has one trap: some characters (emoji, CJK) span
several tokens. Until the rest arrives, the text ends in "�", so we wait.

New idea:   streaming (generator -> SSE in /generate/stream)
Streaming:  yes
"""

from collections.abc import Iterator

import torch

from app.config import config
from app.engines.base import Engine
from app.model import encode_prompt


class StreamingEngine(Engine):
    name = "v3_streaming"
    description = "KV cache + streams each token as soon as it's picked"

    @torch.inference_mode()
    def stream_tokens(self, input_ids: torch.Tensor, max_new_tokens: int) -> Iterator[int]:
        """KV-cache generation loop. Yields each new token ID as soon as it's picked."""

        # PREFILL: run the whole prompt once, fill the cache
        out = self.model(input_ids, use_cache=True)
        cache = getattr(out, "cache", None) or out.past_key_values
        next_token = out.logits[:, -1].argmax(dim=-1, keepdim=True)   # shape (1, 1)

        for step in range(max_new_tokens):
            token_id = next_token.item()
            if token_id in self.stop_ids:
                break
            yield token_id                                            # hand it out right now

            if step == max_new_tokens - 1:
                break

            # DECODE: only the newest token goes in; the cache supplies the past
            out = self.model(next_token, cache=cache, use_cache=True)
            cache = getattr(out, "cache", None) or out.past_key_values
            next_token = out.logits[:, -1].argmax(dim=-1, keepdim=True)

    def stream(self, prompt: str, max_new_tokens: int = config.max_new_tokens) -> Iterator[str]:
        """Prompt in, pieces of answer text out, as they're generated."""
        input_ids = encode_prompt(self.tokenizer, prompt)

        token_ids: list[int] = []
        sent = ""
        for token_id in self.stream_tokens(input_ids, max_new_tokens):
            token_ids.append(token_id)
            text = self.tokenizer.decode(token_ids, skip_special_tokens=True)
            if text.endswith("�"):        # half of a multi-token character, so wait
                continue
            yield text[len(sent):]             # only the new part
            sent = text

    def generate(self, prompt: str, max_new_tokens: int = config.max_new_tokens) -> str:
        """Prompt text in, full answer text out."""
        return "".join(self.stream(prompt, max_new_tokens))
