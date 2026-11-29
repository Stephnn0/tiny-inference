import torch

from app.config import config
from app.model import encode_prompt


class InferenceEngine:
    """Our own inference engine. The generation loop lives here."""

    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        eos = model.generation_config.eos_token_id
        self.stop_ids = set(eos if isinstance(eos, list) else [eos])

    @torch.inference_mode()
    def run_loop(self, input_ids: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
        """Generation with a KV cache: one prefill, then one-token decode steps."""

        # PREFILL: run the whole prompt once, fill the cache
        out = self.model(input_ids, use_cache=True)
        cache = getattr(out, "cache", None) or out.past_key_values
        next_token = out.logits[:, -1].argmax(dim=-1, keepdim=True)   # shape (1, 1)

        output_ids = input_ids
        for step in range(max_new_tokens):
            output_ids = torch.cat([output_ids, next_token], dim=1)   # append

            if next_token.item() in self.stop_ids or step == max_new_tokens - 1:
                break

            # DECODE: only the newest token goes in; the cache supplies the past
            out = self.model(next_token, cache=cache, use_cache=True)
            cache = getattr(out, "cache", None) or out.past_key_values
            next_token = out.logits[:, -1].argmax(dim=-1, keepdim=True)

        return output_ids

    def generate(self, prompt: str, max_new_tokens: int = config.max_new_tokens) -> str:
        """Prompt text in, answer text out."""
        input_ids = encode_prompt(self.tokenizer, prompt)
        prompt_len = input_ids.shape[1]

        output_ids = self.run_loop(input_ids, max_new_tokens)

        new_tokens = output_ids[0, prompt_len:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True)
