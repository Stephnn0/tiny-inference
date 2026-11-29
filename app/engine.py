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
        """Token-by-token generation (no KV cache yet). Returns prompt + new tokens."""
        for _ in range(max_new_tokens):
            logits = self.model(input_ids).logits             # run the model on ALL tokens so far
            next_token = logits[0, -1].argmax()               # last position, highest score
            input_ids = torch.cat(                            # append it
                [input_ids, next_token.view(1, 1)], dim=1
            )
            if next_token.item() in self.stop_ids:            # stop at end-of-text
                break
        return input_ids

    def generate(self, prompt: str, max_new_tokens: int = config.max_new_tokens) -> str:
        """Prompt text in, answer text out."""
        input_ids = encode_prompt(self.tokenizer, prompt)
        prompt_len = input_ids.shape[1]

        output_ids = self.run_loop(input_ids, max_new_tokens)

        new_tokens = output_ids[0, prompt_len:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True)
