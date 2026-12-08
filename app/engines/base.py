"""
What every engine has in common, so the API can swap them freely.

Every engine must implement:
    generate(prompt, max_new_tokens) -> str          whole answer at once

and gets this for free (engines that can stream override it):
    stream(prompt, max_new_tokens) -> Iterator[str]  pieces of the answer

Engines that can't stream yield the whole answer as ONE piece at the end, so
/generate/stream still works, but TTFT = the full generation time. That's
exactly the difference streaming makes, and you can measure it.
"""

from collections.abc import Iterator

from app.config import config


class Engine:
    name = "base"
    description = ""

    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        eos = model.generation_config.eos_token_id
        self.stop_ids = set(eos if isinstance(eos, list) else [eos])

    def generate(self, prompt: str, max_new_tokens: int = config.max_new_tokens) -> str:
        raise NotImplementedError

    def stream(self, prompt: str, max_new_tokens: int = config.max_new_tokens) -> Iterator[str]:
        yield self.generate(prompt, max_new_tokens)    # no streaming: one piece at the very end
