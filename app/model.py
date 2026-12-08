import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from app.config import config


def load_model():
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)

    model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        dtype=torch.bfloat16,
    )
    model.to(config.device)
    model.eval()

    return model, tokenizer


def encode_prompt(tokenizer, prompt: str) -> torch.Tensor:
    """Wrap the prompt in the chat template and turn it into token IDs on the GPU."""
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tokenizer(text, return_tensors="pt").input_ids.to(config.device)

