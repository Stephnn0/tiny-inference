import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from app.config import config


def load_model():
    """Load the tokenizer and the model weights (bf16) onto the GPU. Done once at startup."""
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)

    model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        dtype=torch.bfloat16,
    )
    model.to(config.device)
    model.eval()

    return model, tokenizer
