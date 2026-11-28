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
