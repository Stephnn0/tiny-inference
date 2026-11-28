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


@torch.inference_mode()
def generate(model, tokenizer, prompt: str, max_new_tokens: int = config.max_new_tokens) -> str:
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    inputs = tokenizer(text, return_tensors="pt").to(config.device)

    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
    )

    new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


@torch.inference_mode()
def generate_manual(model, tokenizer, prompt: str, max_new_tokens: int = config.max_new_tokens) -> str:
    """Our own token-by-token generation loop (no KV cache yet)."""
    # 1. format the prompt with the chat template and tokenize it
    # 2. loop max_new_tokens times:
    #      a. run the model on all tokens so far
    #      b. take the logits for the last position
    #      c. pick the highest-scoring token (greedy)
    #      d. append it; stop if it's the end-of-text token
    # 3. decode only the new tokens and return the text
    raise NotImplementedError
