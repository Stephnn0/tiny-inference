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


@torch.inference_mode()
def generate(model, tokenizer, prompt: str, max_new_tokens: int = config.max_new_tokens) -> str:
    input_ids = encode_prompt(tokenizer, prompt)

    output_ids = model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        do_sample=False,
    )

    new_tokens = output_ids[0][input_ids.shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


@torch.inference_mode()
def generate_manual(model, tokenizer, prompt: str, max_new_tokens: int = config.max_new_tokens) -> str:
    """Our own token-by-token generation loop (no KV cache yet)."""
    input_ids = encode_prompt(tokenizer, prompt)
    prompt_len = input_ids.shape[1]

    for _ in range(max_new_tokens):
        logits = model(input_ids).logits                  # a. run the model on ALL tokens so far
        next_token = logits[0, -1].argmax()               # b + c. last position, highest score
        input_ids = torch.cat(                            # d. append it
            [input_ids, next_token.view(1, 1)], dim=1
        )
        if next_token.item() == tokenizer.eos_token_id:   # d. stop at end-of-text
            break

    new_tokens = input_ids[0, prompt_len:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)
