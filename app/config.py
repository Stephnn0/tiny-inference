import os


class Config:
    model_name: str = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-0.5B-Instruct")
    device: str = os.getenv("DEVICE", "cuda:0")
    max_new_tokens: int = int(os.getenv("MAX_NEW_TOKENS", "128"))


config = Config()
