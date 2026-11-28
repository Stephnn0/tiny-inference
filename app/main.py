import time
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel

from app.config import config
from app.model import generate, load_model

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    print(f"Loading {config.model_name} on {config.device}...")
    state["model"], state["tokenizer"] = load_model()
    print("Model ready.")
    yield
    state.clear()


app = FastAPI(title="tiny-inference", lifespan=lifespan)


class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: int = config.max_new_tokens


class GenerateResponse(BaseModel):
    text: str
    tokens: int
    seconds: float
    tokens_per_sec: float


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in state}


@app.post("/generate", response_model=GenerateResponse)
def generate_endpoint(req: GenerateRequest):
    model, tokenizer = state["model"], state["tokenizer"]

    start = time.perf_counter()
    text = generate(model, tokenizer, req.prompt, req.max_new_tokens)
    seconds = time.perf_counter() - start

    tokens = len(tokenizer.encode(text))
    return GenerateResponse(
        text=text,
        tokens=tokens,
        seconds=round(seconds, 3),
        tokens_per_sec=round(tokens / seconds, 1),
    )
