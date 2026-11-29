import time
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel

from app.config import config
from app.engine import InferenceEngine
from app.model import load_model

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    print(f"Loading {config.model_name} on {config.device}...")
    model, tokenizer = load_model()
    state["engine"] = InferenceEngine(model, tokenizer)
    print("Engine ready.")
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
    return {"status": "ok", "engine_loaded": "engine" in state}


@app.post("/generate", response_model=GenerateResponse)
def generate_endpoint(req: GenerateRequest):
    engine = state["engine"]

    start = time.perf_counter()
    text = engine.generate(req.prompt, req.max_new_tokens)
    seconds = time.perf_counter() - start

    tokens = len(engine.tokenizer.encode(text))
    return GenerateResponse(
        text=text,
        tokens=tokens,
        seconds=round(seconds, 3),
        tokens_per_sec=round(tokens / seconds, 1),
    )
