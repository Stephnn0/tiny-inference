import json
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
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

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # dev only: allow the React app from any address
    allow_methods=["*"],
    allow_headers=["*"],
)


class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: int = config.max_new_tokens


class GenerateResponse(BaseModel):
    text: str
    tokens: int
    seconds: float
    tokens_per_sec: float
    ttft_ms: int


@app.get("/health")
def health():
    return {"status": "ok", "engine_loaded": "engine" in state}


@app.post("/generate", response_model=GenerateResponse)
def generate_endpoint(req: GenerateRequest):
    engine = state["engine"]

    start = time.perf_counter()
    ttft = None
    pieces = []
    for piece in engine.stream(req.prompt, req.max_new_tokens):
        if ttft is None:
            ttft = time.perf_counter() - start   # first text is ready = TTFT
        pieces.append(piece)
    text = "".join(pieces)
    seconds = time.perf_counter() - start

    tokens = len(engine.tokenizer.encode(text))
    return GenerateResponse(
        text=text,
        tokens=tokens,
        seconds=round(seconds, 3),
        tokens_per_sec=round(tokens / seconds, 1),
        ttft_ms=round((ttft or 0) * 1000),
    )


def sse(data: dict) -> str:
    """Format one Server-Sent Event."""
    return f"data: {json.dumps(data)}\n\n"


@app.post("/generate/stream")
def generate_stream_endpoint(req: GenerateRequest):
    engine = state["engine"]

    def events():
        start = time.perf_counter()
        ttft = None
        pieces = 0
        for piece in engine.stream(req.prompt, req.max_new_tokens):
            if ttft is None:
                ttft = time.perf_counter() - start
            pieces += 1
            yield sse({"text": piece})

        seconds = time.perf_counter() - start
        yield sse({
            "done": True,
            "tokens": pieces,
            "ttft_ms": round((ttft or 0) * 1000),
            "seconds": round(seconds, 3),
            "tokens_per_sec": round(pieces / seconds, 1) if seconds else 0,
        })

    return StreamingResponse(events(), media_type="text/event-stream")
