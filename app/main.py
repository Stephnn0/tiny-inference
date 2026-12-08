import json
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.config import config
from app.engines import ENGINES
from app.model import load_model

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    print(f"Loading {config.model_name} on {config.device}...")
    model, tokenizer = load_model()
    # every engine shares the SAME model weights (loaded once), so having all of them is cheap
    state["engines"] = {name: cls(model, tokenizer) for name, cls in ENGINES.items()}
    print(f"Engines ready: {', '.join(ENGINES)} (default: {config.engine})")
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
    engine: str | None = None     # e.g. "v1_no_cache"; None = the server default (ENGINE)


class GenerateResponse(BaseModel):
    engine: str
    text: str
    tokens: int
    seconds: float
    tokens_per_sec: float
    ttft_ms: int


@app.get("/health")
def health():
    return {"status": "ok", "engines_loaded": "engines" in state, "default_engine": config.engine}


@app.get("/engines")
def list_engines():
    """All engines, oldest to newest."""
    return [{"name": name, "description": cls.description, "default": name == config.engine}
            for name, cls in ENGINES.items()]


def pick_engine(name: str | None):
    name = name or config.engine
    if name not in state["engines"]:
        raise HTTPException(400, f"unknown engine {name!r}; choose from {list(ENGINES)}")
    return state["engines"][name]


@app.post("/generate", response_model=GenerateResponse)
def generate_endpoint(req: GenerateRequest):
    engine = pick_engine(req.engine)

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
        engine=engine.name,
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
    engine = pick_engine(req.engine)

    def events():
        start = time.perf_counter()
        ttft = None
        text = ""
        for piece in engine.stream(req.prompt, req.max_new_tokens):
            if ttft is None:
                ttft = time.perf_counter() - start
            text += piece
            yield sse({"text": piece})

        seconds = time.perf_counter() - start
        tokens = len(engine.tokenizer.encode(text))   # real tokens, not SSE pieces
        yield sse({
            "done": True,
            "engine": engine.name,
            "tokens": tokens,
            "ttft_ms": round((ttft or 0) * 1000),
            "seconds": round(seconds, 3),
            "tokens_per_sec": round(tokens / seconds, 1) if seconds else 0,
        })

    return StreamingResponse(events(), media_type="text/event-stream")
