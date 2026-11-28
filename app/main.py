from fastapi import FastAPI

app = FastAPI(title="tiny-inference")


@app.get("/health")
def health():
    return {"status": "ok"}
