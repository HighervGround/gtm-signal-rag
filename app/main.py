from fastapi import FastAPI, HTTPException

from app import db

app = FastAPI(title="gtm-signal-rag")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/health/db")
def health_db():
    try:
        info = db.check_db()
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"db unavailable: {type(e).__name__}")
    if info["pgvector"] is None:
        raise HTTPException(status_code=503, detail="pgvector extension not installed")
    return {"status": "ok", **info}
