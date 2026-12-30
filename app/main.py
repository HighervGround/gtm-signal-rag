from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator
from typing import Optional
from pathlib import Path

from app import db

# Pydantic models
class Citation(BaseModel):
    town: str
    state: str
    meeting_date: str
    page: int
    source_url: str
    chunk_id: int
    similarity: float


class RetrievedChunk(BaseModel):
    chunk_id: int
    content: str
    document_id: int
    town: str
    state: str
    similarity: float


class QueryResponse(BaseModel):
    answer: str
    citations: list[Citation]
    retrieved_chunks: list[RetrievedChunk]


class TerritorySignal(BaseModel):
    town: str
    state: str
    latest_signal: str
    tags: list[str]
    meeting_date: str
    citation: Citation
    next_step: str


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=100)
    town: Optional[str] = None
    signal_tag: Optional[str] = None

    @field_validator("question")
    @classmethod
    def question_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("question must not be blank")
        return v.strip()


app = FastAPI(title="gtm-signal-rag")

# Mount static files
static_dir = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.get("/", response_class=FileResponse)
def index():
    """Serve the main UI page."""
    return static_dir / "index.html"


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


@app.post("/query", response_model=QueryResponse)
def query_endpoint(req: QueryRequest):
    from app import query
    try:
        return query.answer_question(
            question=req.question,
            top_k=req.top_k,
            town=req.town,
            signal_tag=req.signal_tag,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"internal error: {type(e).__name__}")


@app.get("/territory-brief", response_model=list[TerritorySignal])
def territory_brief():
    from app import query
    try:
        return query.get_territory_brief()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"internal error: {type(e).__name__}")
