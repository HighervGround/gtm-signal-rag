# gtm-signal-rag

RAG over Southeast town council minutes that surfaces ERP buying signals (budget, vendor/competitor mentions, votes) with citations.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # set DATABASE_URL (Supabase)
# run sql/001_init.sql in the Supabase SQL editor (existing 1536-dim setup: run sql/002_bge_384.sql instead)
uvicorn app.main:app --reload
pytest
```

- `GET /health` – liveness
- `GET /health/db` – DB connectivity + pgvector installed

## Embeddings

Local FastEmbed `BAAI/bge-small-en-v1.5` (384 dims, CPU/ONNX). No API key or account; the model downloads on first run.

## Ingest

```bash
python -m scripts.ingest --dry-run   # chunk counts only
python -m scripts.ingest             # embed + insert (idempotent on source_url)
```

`data/manifest.json` dates marked TODO are placeholders; the Suwanee date is an RFP proposal due date, not a meeting.
