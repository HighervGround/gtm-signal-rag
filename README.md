# gtm-signal-rag

RAG over Southeast town council minutes that surfaces ERP buying signals (budget, vendor/competitor mentions, votes) with citations.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # set DATABASE_URL (Supabase)
# run sql/001_init.sql in the Supabase SQL editor
uvicorn app.main:app --reload
pytest
```

- `GET /health` – liveness
- `GET /health/db` – DB connectivity + pgvector installed
