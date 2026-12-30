# GTM Signal RAG: ERP Signal Intelligence from Public Council Documents

**A FastAPI + pgvector semantic search system that surfaces Enterprise Resource Planning (ERP) buying signals in publicly available town council minutes, with citations and honest refusal.**

Intent databases do not index council PDFs. This does: it ingests public meeting minutes, retrieves the ERP signal, classifies where the town sits in the buying cycle, and hands an AE a cited next step instead of a guess.

## What this proves

- **Retrieval with receipts:** every answer cites town, meeting date, page, and source PDF.
- **Honest refusal:** out-of-corpus questions return no evidence instead of a fabricated answer.
- **GTM judgment in code:** a five-stage buying-cycle classifier (advisory, RFP, budget vote, vendor agreement, go-live), intent detection (earliest, latest, money, next step, competitor), junk filtering for zoning/sewer/ordinance noise, and stage-specific AE next steps.
- **Tested:** 48 passed (`pytest -q`), including a six-question live eval gate against the ingested corpus. See [docs/eval-results.md](./docs/eval-results.md).

**Corpus, plainly:** 3 documents ingested (Columbus GA, Garden City GA, St. Cloud FL). Suwanee and Duluth are not ingested yet, so questions about them correctly refuse. Sample output: [docs/sample-territory-brief.md](./docs/sample-territory-brief.md).

## Sample output

`GET /territory-brief` on the current corpus:

| Town | Stage | Signal | Date | AE next step |
|---|---|---|---|---|
| St. Cloud, FL | Advisory (pre-RFP) | ERP advisory agreement up to $206,000 (GFOA consulting) | 2024-12-12 | Engage finance/IT early, learn the advisory timeline before an RFP locks scope |
| Columbus, GA | Live RFP | Enterprise Resource Planning (ERP) System, RFP No. 27-0008 | 2026-08-25 | Ask who won / where selection stands, implementation timing, and module gaps |
| Garden City, GA | Vendor agreement | Tyler Technologies agreement for financial/revenue management | 2025-02-03 | Land-and-expand / displacement timing around the Tyler agreement |

Ask "What is Suwanee replacing?" and it refuses: Suwanee is not in the corpus. That refusal is the feature.

## How it works

```mermaid
flowchart LR
    A[Council minute PDFs] --> B[Ingest: parse, chunk, embed locally<br/>FastEmbed bge-small, 384-dim]
    B --> C[(Supabase Postgres<br/>pgvector cosine)]
    D[AE question] --> E[POST /query]
    E --> C
    C --> F[Signal-term reranking<br/>ERP/Tyler/GFOA boosts, junk penalties]
    F --> G[Stage + intent classification<br/>app/gtm.py]
    G --> H[Cited extractive answer<br/>+ AE next step, or honest refusal]
```

Retrieval is pgvector cosine similarity. Ranking adds deterministic signal-term reranking in Python plus town/signal_tag filters. There is no BM25 or full-text index, and no LLM generation: answers are extracted sentences, so citations cannot be fabricated.

## Quickstart

```bash
git clone https://github.com/HighervGround/gtm-signal-rag.git
cd gtm-signal-rag
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
pytest -q   # 48 passed, no database needed
```

Full run (database, ingest, server) is in [Setup & Running](#setup--running) below. It needs a Supabase/Postgres `DATABASE_URL` with pgvector.

## The Problem We're Solving

**In SaaS enterprise sales, AEs hunt territory intent inside:**
- RFP publishing timelines
- Budget approval votes
- Vendor selection announcements
- Incumbent system mentions

**Where do local government ERP decisions live?**
In public council meeting minutes—PDFs posted to government websites, indexed poorly by Google, never reached by traditional intent databases.

**Signal example:** Columbus, GA published an [RFP for ERP modernization](https://mccmeetingspublic.blob.core.usgovcloudapi.net/columga-meet-71aa648697644fc1874e0e2f82011a2b/ITEM-Attachment-001-359c85834ad942dd8613b9357e6fb7a2.pdf) (Aug 2026) with scope: "fully integrated Enterprise Resource Planning (ERP) system" for financial, HR, and admin ops.

This project **retrieves those signals with citations**—no hallucinations, no fabricated quotes.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│ FastAPI App (Python 3.11+)                                  │
│                                                               │
│  GET  /health                 ← Liveness check               │
│  GET  /health/db              ← DB + pgvector connectivity   │
│  POST /query                  ← Semantic search + reranking     │
│  GET  /territory-brief        ← Latest signal per town       │
└─────────────────────────────────────────────────────────────┘
            │
            ▼
┌─────────────────────────────────────────────────────────────┐
│ Supabase PostgreSQL (Managed)                               │
│  - documents (source URL, town, meeting_date)               │
│  - chunks (content, embedding, signal_tags)                 │
│  - pgvector extension (cosine similarity)                    │
└─────────────────────────────────────────────────────────────┘
            │
            ▼
┌─────────────────────────────────────────────────────────────┐
│ Local Embeddings: FastEmbed BAAI/bge-small-en-v1.5          │
│  - 384-dimensional vectors                                  │
│  - CPU/ONNX (no API key, no rate limits)                    │
│  - Runs on first ingest, cached locally                     │
└─────────────────────────────────────────────────────────────┘
```

**Search Strategy:** Semantic retrieval with signal-term reranking
1. **Semantic (pgvector cosine similarity):** Catch intent paraphrases ("ERP modernization" ≈ "enterprise system replacement")
2. **Territory/tag filtering plus Python signal-term reranking:** town and signal_tag WHERE clauses, ERP/Tyler/GFOA boosts, junk penalties. No BM25.
3. **Extractive answer:** Return relevant sentences from top chunks (no LLM generation)

---

## UI

**Live at `GET /`** – Dark, clean, responsive single-page app (vanilla JavaScript, no frameworks).

### Features
- **Question Box:** Ask natural language queries about ERP signals, vendor selections, budget approvals
- **Example Chips:** 
  - "Which town is earliest in buying cycle"
  - "Where did council vote money for finance software"
  - "What should AE do next in Columbus"
  - "What is Suwanee replacing" (refusal demo)
- **Filters (Optional):**
  - Town: Filter results by territory
  - Signal Tag: Filter by category (erp_rfp, budget_approved, vendor_selected, go_live, etc.)
- **Answer Card:** Extractive answer with no hallucinations
- **Source Citations:** Grid of clickable citation cards showing:
  - Town, State
  - Meeting date
  - Page number
  - Similarity score (0-100%)
  - Direct link to PDF source
- **Retrieved Chunks (Collapsible):** 
  - View all retrieved chunks from search
  - Each shows chunk ID, territory, similarity score, and content preview
  - Transparency into how the system ranked results
- **Territory Brief Section:**
  - Clean table showing latest signal per territory
  - Signal tags displayed as blue badges
  - Next step (AE action) auto-generated from signal tags
  - Direct links to source PDFs
- **Dark Theme:** Easy on the eyes, production-ready
- **Loading & Error States:** Spinner during search, error boxes for failures
- **Mobile Responsive:** Works on desktop, tablet, mobile

### Design Inspiration
- **Morphic/Vane:** Answer + sources layout
- **Umami:** Clean data table for territory brief
- **Tailwind/Modern Design:** Dark mode, responsive grid, semantic HTML

---

## API Endpoints

### 1. `GET /health`

Liveness check.

```bash
curl http://localhost:8000/health
```

**Response:**
```json
{"status": "ok"}
```

---

### 2. `GET /health/db`

Database connectivity + pgvector extension check.

```bash
curl http://localhost:8000/health/db
```

**Response:**
```json
{
  "status": "ok",
  "pgvector": "0.8.2"
}
```

---

### 3. `POST /query`

**Semantic search endpoint with signal-term reranking.** Returns answer (extractive), citations (full source details), and retrieved chunks.

**Request:**
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What ERP solutions are councils evaluating?",
    "top_k": 5,
    "town": "Columbus",
    "signal_tag": "erp_rfp"
  }'
```

**Parameters:**
- `question` (string, required): Natural language query
- `top_k` (int, optional, default=5, range 1-100): Number of chunks to retrieve
- `town` (string, optional): Filter by territory (e.g., "Columbus")
- `signal_tag` (string, optional): Filter by signal category (e.g., "erp_rfp", "budget_approved", "council_vote")

**Response:**
```json
{
  "answer": "Council is seeking proposals from qualified vendors to provide a fully integrated Enterprise Resource Planning (ERP) system and related implementation services.",
  "citations": [
    {
      "town": "Columbus",
      "state": "GA",
      "meeting_date": "2026-08-25",
      "page": 13,
      "source_url": "https://mccmeetingspublic.blob.core.usgovcloudapi.net/columga-meet-71aa648697644fc1874e0e2f82011a2b/ITEM-Attachment-001-359c85834ad942dd8613b9357e6fb7a2.pdf",
      "chunk_id": 25,
      "similarity": 0.5756
    }
  ],
  "retrieved_chunks": [
    {
      "chunk_id": 25,
      "content": "Columbus Consolidated Government (the City) is seeking proposals...",
      "document_id": 5,
      "town": "Columbus",
      "state": "GA",
      "similarity": 0.5756
    }
  ]
}
```

**Honest Refusal:** When no chunk exceeds similarity threshold (0.3), returns:
```json
{
  "answer": "No evidence in corpus for this question.",
  "citations": [],
  "retrieved_chunks": []
}
```

This prevents hallucinations. AEs get false negatives, not false positives.

---

### 4. `GET /territory-brief`

**Returns latest signal per territory** with rule-based next steps for AE follow-up.

```bash
curl http://localhost:8000/territory-brief
```

**Response:**
```json
[
  {
    "town": "Columbus",
    "state": "GA",
    "latest_signal": "Enterprise Resource Planning (ERP) System - RFP No. 27-0008",
    "tags": ["erp_rfp", "council_minutes"],
    "meeting_date": "2026-08-25",
    "citation": {
      "town": "Columbus",
      "state": "GA",
      "meeting_date": "2026-08-25",
      "page": 13,
      "source_url": "https://mccmeetingspublic.blob.core.usgovcloudapi.net/columga-meet-71aa648697644fc1874e0e2f82011a2b/ITEM-Attachment-001-359c85834ad942dd8613b9357e6fb7a2.pdf",
      "chunk_id": "<chunk id>",
      "similarity": 1.0
    },
    "next_step": "Schedule discovery call for Columbus, GA ERP evaluation"
  }
]
```

---

## Verified signals in the current corpus

- **St. Cloud, FL (advisory, earliest):** council approved ERP advisory services (GFOA) up to $206,000, Dec 12, 2024. Pre-RFP.
- **Columbus, GA (live RFP):** Enterprise Resource Planning (ERP) System, RFP No. 27-0008, council minutes Aug 25, 2026.
- **Garden City, GA (vendor agreement):** Tyler Technologies agreement for financial/revenue management, Feb 3, 2025.

Asking about a town that is not ingested (for example, Suwanee) returns an honest refusal instead of an answer from model memory.

## Corpus

**Currently ingested:** 3 documents (Columbus GA, Garden City GA, St. Cloud FL). Suwanee and Duluth are not ingested yet, so questions about them correctly refuse.

| Territory | State | Document | Meeting Date | Status | Note |
|-----------|-------|----------|--------------|--------|------|
| Columbus | GA | Council Minutes (Aug 2026) | 2026-08-25 | ✓ Ingested | ERP RFP announced |
| Garden City | GA | Council Minutes (Feb 2025) | 2025-02-03 | ✓ Ingested | Budget votes |
| St. Cloud | FL | Council Minutes (Dec 2024) | 2024-12-12 | ✓ Ingested | Early-stage advisory |
| Suwanee | GA | RFP Details | Proposals due 2025-11-14 | ✗ Not ingested | Georgia portal returned HTML/access denied |
| Duluth | GA | RFP Details | — | ✗ Not ingested | Georgia portal returned HTML/access denied |

**Limitation:** Suwanee and Duluth PDFs are hosted on Georgia's procurement portal with HTML access controls. The system logs the limitation and skips these during ingest.

**Roadmap:** 
- [ ] Parse HTML government RFP portals (Suwanee, Duluth)
- [ ] Add Supabase Edge Function for alerts on new signals
- [ ] Contact layer: Cross-reference decision-makers from LinkedIn/ZoomInfo on new signals

---

## Setup & Running

### 1. Clone & Create Virtual Environment

```bash
git clone https://github.com/HighervGround/gtm-signal-rag.git
cd gtm-signal-rag
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Database

```bash
cp .env.example .env
# Edit .env to set DATABASE_URL (Supabase connection string)
# Format: postgresql://user:password@host:5432/dbname?sslmode=require
```

### 4. Initialize Database Schema

**If this is your first setup:**
```bash
# Run via Supabase SQL Editor:
psql $DATABASE_URL < sql/001_init.sql
```

**If pgvector is already installed (and 384-dim embeddings):**
```bash
# Skip 001_init.sql, run 002 instead:
psql $DATABASE_URL < sql/002_bge_384.sql
```

### 5. Ingest Documents

```bash
# Dry run (shows chunk counts):
python -m scripts.ingest --dry-run

# Full ingest (embed + insert, idempotent on source_url):
python -m scripts.ingest
```

### 6. Start Server

```bash
uvicorn app.main:app --reload
```

Server listens on `http://localhost:8000`. Visit `/docs` for interactive API explorer.

### 7. Run Tests

```bash
pytest -q
# 48 passed. Tests cover ingest, query ranking, GTM stage/intent, endpoints, and DB health
```

---

## Key Design Decisions

### Embedding Model: BAAI/bge-small-en-v1.5
- **Why?** 384 dims (10x smaller than OpenAI) + CPU-native ONNX + no API calls
- **Cost:** $0 (local) vs. $0.02/1K tokens for OpenAI
- **Trade-off:** Slightly lower semantic quality vs. zero vendor lock-in

### Extractive Answers (No LLM)
- **Why?** Citations are sourced directly from chunks; no hallucinations possible
- **Honest refusal:** Returns empty answer when similarity < 0.3 threshold
- **Trade-off:** Less fluent summaries vs. guaranteed factual grounding

### pgvector Cosine Similarity (No BM25 Hybrid)
- **How:** Retrieval is pgvector cosine; ranking adds deterministic signal-term reranking in Python. There is no BM25 or full-text index.
- **Why?** Simple, fast, and council minutes don't need keyword ranking
- **Limitation:** Requires domain-specific vocabulary tuning; best for semantic intent
- **Future:** Add BM25 (Elasticsearch, Postgres FTS) if keyword matching becomes critical

### Supabase (Not Self-Hosted Postgres)
- **Why?** Managed backups, pgvector extension pre-installed, free tier scales to 500M rows
- **Cost:** Free tier ($0); paid ~$25/mo for prod (200k rows ≈ 5k territories)

### No Real-Time Alerts Yet
- **MVP:** Manual query interface for AEs + `/territory-brief` dashboard
- **Roadmap:** Supabase Webhooks + Edge Functions to email new signals daily

---

## Testing & Validation

**Coverage Areas:**
- Document ingestion (PDF parsing, chunking, deduplication)
- Embedding quality (cosine similarity scoring)
- Query filtering (territory, signal_tag)
- Honest refusal behavior (threshold enforcement)
- API health checks (DB connectivity, pgvector version)

**Run tests:**
```bash
pytest -q   # 48 passed
```

**Evaluation Results:** See [docs/eval-results.md](./docs/eval-results.md)
- Sample query responses with citations
- Corpus limitation examples
- Honest refusal on out-of-corpus questions

---

## Deployment Checklist

- [ ] `.env` DATABASE_URL set (Supabase)
- [ ] `sql/001_init.sql` or `sql/002_bge_384.sql` run
- [ ] `python -m scripts.ingest` completed
- [ ] `pytest` passes
- [ ] `uvicorn app.main:app` starts without errors
- [ ] `GET /health` returns 200
- [ ] `GET /health/db` returns pgvector version
- [ ] `POST /query` with test question returns citations
- [ ] `GET /territory-brief` returns >0 signals

---

## Hiring Context: What This Shows

**Problem Definition:** I identified a blind spot in GTM intent data—local government ERP decisions happen in public PDFs, not in databases.

**Execution:**
- Built RAG system with honest refusal (no hallucinations for AEs)
- Used open-source embeddings (zero API cost, no vendor lock-in)
- Extracted signals from PDFs with full citations (source URL, page number, meeting date)
- Automated ingest with schema migration (sql/ folder)
- Tests for retrieval quality, GTM stage ranking, embedding, and API health, plus a six-question live eval gate (see docs/eval-results.md)

**What Matters to Me:**
1. **Honesty over hype:** AEs need false negatives over false positives
2. **Sourceability:** Every answer includes source URL + page + date
3. **Cost efficiency:** Local embeddings, Supabase free tier
4. **Automation:** Repeatable ingest pipeline (not manual work)

**Next Stage (Outside Scope):**
- Scale corpus: HTML parsing for state government RFP portals
- Alerts: Supabase Edge Functions → email new signals daily to AE territories
- Contact layer: Link decision-maker names from council minutes to LinkedIn/ZoomInfo profiles

---

## Support & Contact

For questions on deployment, evaluation, or architecture:
- Check [docs/sample-territory-brief.md](./docs/sample-territory-brief.md) for endpoint output examples
- Review [docs/eval-results.md](./docs/eval-results.md) for query test results and honest refusal behavior
- File issues with minimal reproducible examples

---

