# GTM Signal RAG

**Finds ERP buying signals in public city-council minutes and tells an AE where each town is in the buying cycle, with a cited source and a next step. If the corpus has no evidence, it says so.**

## The problem

Intent-data vendors do not index council PDFs, yet local-government ERP decisions (advisory engagements, RFPs, budget votes, vendor agreements) are recorded there. This project ingests those minutes, retrieves the relevant passage, classifies the buying stage, and returns a cited, stage-specific next step.

## Demo output

`GET /territory-brief` against the current 3-document corpus:

| Town | Stage | Signal | Meeting date |
|---|---|---|---|
| St. Cloud, FL | Advisory (pre-RFP) | ERP advisory agreement up to $206,000 (GFOA) | 2024-12-12 |
| Columbus, GA | RFP | Enterprise Resource Planning (ERP) System, RFP No. 27-0008 | 2026-08-25 |
| Garden City, GA | Vendor agreement | Tyler Technologies agreement, financial/revenue management | 2025-02-03 |

Each row also carries a citation (town, date, page, source PDF URL, chunk id) and a rule-based next step. See [docs/sample-territory-brief.md](./docs/sample-territory-brief.md).

`POST /query {"question": "What is Suwanee replacing?"}` returns `"No evidence in corpus for this question."` with empty citations, because Suwanee is not ingested.

## Corpus limits (read this first)

- **3 documents ingested**: Columbus GA, Garden City GA, St. Cloud FL (one meeting each). This is a proof of concept, not territory coverage.
- **Suwanee and Duluth are in `data/manifest.json` but not ingested**: the Georgia procurement portal returns HTML / access denied, and ingest rejects HTML responses. Duluth's manifest date is an explicit placeholder.
- AE next steps are **hard-coded templates**: town-specific for the three corpus towns, generic by stage for everything else (`app/gtm.py`, `determine_ae_next_step`). They are not generated from the document.
- Stage classification is keyword/rule based, not a trained model.

## Architecture

```mermaid
flowchart LR
    A[Council minute PDFs] --> B[scripts/ingest.py<br/>parse, chunk, embed locally<br/>FastEmbed bge-small, 384-dim]
    B --> C[(Postgres + pgvector<br/>cosine, HNSW index)]
    D[AE question] --> E[POST /query]
    E --> C
    C --> F[Python signal-term reranking<br/>ERP/Tyler/GFOA boosts, junk penalties]
    F --> G[Stage + intent rules<br/>app/gtm.py]
    G --> H[Cited answer + next step<br/>or refusal]
```

- **Retrieval:** pgvector cosine similarity, optional `town` / `signal_tag` filters (substring match, wildcards escaped).
- **Reranking:** deterministic Python boosts for ERP/Tyler/GFOA terms and advisory stage; heavy penalties for junk (zoning, parcels, ordinances) and chunks with no signal terms.
- **Answer:** no LLM. The evidence is a sentence extracted from the retrieved chunk, plus a template next step, so quoted text always comes from a source chunk.
- **Refusal:** if the best reranked score is below 0.3 (or nothing is retrieved), the API returns no citations. A town-name guard also refuses when the question names a manifest town (e.g. Suwanee, Duluth) but no retrieved chunk is from that town, so another town's evidence is never substituted. The 0.3 threshold is a hand-picked heuristic, not calibrated.
- **Stack:** FastAPI, psycopg, pgvector (hosted on Supabase in the author's setup, any Postgres with pgvector works), single-page vanilla-JS UI at `/`.

## Quickstart

Tests need no database or network:

```bash
git clone https://github.com/HighervGround/gtm-signal-rag.git
cd gtm-signal-rag
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
pytest -q
```

Full run (needs Postgres with pgvector):

```bash
cp .env.example .env                  # set DATABASE_URL
psql "$DATABASE_URL" -f sql/001_init.sql
python -m scripts.ingest --dry-run    # chunk counts, no DB writes
python -m scripts.ingest              # embed + insert (idempotent on source_url)
uvicorn app.main:app --reload         # http://localhost:8000, API docs at /docs
```

`sql/002_bge_384.sql` is only for migrating an existing database that was created with 1536-dim vectors, and it aborts if `chunks` is not empty.

The first ingest or query downloads the embedding model (needs network once).

## API

| Endpoint | Purpose |
|---|---|
| `GET /health` | Liveness |
| `GET /health/db` | DB connectivity + pgvector version (503 if unavailable) |
| `POST /query` | `question` (1-2000 chars, non-blank), `top_k` (1-100, default 5), optional `town`, `signal_tag`. Returns `answer`, `citations`, `retrieved_chunks`. Invalid input returns 422. |
| `GET /territory-brief` | Best-scoring signal per town, with citation and next step |

Example (shape only; values depend on your corpus):

```bash
curl -X POST localhost:8000/query -H 'Content-Type: application/json' \
  -d '{"question": "Which town is earliest in buying cycle", "top_k": 5}'
```

```json
{
  "answer": "St. Cloud, FL (Advisory): <extracted sentence>. Next: Engage finance/IT director before requirements lock.",
  "citations": [{"town": "St. Cloud", "state": "FL", "meeting_date": "2024-12-12", "page": 0, "source_url": "<pdf url>", "chunk_id": 0, "similarity": 0.0}],
  "retrieved_chunks": [{"chunk_id": 0, "content": "...", "document_id": 0, "town": "St. Cloud", "state": "FL", "similarity": 0.0}]
}
```

Questions with a detected intent (earliest, latest, money, next step, competitor) fetch more candidates and rerank by stage; "earliest" and "money" questions can return up to three towns.

## Tests

`pytest -q` runs 71 tests, all offline with a mocked database and embedder:

- ingest: chunking with page numbers, manifest loading, HTML/access-denied rejection, 384-dim embeddings
- query: refusal paths, filters, top_k, reranking, citation filtering, LIKE-wildcard escaping
- GTM rules: stage classification, intent detection, junk filtering, structured answers (`tests/test_gtm_eval.py`, synthetic fixtures)
- API: response shapes, input validation (422), error responses do not leak exception text

**Retrieval eval (needs a populated DB, not part of `pytest`):** `evals/questions.json` holds 11 labeled questions (7 answerable, 4 that should refuse). Run `python -m evals.run_eval` to get refusal accuracy plus town, stage and content hits. The scoring logic is unit-tested offline; no results are committed yet because they must come from a live run. The eval set is small and written by the author, so treat it as a regression check, not a benchmark. Earlier manual run: [docs/eval-results.md](./docs/eval-results.md).

## Design decisions and trade-offs

- **Local embeddings (bge-small, 384-dim, CPU/ONNX):** no API key or per-call cost; lower ceiling on semantic quality than larger hosted models.
- **Extractive, no LLM:** answers are traceable to a chunk, but less fluent than generated summaries.
- **Cosine + rules, no BM25 / full-text:** simple and inspectable; exact-keyword queries rely on the Python term boosts.
- **Refusal over guessing:** a false negative costs an AE a search; a fabricated signal costs credibility.

## Roadmap (not built)

- Parse HTML procurement portals (Suwanee, Duluth)
- More towns and meetings; per-town evaluation set
- New-signal alerts
