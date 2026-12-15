"""Ingest council PDFs: download/read -> per-page text -> chunk -> embed -> insert.

Usage:
    python -m scripts.ingest --dry-run            # no DB writes, no embedding
    python -m scripts.ingest                      # ingest manifest
    python -m scripts.ingest --only Duluth
    python -m scripts.ingest --pdf path.pdf --town X --state GA --date 2025-01-01 --tags a,b
"""
import argparse
import io
import json
import re
import sys
from datetime import date, datetime
from pathlib import Path
from urllib.parse import urlparse

import httpx
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data" / "manifest.json"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
EMBED_DIM = 384
# ~0.75 words per token (estimate; bge-small max is 512 tokens, so 400 leaves headroom)
WORDS_PER_TOKEN = 0.75
CHUNK_TOKENS = 400
OVERLAP_TOKENS = 50

DATE_RE = re.compile(
    r"\b(January|February|March|April|May|June|July|August|September|October|November|December)"
    r"\s+(\d{1,2}),?\s+(\d{4})\b"
)


def load_manifest(path: Path = MANIFEST) -> list[dict]:
    docs = json.loads(path.read_text())
    for d in docs:
        missing = {"town", "state", "source_url", "signal_tags"} - d.keys()
        if missing:
            raise ValueError(f"manifest entry {d.get('town')} missing {missing}")
    return docs


def fetch_pdf(source: str, town: str | None = None) -> bytes:
    """Fetch PDF from source, preferring local data/pdfs/<town>.pdf if available."""
    # Try local file first if town is provided
    if town:
        local_path = ROOT / "data" / "pdfs" / f"{town}.pdf"
        if local_path.exists():
            data = local_path.read_bytes()
            if data.startswith(b"%PDF"):
                return data
    
    # Then try provided source
    if not source.startswith(("http://", "https://")):
        data = Path(source).read_bytes()
        if not data.startswith(b"%PDF"):
            raise ValueError(f"not a PDF (file exists but invalid magic bytes)")
        return data
    
    # Download from URL
    r = httpx.get(source, follow_redirects=True, timeout=60,
                  headers={"User-Agent": "Mozilla/5.0 gtm-signal-rag"})
    r.raise_for_status()
    
    # Check for HTML or access denied responses
    content_type = r.headers.get('content-type', '').lower()
    if 'html' in content_type or '403' in str(r.status_code) or '401' in str(r.status_code):
        raise ValueError(f"access denied or HTML response (content-type: {content_type})")
    
    if not r.content:
        raise ValueError("empty response from server")
    
    if not r.content.startswith(b"%PDF"):
        raise ValueError(f"not a PDF (content-type {r.headers.get('content-type')})")
    
    return r.content


def extract_pages(data: bytes) -> list[tuple[int, str]]:
    reader = PdfReader(io.BytesIO(data))
    return [(i + 1, p.extract_text() or "") for i, p in enumerate(reader.pages)]


def chunk_pages(pages: list[tuple[int, str]], chunk_tokens: int = CHUNK_TOKENS,
                overlap_tokens: int = OVERLAP_TOKENS) -> list[dict]:
    """Sliding word window across the whole doc; each chunk's page is where it starts."""
    size = max(1, int(chunk_tokens * WORDS_PER_TOKEN))
    step = max(1, size - int(overlap_tokens * WORDS_PER_TOKEN))
    words: list[tuple[int, str]] = [(pn, w) for pn, t in pages for w in t.split()]
    chunks, start = [], 0
    while start < len(words):
        window = words[start:start + size]
        chunks.append({"chunk_index": len(chunks), "page": window[0][0],
                       "content": " ".join(w for _, w in window)})
        if start + size >= len(words):
            break
        start += step
    return chunks


def find_meeting_date(pages: list[tuple[int, str]]) -> date | None:
    for _, text in pages[:2]:
        m = DATE_RE.search(text)
        if m:
            return datetime.strptime(" ".join(m.groups()).replace(",", ""), "%B %d %Y").date()
    return None


_model = None


def embed(texts: list[str]) -> list[list[float]]:
    global _model
    if _model is None:
        from fastembed import TextEmbedding
        _model = TextEmbedding(model_name=EMBED_MODEL)
    return [v.tolist() for v in _model.embed(texts)]


def filename_for(source: str) -> str:
    p = urlparse(source)
    name = Path(p.path).name or "document"
    return name if name.lower().endswith(".pdf") else name + ".pdf"


def store(conn, doc: dict, meeting_date: date, chunks: list[dict],
          vectors: list[list[float]], filename: str) -> str:
    """Idempotent on source_url: an already-ingested URL is skipped."""
    if conn.execute("select 1 from documents where source_url = %s",
                    (doc["source_url"],)).fetchone():
        return "skipped (already ingested)"
    with conn.transaction():
        doc_id = conn.execute(
            "insert into documents (town, state, meeting_date, source_url, filename) "
            "values (%s,%s,%s,%s,%s) returning id",
            (doc["town"], doc["state"], meeting_date, doc["source_url"], filename),
        ).fetchone()[0]
        for c, v in zip(chunks, vectors):
            conn.execute(
                "insert into chunks (document_id, chunk_index, page, content, signal_tags, embedding) "
                "values (%s,%s,%s,%s,%s,%s::vector)",
                (doc_id, c["chunk_index"], c["page"], c["content"], doc["signal_tags"],
                 "[" + ",".join(map(str, v)) + "]"),
            )
    return f"inserted {len(chunks)} chunks"


def process(doc: dict, conn, dry_run: bool) -> str:
    source = doc.get("pdf") or doc["source_url"]
    try:
        pages = extract_pages(fetch_pdf(source, town=doc.get("town")))
    except (ValueError, IOError) as e:
        return str(e)
    
    if not pages:
        return "empty PDF or no extractable text"
    
    chunks = chunk_pages(pages)
    if not chunks:
        return "no extractable text (scanned PDF?)"
    
    if dry_run:
        return f"{len(pages)} pages -> {len(chunks)} chunks (dry run)"
    
    if conn.execute("select 1 from documents where source_url = %s",
                    (doc["source_url"],)).fetchone():
        return "skipped (already ingested)"
    
    md = doc.get("meeting_date")
    md = date.fromisoformat(md) if md else find_meeting_date(pages)
    if md is None:
        return "meeting_date not in manifest and not found in text; add it to manifest"
    
    vectors = embed([c["content"] for c in chunks])
    assert len(vectors) == len(chunks)
    assert all(len(v) == EMBED_DIM for v in vectors), f"expected {EMBED_DIM}-dim embeddings"
    return store(conn, doc, md, chunks, vectors, filename_for(doc["source_url"]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", help="town name from manifest")
    ap.add_argument("--pdf", help="local PDF path (use with --town/--state/--date/--tags)")
    ap.add_argument("--town"); ap.add_argument("--state")
    ap.add_argument("--date"); ap.add_argument("--tags", default="")
    args = ap.parse_args(argv)

    if args.pdf:
        docs = [{"town": args.town, "state": args.state, "source_url": args.pdf,
                 "meeting_date": args.date, "signal_tags": [t for t in args.tags.split(",") if t]}]
    else:
        docs = load_manifest()
        if args.only:
            docs = [d for d in docs if d["town"].lower() == args.only.lower()]

    conn = None
    if not args.dry_run:
        from app import db
        conn = db.connect()
    failures = 0
    skips = 0
    for d in docs:
        try:
            result = process(d, conn, args.dry_run)
            if result.startswith("skipped"):
                skips += 1
        except Exception as e:
            failures += 1
            result = f"ERROR {type(e).__name__}: {e}"
        print(f"{d['town']}, {d['state']}: {result}")
    if conn:
        conn.commit()
        conn.close()
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
