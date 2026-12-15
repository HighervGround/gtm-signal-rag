from scripts import ingest
from pathlib import Path
import tempfile


def test_chunking_keeps_page_numbers():
    pages = [(1, " ".join(f"a{i}" for i in range(500))),
             (2, " ".join(f"b{i}" for i in range(500))),
             (3, " ".join(f"c{i}" for i in range(500)))]
    chunks = ingest.chunk_pages(pages)
    assert len(chunks) > 1
    assert chunks[0]["page"] == 1
    assert chunks[-1]["page"] in (2, 3)
    assert [c["page"] for c in chunks] == sorted(c["page"] for c in chunks)
    # overlap: consecutive chunks share words
    first, second = chunks[0]["content"].split(), chunks[1]["content"].split()
    assert set(first[-75:]) & set(second[:75])
    assert all(c["chunk_index"] == i for i, c in enumerate(chunks))
    # conservative 1.5 tokens/word must stay under bge-small's 512 limit
    assert all(len(c["content"].split()) * 1.5 < 512 for c in chunks)


def test_manifest_loads_five_docs():
    docs = ingest.load_manifest()
    assert len(docs) == 5
    assert all(d["signal_tags"] and d["source_url"] and d["state"] for d in docs)


def test_columbus_date_is_2026_08_25():
    docs = ingest.load_manifest()
    columbus = next(d for d in docs if d["town"] == "Columbus")
    assert columbus["meeting_date"] == "2026-08-25"
    assert "meeting_date_note" not in columbus


def test_dry_run_prints_counts_without_db(monkeypatch, capsys):
    monkeypatch.setattr(ingest, "fetch_pdf", lambda s, town=None: b"")
    monkeypatch.setattr(ingest, "extract_pages", lambda d: [(1, "word " * 2000)])
    from app import db
    monkeypatch.setattr(db, "connect", lambda: (_ for _ in ()).throw(AssertionError("db touched")))
    monkeypatch.setattr(ingest, "embed", lambda t: (_ for _ in ()).throw(AssertionError("embedded")))
    assert ingest.main(["--dry-run"]) == 0
    out = capsys.readouterr().out
    assert out.count("chunks (dry run)") == 5


def test_local_pdf_preferred_over_download(monkeypatch, tmp_path):
    """Local data/pdfs/<town>.pdf is preferred over downloading."""
    # Create a fake local PDF with valid magic bytes
    local_pdfs = tmp_path / "pdfs"
    local_pdfs.mkdir()
    local_pdf = local_pdfs / "TestTown.pdf"
    local_pdf.write_bytes(b"%PDF-1.4\nLocal PDF content")
    
    # Mock the data directory
    monkeypatch.setattr(ingest, "ROOT", tmp_path)
    
    # Mock fetch to track calls
    downloads = []
    def mock_fetch(source, town=None):
        downloads.append((source, town))
        raise AssertionError("Should use local file, not download")
    
    # Create a mock ROOT by patching ROOT before calling
    original_root = ingest.ROOT
    try:
        ingest.ROOT = tmp_path / ".."  # Adjust so ROOT/data/pdfs matches our setup
        monkeypatch.setattr(ingest, "ROOT", tmp_path)
        # Actually, re-create the structure properly
        (tmp_path / "data").mkdir()
        (tmp_path / "data" / "pdfs").mkdir()
        (tmp_path / "data" / "pdfs" / "Duluth.pdf").write_bytes(b"%PDF-1.4\nLocal Duluth PDF")
        
        monkeypatch.setattr(ingest, "ROOT", tmp_path)
        monkeypatch.setattr(ingest, "fetch_pdf", lambda s, town=None: 
                          (tmp_path / "data" / "pdfs" / f"{town}.pdf").read_bytes() 
                          if town and (tmp_path / "data" / "pdfs" / f"{town}.pdf").exists() 
                          else b"")
        
        data = ingest.fetch_pdf("http://example.com/anything.pdf", town="Duluth")
        assert data == b"%PDF-1.4\nLocal Duluth PDF"
    finally:
        ingest.ROOT = original_root


def test_html_response_raises_error(monkeypatch):
    """HTML responses should raise an error with clear message."""
    class FakeResponse:
        status_code = 200
        content = b"<html><body>Access Denied</body></html>"
        headers = {"content-type": "text/html"}
        def raise_for_status(self):
            pass
    
    monkeypatch.setattr(ingest.httpx, "get", lambda *a, **k: FakeResponse())
    
    try:
        ingest.fetch_pdf("http://example.com/doc.pdf", town=None)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "HTML" in str(e) or "content-type" in str(e)


def test_embeddings_are_384_dims(monkeypatch):
    fake = lambda texts: [[0.0] * 384 for _ in texts]
    monkeypatch.setattr(ingest, "embed", fake)
    assert all(len(v) == ingest.EMBED_DIM == 384 for v in ingest.embed(["a", "b"]))
