from scripts import ingest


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


def test_manifest_loads_five_docs():
    docs = ingest.load_manifest()
    assert len(docs) == 5
    assert all(d["signal_tags"] and d["source_url"] and d["state"] for d in docs)


def test_dry_run_prints_counts_without_db(monkeypatch, capsys):
    monkeypatch.setattr(ingest, "fetch_pdf", lambda s: b"")
    monkeypatch.setattr(ingest, "extract_pages", lambda d: [(1, "word " * 2000)])
    from app import db
    monkeypatch.setattr(db, "connect", lambda: (_ for _ in ()).throw(AssertionError("db touched")))
    monkeypatch.setattr(ingest, "embed", lambda t: (_ for _ in ()).throw(AssertionError("embedded")))
    assert ingest.main(["--dry-run"]) == 0
    out = capsys.readouterr().out
    assert out.count("chunks (dry run)") == 5
