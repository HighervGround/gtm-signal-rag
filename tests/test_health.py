from fastapi.testclient import TestClient

from app import db
from app.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_health_db_ok(monkeypatch):
    monkeypatch.setattr(db, "check_db", lambda: {"pgvector": "0.8.0"})
    r = client.get("/health/db")
    assert r.status_code == 200
    assert r.json()["pgvector"] == "0.8.0"


def test_health_db_missing_extension(monkeypatch):
    monkeypatch.setattr(db, "check_db", lambda: {"pgvector": None})
    assert client.get("/health/db").status_code == 503


def test_health_db_unreachable(monkeypatch):
    def boom():
        raise RuntimeError("DATABASE_URL is not set")

    monkeypatch.setattr(db, "check_db", boom)
    assert client.get("/health/db").status_code == 503
