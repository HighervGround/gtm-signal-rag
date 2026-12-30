"""Integration tests for query endpoints."""
import pytest
from fastapi.testclient import TestClient
from app.main import app


@pytest.fixture
def client():
    return TestClient(app)


def test_index_endpoint(client):
    """GET / returns the main UI page with title and question form."""
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers.get("content-type", "")
    
    # Check for key HTML elements
    content = response.text
    assert "GTM Signal RAG" in content
    assert "Ask a Question" in content
    assert "queryInput" in content  # textarea ID
    assert "Territory Brief" in content


def test_health_endpoint(client):
    """Health check endpoint works."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_query_endpoint_shape(client, monkeypatch):
    """POST /query returns correct response shape."""
    # Mock the query module to avoid DB access
    def mock_answer(question, top_k=5, town=None, signal_tag=None):
        from app.main import Citation, QueryResponse, RetrievedChunk
        return QueryResponse(
            answer="Test answer.",
            citations=[
                Citation(
                    town="TestTown",
                    state="TS",
                    meeting_date="2026-01-01",
                    page=1,
                    source_url="http://test.com",
                    chunk_id=1,
                    similarity=0.9,
                )
            ],
            retrieved_chunks=[
                RetrievedChunk(
                    chunk_id=1,
                    content="Test content",
                    document_id=1,
                    town="TestTown",
                    state="TS",
                    similarity=0.9,
                )
            ],
        )
    
    monkeypatch.setattr("app.query.answer_question", mock_answer)
    
    response = client.post("/query", json={
        "question": "What is happening?",
        "top_k": 5,
    })
    
    assert response.status_code == 200
    data = response.json()
    assert "answer" in data
    assert "citations" in data
    assert "retrieved_chunks" in data


def test_query_endpoint_with_filters(client, monkeypatch):
    """POST /query accepts town and signal_tag filters."""
    received_args = {}
    
    def mock_answer(question, top_k=5, town=None, signal_tag=None):
        received_args.update({"question": question, "top_k": top_k, "town": town, "signal_tag": signal_tag})
        from app.main import QueryResponse
        return QueryResponse(answer="Test", citations=[], retrieved_chunks=[])
    
    monkeypatch.setattr("app.query.answer_question", mock_answer)
    
    response = client.post("/query", json={
        "question": "ERP signal?",
        "top_k": 10,
        "town": "Columbus",
        "signal_tag": "buying",
    })
    
    assert response.status_code == 200
    assert received_args["question"] == "ERP signal?"
    assert received_args["top_k"] == 10
    assert received_args["town"] == "Columbus"
    assert received_args["signal_tag"] == "buying"


def test_territory_brief_endpoint(client, monkeypatch):
    """GET /territory-brief returns list of territory signals."""
    def mock_brief():
        from app.main import Citation, TerritorySignal
        return [
            TerritorySignal(
                town="Columbus",
                state="GA",
                latest_signal="Columbus voted on ERP.",
                tags=["erp"],
                meeting_date="2026-08-25",
                citation=Citation(
                    town="Columbus",
                    state="GA",
                    meeting_date="2026-08-25",
                    page=1,
                    source_url="http://columbus.pdf",
                    chunk_id=1,
                    similarity=1.0,
                ),
                next_step="Schedule discovery call for Columbus, GA ERP evaluation",
            )
        ]
    
    monkeypatch.setattr("app.query.get_territory_brief", mock_brief)
    
    response = client.get("/territory-brief")
    
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    assert len(data) > 0
    signal = data[0]
    assert "town" in signal
    assert "state" in signal
    assert "latest_signal" in signal
    assert "tags" in signal
    assert "meeting_date" in signal
    assert "citation" in signal
    assert "next_step" in signal


@pytest.mark.parametrize("payload", [
    {"question": ""},
    {"question": "   "},
    {"question": "x" * 2001},
    {"question": "ok", "top_k": 0},
    {"question": "ok", "top_k": 101},
    {},
])
def test_query_rejects_invalid_input(client, monkeypatch, payload):
    """Invalid requests are rejected with 422 before touching embeddings or the DB."""
    def boom(**kwargs):
        raise AssertionError("answer_question must not be called")
    monkeypatch.setattr("app.query.answer_question", boom)
    assert client.post("/query", json=payload).status_code == 422


def test_query_error_does_not_leak_exception_text(client, monkeypatch):
    def fail(**kwargs):
        raise RuntimeError("postgresql://user:secret@host/db")
    monkeypatch.setattr("app.query.answer_question", fail)
    r = client.post("/query", json={"question": "ERP?"})
    assert r.status_code == 500
    assert "secret" not in r.text
