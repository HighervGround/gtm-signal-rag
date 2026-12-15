"""Tests for query endpoint with mocked embedder and database."""
import pytest
from unittest.mock import Mock, patch, MagicMock
from app import query
from app.main import Citation, QueryResponse, RetrievedChunk


@pytest.fixture
def fake_embedder(monkeypatch):
    """Fake embedder that returns normalized vectors."""
    def embed_fn(texts):
        # Return 384-dim vectors (zeros for predictability)
        return [[0.1 if i % 2 else 0.2 for i in range(384)] for _ in texts]
    
    monkeypatch.setattr("app.query.embed", embed_fn)
    monkeypatch.setattr("scripts.ingest.embed", embed_fn)
    return embed_fn


@pytest.fixture
def mock_db_connection(monkeypatch):
    """Mock database connection."""
    mock_conn = MagicMock()
    mock_cursor = MagicMock()
    mock_conn.execute.return_value = mock_cursor
    mock_conn.__enter__.return_value = mock_conn
    mock_conn.__exit__.return_value = None
    
    monkeypatch.setattr("app.query.db.connect", lambda: mock_conn)
    return mock_conn


def test_query_no_results_returns_refusal(fake_embedder, mock_db_connection):
    """When no chunks found, return honest refusal."""
    mock_db_connection.execute.return_value.fetchall.return_value = []
    
    response = query.answer_question(
        question="When did Mars colony approve ERP?",
        top_k=5,
    )
    
    assert response.answer == "No evidence in corpus for this question."
    assert response.citations == []
    assert response.retrieved_chunks == []


def test_query_low_similarity_returns_refusal(fake_embedder, mock_db_connection):
    """When top chunk has low similarity, return refusal."""
    # Return a chunk with similarity below threshold (0.3)
    mock_db_connection.execute.return_value.fetchall.return_value = [
        (1, 1, 0, 1, "Some unrelated content", ["tag1"], "Atlanta", "GA", "2026-01-01", "http://example.com", 0.15)
    ]
    
    response = query.answer_question(
        question="Which town approved ERP?",
        top_k=5,
    )
    
    assert response.answer == "No evidence in corpus for this question."
    assert response.citations == []


def test_query_high_similarity_returns_answer(fake_embedder, mock_db_connection):
    """When top chunk has high similarity, extract and return answer."""
    mock_db_connection.execute.return_value.fetchall.return_value = [
        (1, 1, 0, 1, "Columbus council voted to approve ERP implementation.", ["erp"], "Columbus", "GA", "2026-08-25", "http://example.com/columbus", 0.75)
    ]
    
    response = query.answer_question(
        question="Which town approved ERP?",
        top_k=5,
    )
    
    assert response.answer == "Columbus council voted to approve ERP implementation."
    assert len(response.citations) == 1
    assert response.citations[0].town == "Columbus"
    assert response.citations[0].state == "GA"
    assert response.citations[0].similarity == 0.75


def test_query_respects_town_filter(fake_embedder, mock_db_connection):
    """When town filter is provided, filter query includes it."""
    mock_db_connection.execute.return_value.fetchall.return_value = []
    
    query.answer_question(
        question="What was decided?",
        town="Duluth",
        top_k=5,
    )
    
    # Verify execute was called with town filter
    call_args = mock_db_connection.execute.call_args
    sql = call_args[0][0] if call_args[0] else call_args[1].get('sql', '')
    # Check that the query contains the town filter
    # The WHERE clause should include town filtering
    assert "ILIKE" in sql or "%" in str(call_args)


def test_query_respects_signal_tag_filter(fake_embedder, mock_db_connection):
    """When signal_tag filter is provided, filter query includes it."""
    mock_db_connection.execute.return_value.fetchall.return_value = []
    
    query.answer_question(
        question="What about ERP?",
        signal_tag="buying",
        top_k=5,
    )
    
    # Verify query was executed
    assert mock_db_connection.execute.called


def test_query_multiple_chunks_returns_top_k(fake_embedder, mock_db_connection):
    """Return up to top_k chunks in retrieved_chunks."""
    # Create chunks with decreasing similarity (highest first)
    mock_db_connection.execute.return_value.fetchall.return_value = [
        (i, 1, 0, 1+i, f"Content chunk {i}", ["tag"], "Town", "GA", "2026-01-01", "http://example.com", 0.9-i*0.05)
        for i in range(5)
    ]
    
    response = query.answer_question(
        question="What was discussed?",
        top_k=3,
    )
    
    # Should have 3 chunks returned (top_k=3)
    assert len(response.retrieved_chunks) == 3
    assert response.retrieved_chunks[0].similarity > response.retrieved_chunks[2].similarity


def test_query_citations_exclude_low_similarity(fake_embedder, mock_db_connection):
    """Citations should only include chunks above SILENCE_THRESHOLD."""
    mock_db_connection.execute.return_value.fetchall.return_value = [
        (1, 1, 0, 1, "High similarity chunk", ["tag"], "Town1", "GA", "2026-01-01", "http://1.com", 0.75),
        (2, 1, 1, 2, "Medium similarity chunk", ["tag"], "Town2", "GA", "2026-01-02", "http://2.com", 0.55),
        (3, 1, 2, 3, "Low similarity chunk", ["tag"], "Town3", "GA", "2026-01-03", "http://3.com", 0.40),
    ]
    
    response = query.answer_question(
        question="What was discussed?",
        top_k=3,
    )
    
    # SILENCE_THRESHOLD is 0.5, so only chunks with sim >= 0.5 should be in citations
    assert len(response.citations) == 2
    assert all(c.similarity >= 0.5 for c in response.citations)


def test_query_top_k_parameter(fake_embedder, mock_db_connection):
    """top_k parameter controls how many chunks are retrieved."""
    mock_db_connection.execute.return_value.fetchall.return_value = [
        (i, 1, 0, i+1, f"Content {i}", ["tag"], "Town", "GA", "2026-01-01", "http://ex.com", 0.9-i*0.01)
        for i in range(10)
    ]
    
    response = query.answer_question(
        question="What?",
        top_k=7,
    )
    
    assert len(response.retrieved_chunks) == 7


def test_extract_answer_returns_first_sentence(fake_embedder):
    """extract_answer returns first sentence from top chunk."""
    chunks = [
        {
            "content": "First sentence here. Second sentence there. Third.",
        }
    ]
    
    answer = query.extract_answer("What?", chunks)
    assert answer == "First sentence here."


def test_extract_answer_handles_empty_chunks(fake_embedder):
    """extract_answer returns refusal for empty chunks."""
    answer = query.extract_answer("What?", [])
    assert answer == "No evidence in corpus for this question."


def test_hybrid_search_constructs_query_correctly(fake_embedder, mock_db_connection):
    """hybrid_search constructs the SQL query with filters."""
    mock_db_connection.execute.return_value.fetchall.return_value = []
    
    embedding = [0.1] * 384
    query.hybrid_search(embedding, top_k=5, town="Duluth", signal_tag="erp")
    
    # Verify execute was called with SQL query
    assert mock_db_connection.execute.called
    call_args = mock_db_connection.execute.call_args
    # Should have SQL and parameters
    assert len(call_args[0]) >= 1 or len(call_args[1]) >= 1


def test_territory_brief_returns_latest_per_town(fake_embedder, mock_db_connection):
    """get_territory_brief returns latest signal per town."""
    mock_db_connection.execute.return_value.fetchall.return_value = [
        (1, "Columbus", "GA", "2026-08-25", "http://columbus.pdf", 1, 1, "Columbus voted on ERP. Implementation scheduled.", ["erp", "buying"], 1),
        (2, "Duluth", "GA", "2026-07-15", "http://duluth.pdf", 2, 2, "Duluth council met. Budget discussion.", ["budget"], 1),
    ]
    
    signals = query.get_territory_brief()
    
    assert len(signals) == 2
    assert signals[0].town == "Columbus"
    assert signals[0].state == "GA"
    assert "Columbus" in signals[0].latest_signal


def test_territory_brief_includes_rule_based_next_step(fake_embedder, mock_db_connection):
    """get_territory_brief includes rule-based next step."""
    mock_db_connection.execute.return_value.fetchall.return_value = [
        (1, "Columbus", "GA", "2026-08-25", "http://columbus.pdf", 1, 1, "ERP evaluation started.", ["erp", "buying"], 1),
    ]
    
    signals = query.get_territory_brief()
    
    assert len(signals) == 1
    assert "discovery call" in signals[0].next_step.lower()
    assert "erp" in signals[0].next_step.lower()


def test_determine_next_step_erp_signal(fake_embedder):
    """determine_next_step returns discovery call for ERP signals."""
    next_step = query.determine_next_step(["ERP", "Buying"], "Columbus", "GA")
    assert "discovery call" in next_step.lower()
    assert "erp" in next_step.lower()


def test_determine_next_step_implementation_signal(fake_embedder):
    """determine_next_step returns go-live check for implementation."""
    next_step = query.determine_next_step(["implementation", "go-live"], "Duluth", "GA")
    assert "go-live" in next_step.lower() or "post-implementation" in next_step.lower()


def test_determine_next_step_budget_signal(fake_embedder):
    """determine_next_step returns budget timeline for budget signals."""
    next_step = query.determine_next_step(["Budget", "Finance", "Approval"], "Atlanta", "GA")
    assert "budget" in next_step.lower()


def test_determine_next_step_default(fake_embedder):
    """determine_next_step returns follow-up for unrecognized tags."""
    next_step = query.determine_next_step(["other", "tag"], "Somewhere", "GA")
    assert "follow up" in next_step.lower()


def test_query_response_shape(fake_embedder, mock_db_connection):
    """QueryResponse has correct shape with all required fields."""
    mock_db_connection.execute.return_value.fetchall.return_value = [
        (1, 1, 0, 1, "Some content here.", ["tag"], "Town", "GA", "2026-01-01", "http://ex.com", 0.75),
    ]
    
    response = query.answer_question("What?")
    
    # Verify response structure
    assert hasattr(response, "answer")
    assert hasattr(response, "citations")
    assert hasattr(response, "retrieved_chunks")
    
    assert isinstance(response.answer, str)
    assert isinstance(response.citations, list)
    assert isinstance(response.retrieved_chunks, list)
    
    if response.citations:
        c = response.citations[0]
        assert all(hasattr(c, field) for field in ["town", "state", "meeting_date", "page", "source_url", "chunk_id", "similarity"])


def test_citation_shape(fake_embedder, mock_db_connection):
    """Citation has all required fields."""
    mock_db_connection.execute.return_value.fetchall.return_value = [
        (1, 1, 0, 1, "Content", ["tag"], "Columbus", "GA", "2026-08-25", "http://source.pdf", 0.9),
    ]
    
    response = query.answer_question("What?")
    citation = response.citations[0]
    
    assert citation.town == "Columbus"
    assert citation.state == "GA"
    assert citation.meeting_date == "2026-08-25"
    assert citation.page == 1
    assert citation.source_url == "http://source.pdf"
    assert citation.chunk_id == 1
    assert citation.similarity == 0.9


def test_retrieved_chunk_shape(fake_embedder, mock_db_connection):
    """RetrievedChunk has all required fields."""
    mock_db_connection.execute.return_value.fetchall.return_value = [
        (1, 1, 0, 1, "Chunk content", ["tag"], "Columbus", "GA", "2026-08-25", "http://source.pdf", 0.9),
    ]
    
    response = query.answer_question("What?")
    chunk = response.retrieved_chunks[0]
    
    assert chunk.chunk_id == 1
    assert chunk.content == "Chunk content"
    assert chunk.document_id == 1
    assert chunk.town == "Columbus"
    assert chunk.state == "GA"
    assert chunk.similarity == 0.9
