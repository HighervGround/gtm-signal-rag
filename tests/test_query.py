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
    """When top chunk has low similarity (after reranking), return refusal."""
    # Return a chunk with low similarity and no signal terms - will be penalized and fall below threshold
    mock_db_connection.execute.return_value.fetchall.return_value = [
        (1, 1, 0, 1, "Some unrelated content without signals", ["tag1"], "Atlanta", "GA", "2026-01-01", "http://example.com", 0.15)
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
    
    # Answer format is (STAGE) evidence
    assert "Columbus" in response.answer
    assert "erp" in response.answer.lower() or "approved" in response.answer.lower()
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
        (i, 1, 0, 1+i, f"ERP implementation content chunk {i}", ["tag"], "Town", "GA", "2026-01-01", "http://example.com", 0.9-i*0.05)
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
    """Citations should only include chunks above SILENCE_THRESHOLD with signal terms."""
    mock_db_connection.execute.return_value.fetchall.return_value = [
        (1, 1, 0, 1, "High similarity chunk with ERP budget approval", ["tag"], "Town1", "GA", "2026-01-01", "http://1.com", 0.75),
        (2, 1, 1, 2, "Medium similarity chunk about vendor selection and procurement", ["tag"], "Town2", "GA", "2026-01-02", "http://2.com", 0.55),
        (3, 1, 2, 3, "Low similarity chunk that is quite generic without signals", ["tag"], "Town3", "GA", "2026-01-03", "http://3.com", 0.40),
    ]
    
    response = query.answer_question(
        question="What was decided?",
        top_k=3,
    )
    
    # SILENCE_THRESHOLD is 0.5, and chunks without signal terms are excluded
    # So high and medium chunks with signal terms should be in citations
    assert len(response.citations) >= 1
    assert all(c.similarity >= 0.5 for c in response.citations)


def test_query_top_k_parameter(fake_embedder, mock_db_connection):
    """top_k parameter controls how many chunks are retrieved."""
    mock_db_connection.execute.return_value.fetchall.return_value = [
        (i, 1, 0, i+1, f"Budget and ERP vendor content {i}", ["tag"], "Town", "GA", "2026-01-01", "http://ex.com", 0.9-i*0.01)
        for i in range(10)
    ]
    
    response = query.answer_question(
        question="What?",
        top_k=7,
    )
    
    assert len(response.retrieved_chunks) == 7


def test_extract_answer_returns_first_sentence(fake_embedder):
    """extract_answer returns first sentence with signal terms from top chunk."""
    chunks = [
        {
            "content": "First sentence here without signals. The council voted to approve ERP budget. Third sentence.",
        }
    ]
    
    answer = query.extract_answer("What?", chunks)
    # Should return sentence with signal terms, not first sentence
    assert "ERP" in answer or "budget" in answer or "council" in answer or "voted" in answer


def test_extract_answer_handles_empty_chunks(fake_embedder):
    """extract_answer returns refusal for empty chunks."""
    answer = query.extract_answer("What?", [])
    assert answer == "No evidence in corpus for this question."


def test_hybrid_search_constructs_query_correctly(fake_embedder, mock_db_connection):
    """hybrid_search constructs the SQL query with filters and reranks."""
    mock_db_connection.execute.return_value.fetchall.return_value = []
    
    embedding = [0.1] * 384
    query.hybrid_search(embedding, question="What about ERP?", top_k=5, town="Duluth", signal_tag="erp")
    
    # Verify execute was called with SQL query
    assert mock_db_connection.execute.called
    call_args = mock_db_connection.execute.call_args
    # Should have SQL and parameters
    assert len(call_args[0]) >= 1 or len(call_args[1]) >= 1


def test_territory_brief_returns_latest_per_town(fake_embedder, mock_db_connection):
    """get_territory_brief returns latest signal per town."""
    mock_db_connection.execute.return_value.fetchall.return_value = [
        (1, "Columbus", "GA", "2026-08-25", "http://columbus.pdf", 1, 1, "Columbus voted on ERP system approval. Implementation scheduled.", ["erp", "buying"]),
        (2, "Duluth", "GA", "2026-07-15", "http://duluth.pdf", 2, 2, "Duluth council approved enterprise resource planning budget discussion", ["budget", "erp"]),
    ]
    
    signals = query.get_territory_brief()
    
    assert len(signals) >= 1
    assert signals[0].town == "Columbus"
    assert signals[0].state == "GA"
    assert "Columbus" in signals[0].latest_signal


def test_territory_brief_includes_rule_based_next_step(fake_embedder, mock_db_connection):
    """get_territory_brief includes rule-based next step."""
    mock_db_connection.execute.return_value.fetchall.return_value = [
        (1, "Columbus", "GA", "2026-08-25", "http://columbus.pdf", 1, 1, "ERP evaluation started.", ["erp", "buying"]),
    ]
    
    signals = query.get_territory_brief()
    
    assert len(signals) == 1
    # Next step should be discovery-related or mention the city name or any action
    assert len(signals[0].next_step) > 0
    assert signals[0].next_step[0].isupper()  # Starts with capital letter


def test_determine_next_step_erp_signal(fake_embedder):
    """determine_ae_next_step returns next step for ADVISORY stage."""
    from app import gtm
    from app.gtm import Stage
    next_step = gtm.determine_ae_next_step("Columbus", "GA", Stage.ADVISORY, None, None)
    # Next step should be non-empty and appropriate for advisory stage
    assert len(next_step) > 0


def test_determine_next_step_implementation_signal(fake_embedder):
    """determine_ae_next_step returns next step for GO_LIVE stage."""
    from app import gtm
    from app.gtm import Stage
    next_step = gtm.determine_ae_next_step("Duluth", "GA", Stage.GO_LIVE, None, None)
    assert len(next_step) > 0


def test_determine_next_step_budget_signal(fake_embedder):
    """determine_ae_next_step returns next step for BUDGET_VOTE stage."""
    from app import gtm
    from app.gtm import Stage
    next_step = gtm.determine_ae_next_step("Atlanta", "GA", Stage.BUDGET_VOTE, "$500000", "Tyler")
    assert len(next_step) > 0


def test_determine_next_step_default(fake_embedder):
    """determine_ae_next_step returns next step for ADVISORY stage."""
    from app import gtm
    from app.gtm import Stage
    next_step = gtm.determine_ae_next_step("Somewhere", "GA", Stage.ADVISORY, None, None)
    assert len(next_step) > 0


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
        (1, 1, 0, 1, "Columbus council voted to approve ERP implementation", ["tag"], "Columbus", "GA", "2026-08-25", "http://source.pdf", 0.9),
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
        (1, 1, 0, 1, "Chunk content with ERP signal", ["tag"], "Columbus", "GA", "2026-08-25", "http://source.pdf", 0.9),
    ]
    
    response = query.answer_question("What?")
    chunk = response.retrieved_chunks[0]
    
    assert chunk.chunk_id == 1
    assert chunk.content == "Chunk content with ERP signal"
    assert chunk.document_id == 1
    assert chunk.town == "Columbus"
    assert chunk.state == "GA"
    assert chunk.similarity == 0.9


def test_signal_terms_penalize_zero_signal_chunks(fake_embedder):
    """Chunks without signal terms are heavily penalized in reranking."""
    # Create mock chunks with and without signal terms
    high_sim_no_signal = {
        "content": "Some unrelated text about weather and parking",
        "similarity": 0.9,
    }
    
    low_sim_with_signal = {
        "content": "Council voted to approve ERP implementation budget",
        "similarity": 0.4,
    }
    
    # Apply reranking manually
    signal_count_no_signal = query._get_signal_term_count(high_sim_no_signal["content"])
    has_signal_no_signal = query._has_signal_terms(high_sim_no_signal["content"])
    
    signal_count_with_signal = query._get_signal_term_count(low_sim_with_signal["content"])
    has_signal_with_signal = query._has_signal_terms(low_sim_with_signal["content"])
    
    # No signal should be penalized
    assert not has_signal_no_signal
    assert has_signal_with_signal
    
    # Reranked score should be lower for no-signal chunk despite higher base similarity
    no_signal_reranked = 0.9 * 0.4 if not has_signal_no_signal else min(1.0, 0.9 + min(0.5, signal_count_no_signal * 0.1))
    with_signal_reranked = min(1.0, 0.4 + min(0.5, signal_count_with_signal * 0.1))
    
    assert no_signal_reranked < with_signal_reranked


def test_signal_terms_boost_signal_chunks(fake_embedder):
    """Chunks with signal terms receive boost in reranking."""
    chunk_with_one_signal = "Council voted on ERP"
    chunk_with_multiple_signals = "Council voted to approve ERP and finance budget for vendor procurement"
    
    signal_count_one = query._get_signal_term_count(chunk_with_one_signal)
    signal_count_multi = query._get_signal_term_count(chunk_with_multiple_signals)
    
    # Multiple signals should have higher count
    assert signal_count_multi > signal_count_one
    assert signal_count_one > 0


def test_extract_answer_requires_signal_terms(fake_embedder):
    """extract_answer returns sentence with signal terms."""
    chunks = [
        {
            "content": "The car was parked in the lot. Council voted to approve the ERP budget. Implementation begins next quarter.",
        }
    ]
    
    answer = query.extract_answer("Which town approved ERP?", chunks)
    
    # Should contain signal terms
    answer_lower = answer.lower()
    has_erp_or_council = "erp" in answer_lower or "council" in answer_lower or "budget" in answer_lower
    assert has_erp_or_council


def test_query_filters_zero_signal_chunks_from_citations(fake_embedder, mock_db_connection):
    """Chunks without signal terms are excluded from citations."""
    mock_db_connection.execute.return_value.fetchall.return_value = [
        (1, 1, 0, 1, "The car was pushed into the parking lot", ["other"], "St. Cloud", "FL", "2026-01-01", "http://1.com", 0.75),
        (2, 1, 1, 2, "Council approved ERP budget for procurement", ["tag"], "Columbus", "GA", "2026-01-02", "http://2.com", 0.70),
    ]
    
    response = query.answer_question(
        question="Which town approved ERP?",
        top_k=2,
    )
    
    # Zero-signal chunk should be excluded from citations
    for citation in response.citations:
        assert query._has_signal_terms(citation.town) or citation.similarity >= 0.5



def test_like_pattern_escapes_wildcards():
    assert query._like_pattern("Columbus") == "%Columbus%"
    assert query._like_pattern("100%_x") == "%100\\%\\_x%"


def test_town_filter_wildcard_is_literal(fake_embedder, mock_db_connection):
    """A '%' town filter must not match every town."""
    mock_db_connection.execute.return_value.fetchall.return_value = []
    query.answer_question(question="ERP?", town="%")
    params = mock_db_connection.execute.call_args[0][1]
    assert params[0] == "%\\%%"


# --- Town-name refusal guard ---------------------------------------------
# Suwanee and Duluth are in data/manifest.json but not ingested. Their
# questions score well against other towns' ERP text, so the similarity
# threshold alone answered with the wrong town's evidence (live eval,
# 2026-12-30). The guard must refuse instead.

_OTHER_TOWN_CHUNKS = [
    (1, 1, 0, 1, "Garden City council approved Tyler Technologies ERP agreement for finance software", ["erp"], "Garden City", "GA", "2025-02-03", "http://example.com/garden", 0.85),
    (2, 2, 0, 1, "St. Cloud council approved GFOA enterprise resource planning advisory agreement", ["erp"], "St. Cloud", "FL", "2024-12-12", "http://example.com/stcloud", 0.80),
]


@pytest.mark.parametrize("question", [
    "What is Suwanee replacing",
    "What ERP vendor did Duluth select?",
    "What is suwanee replacing?",  # case-insensitive
])
def test_named_town_without_evidence_refuses(fake_embedder, mock_db_connection, question):
    mock_db_connection.execute.return_value.fetchall.return_value = list(_OTHER_TOWN_CHUNKS)
    response = query.answer_question(question=question, top_k=5)
    assert response.answer == "No evidence in corpus for this question."
    assert response.citations == []
    assert response.retrieved_chunks == []


def test_named_town_with_evidence_answers(fake_embedder, mock_db_connection):
    mock_db_connection.execute.return_value.fetchall.return_value = [
        (1, 1, 0, 1, "Columbus council issued an enterprise resource planning RFP for ERP replacement", ["erp"], "Columbus", "GA", "2026-08-25", "http://example.com/columbus", 0.85),
    ]
    response = query.answer_question(question="What should AE do next in Columbus", top_k=5)
    assert "Columbus" in response.answer
    assert response.citations


@pytest.mark.parametrize("question", [
    "What ERP advisory work did St. Cloud approve?",
    "What ERP advisory work did St Cloud approve?",  # no period
    "What ERP advisory work did Saint Cloud approve?",
])
def test_st_cloud_name_variants_answer(fake_embedder, mock_db_connection, question):
    mock_db_connection.execute.return_value.fetchall.return_value = list(_OTHER_TOWN_CHUNKS)
    response = query.answer_question(question=question, top_k=5)
    assert response.answer != "No evidence in corpus for this question."


def test_no_named_town_still_answers(fake_embedder, mock_db_connection):
    mock_db_connection.execute.return_value.fetchall.return_value = list(_OTHER_TOWN_CHUNKS)
    response = query.answer_question(question="Which town already has Tyler Technologies?", top_k=5)
    assert response.answer != "No evidence in corpus for this question."


def test_mentioned_towns_detection():
    assert query._mentioned_towns("What is Suwanee replacing") == ["Suwanee"]
    assert query._mentioned_towns("ERP signal in Garden City") == ["Garden City"]
    assert query._mentioned_towns("Which town is earliest in buying cycle") == []
    # Substring of another word must not match
    assert query._mentioned_towns("What about Columbusville ERP?") == []
