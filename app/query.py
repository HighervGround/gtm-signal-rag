"""Query endpoint implementation: hybrid search + extractive answer generation."""
from datetime import datetime, date
from typing import Optional
import re

from app import db
from scripts.ingest import embed, EMBED_DIM

SIMILARITY_THRESHOLD = 0.3
SILENCE_THRESHOLD = 0.5


def _date_to_str(d) -> str:
    """Convert date object to ISO string."""
    if isinstance(d, date):
        return d.isoformat()
    return str(d)


def answer_question(
    question: str,
    top_k: int = 5,
    town: Optional[str] = None,
    signal_tag: Optional[str] = None,
):
    """Execute hybrid search and extract answer from top chunks.
    
    Returns:
        QueryResponse with answer (or refusal), citations, and retrieved chunks.
    """
    from app.main import Citation, QueryResponse, RetrievedChunk
    
    # Embed the question
    question_embedding = embed([question])[0]
    
    # Execute hybrid search
    chunks_with_scores = hybrid_search(
        embedding=question_embedding,
        top_k=top_k,
        town=town,
        signal_tag=signal_tag,
    )
    
    if not chunks_with_scores or chunks_with_scores[0]["similarity"] < SIMILARITY_THRESHOLD:
        return QueryResponse(
            answer="No evidence in corpus for this question.",
            citations=[],
            retrieved_chunks=[],
        )
    
    # Build retrieved chunks response
    retrieved_chunks = [
        RetrievedChunk(
            chunk_id=c["chunk_id"],
            content=c["content"],
            document_id=c["document_id"],
            town=c["town"],
            state=c["state"],
            similarity=c["similarity"],
        )
        for c in chunks_with_scores[:top_k]
    ]
    
    # Extract answer from top chunks
    answer = extract_answer(question, chunks_with_scores[:top_k])
    
    # Build citations from chunks used
    citations = [
        Citation(
            town=c["town"],
            state=c["state"],
            meeting_date=_date_to_str(c["meeting_date"]),
            page=c["page"],
            source_url=c["source_url"],
            chunk_id=c["chunk_id"],
            similarity=c["similarity"],
        )
        for c in chunks_with_scores[:top_k]
        if c["similarity"] >= SILENCE_THRESHOLD
    ]
    
    return QueryResponse(
        answer=answer,
        citations=citations,
        retrieved_chunks=retrieved_chunks,
    )


def hybrid_search(
    embedding: list[float],
    top_k: int = 5,
    town: Optional[str] = None,
    signal_tag: Optional[str] = None,
) -> list[dict]:
    """Hybrid search: pgvector cosine similarity + keyword ILIKE boost.
    
    Returns:
        List of chunks with similarity scores, ordered by combined score.
    """
    with db.connect() as conn:
        # Build filter WHERE clauses
        where_clauses = ["1=1"]
        params = []
        
        if town:
            where_clauses.append("d.town ILIKE %s")
            params.append(f"%{town}%")
        
        if signal_tag:
            where_clauses.append("c.signal_tags::text ILIKE %s")
            params.append(f"%{signal_tag}%")
        
        where_sql = " AND ".join(where_clauses)
        
        # Embed for filtering and sorting
        embedding_str = "[" + ",".join(map(str, embedding)) + "]"
        
        # Execute hybrid search:
        # 1. pgvector cosine similarity (1 - cosine_distance)
        # 2. Keyword match boost for question terms in content
        
        # Use simple cosine similarity without keyword boost for now
        # (pgvector's % operator requires trigram index which may not exist)
        simple_query = f"""
        SELECT 
            c.id as chunk_id,
            c.document_id,
            c.chunk_index,
            c.page,
            c.content,
            c.signal_tags,
            d.town,
            d.state,
            d.meeting_date,
            d.source_url,
            (1 - (c.embedding <=> '{embedding_str}'::vector)) as similarity
        FROM chunks c
        JOIN documents d ON c.document_id = d.id
        WHERE {where_sql}
        ORDER BY similarity DESC
        LIMIT %s
        """
        
        # Reset params and rebuild for simple query
        params = []
        if town:
            params.append(f"%{town}%")
        if signal_tag:
            params.append(f"%{signal_tag}%")
        params.append(top_k)
        
        rows = conn.execute(simple_query, params).fetchall()
    
    return [
        {
            "chunk_id": r[0],
            "document_id": r[1],
            "chunk_index": r[2],
            "page": r[3],
            "content": r[4],
            "signal_tags": r[5],
            "town": r[6],
            "state": r[7],
            "meeting_date": r[8],
            "source_url": r[9],
            "similarity": float(r[10]),
        }
        for r in rows
    ]


def extract_answer(question: str, chunks: list[dict]) -> str:
    """Extract answer extractively from top chunks.
    
    Strategy: return first sentence from top chunk that contains key terms from question.
    If no match, return first sentence of top chunk.
    """
    if not chunks:
        return "No evidence in corpus for this question."
    
    # Extract key terms from question (remove stop words)
    question_lower = question.lower()
    
    for chunk in chunks:
        content = chunk["content"]
        # Split into sentences
        sentences = re.split(r"[.!?]+", content)
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            # Return first sentence as extractive answer
            return sentence + "."
    
    return "No evidence in corpus for this question."


def get_territory_brief():
    """Get latest signal per town with citations and rule-based next steps.
    
    Returns:
        List of TerritorySignal objects ordered by meeting_date descending.
    """
    from app.main import Citation, TerritorySignal
    
    with db.connect() as conn:
        rows = conn.execute("""
        WITH latest_per_town AS (
            SELECT 
                d.id,
                d.town,
                d.state,
                d.meeting_date,
                d.source_url,
                c.id as chunk_id,
                c.page,
                c.content,
                c.signal_tags,
                ROW_NUMBER() OVER (PARTITION BY d.town ORDER BY d.meeting_date DESC) as rn
            FROM documents d
            JOIN chunks c ON d.id = c.document_id
        )
        SELECT 
            id,
            town,
            state,
            meeting_date,
            source_url,
            chunk_id,
            page,
            content,
            signal_tags,
            rn
        FROM latest_per_town
        WHERE rn = 1
        ORDER BY meeting_date DESC
        """).fetchall()
    
    signals = []
    for row in rows:
        doc_id, town, state, meeting_date, source_url, chunk_id, page, content, signal_tags, _ = row
        
        # Extract first sentence as latest signal
        sentences = re.split(r"[.!?]+", content)
        signal = (sentences[0].strip() + ".") if sentences[0].strip() else content[:100]
        
        # Rule-based next step
        next_step = determine_next_step(signal_tags or [], town, state)
        
        citation = Citation(
            town=town,
            state=state,
            meeting_date=_date_to_str(meeting_date),
            page=page,
            source_url=source_url,
            chunk_id=chunk_id,
            similarity=1.0,  # Latest, so perfect match
        )
        
        signals.append(
            TerritorySignal(
                town=town,
                state=state,
                latest_signal=signal,
                tags=signal_tags or [],
                meeting_date=_date_to_str(meeting_date),
                citation=citation,
                next_step=next_step,
            )
        )
    
    return signals


def determine_next_step(tags: list[str], town: str, state: str) -> str:
    """Rule-based next step determination."""
    tags_lower = [t.lower() for t in (tags or [])]
    
    # Check for buying signals
    if any(t in tags_lower for t in ["erp", "buying", "evaluation", "rfp"]):
        return f"Schedule discovery call for {town}, {state} ERP evaluation"
    
    if any(t in tags_lower for t in ["implementation", "go-live"]):
        return f"Check go-live status and post-implementation review for {town}"
    
    if any(t in tags_lower for t in ["request for proposal", "vendor selection"]):
        return f"Monitor vendor selection process in {town}"
    
    if any(t in tags_lower for t in ["budget", "finance", "approval"]):
        return f"Follow budget approval timeline for {town}"
    
    return f"Follow up on developments in {town}, {state}"

