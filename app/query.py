"""Query endpoint implementation: hybrid search + extractive answer generation."""
from datetime import datetime, date
from typing import Optional
import re

from app import db
from scripts.ingest import embed, EMBED_DIM

SIMILARITY_THRESHOLD = 0.3
SILENCE_THRESHOLD = 0.5

# Signal terms for reranking and answer validation
SIGNAL_TERMS = {
    "erp", "enterprise resource planning",
    "advisory", "rfp", "request for proposal",
    "tyler", "budget", "agreement", "procurement",
    "finance", "money", "vendor", "stage",
    "council", "city", "town", "buying", "cycle",
    "implementation", "go-live", "selection",
}

# Terms that should trigger signal penalty if missing
REQUIRED_SIGNAL_TERMS = {
    "money", "vendor", "stage", "erp", "rfp", 
    "budget", "advisory", "procurement", "finance"
}


def _date_to_str(d) -> str:
    """Convert date object to ISO string."""
    if isinstance(d, date):
        return d.isoformat()
    return str(d)


def _has_signal_terms(text: str) -> bool:
    """Check if text contains any signal terms."""
    text_lower = text.lower()
    return any(term in text_lower for term in SIGNAL_TERMS)


def _get_signal_term_count(text: str) -> int:
    """Count signal terms in text for reranking boost."""
    text_lower = text.lower()
    count = 0
    for term in SIGNAL_TERMS:
        count += text_lower.count(term)
    return count


def _contains_required_signal_term(text: str) -> bool:
    """Check if text contains at least one required signal term."""
    text_lower = text.lower()
    return any(term in text_lower for term in REQUIRED_SIGNAL_TERMS)


def _extract_signal_terms_from_text(text: str) -> list[str]:
    """Extract signal terms that appear in text."""
    text_lower = text.lower()
    found = []
    for term in sorted(SIGNAL_TERMS, key=len, reverse=True):
        if term in text_lower and term not in found:
            found.append(term)
    return found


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
    
    # Execute hybrid search with signal-aware reranking
    chunks_with_scores = hybrid_search(
        embedding=question_embedding,
        question=question,
        top_k=top_k,
        town=town,
        signal_tag=signal_tag,
    )
    
    if not chunks_with_scores or chunks_with_scores[0]["reranked_similarity"] < SIMILARITY_THRESHOLD:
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
    
    # Extract answer from top chunks (must contain signal terms)
    answer = extract_answer(question, chunks_with_scores[:top_k])
    
    # Build citations from chunks used (must have signal terms)
    citations = []
    for c in chunks_with_scores[:top_k]:
        # Include citation if it has sufficient similarity and contains signal terms
        if c["reranked_similarity"] >= SILENCE_THRESHOLD and _has_signal_terms(c["content"]):
            citations.append(Citation(
                town=c["town"],
                state=c["state"],
                meeting_date=_date_to_str(c["meeting_date"]),
                page=c["page"],
                source_url=c["source_url"],
                chunk_id=c["chunk_id"],
                similarity=c["similarity"],
            ))
    
    return QueryResponse(
        answer=answer,
        citations=citations,
        retrieved_chunks=retrieved_chunks,
    )


def hybrid_search(
    embedding: list[float],
    question: str = "",
    top_k: int = 5,
    town: Optional[str] = None,
    signal_tag: Optional[str] = None,
) -> list[dict]:
    """Hybrid search: pgvector cosine similarity + signal term reranking.
    
    Returns:
        List of chunks with similarity scores (and reranked_similarity), 
        ordered by reranked score (penalizes chunks without signal terms).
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
        # 2. Signal term reranking applied in Python
        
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
        params.append(top_k * 3)  # Fetch more, then rerank
        
        rows = conn.execute(simple_query, params).fetchall()
    
    results = [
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
    
    # Apply signal-aware reranking
    for result in results:
        signal_term_count = _get_signal_term_count(result["content"])
        has_signal = _has_signal_terms(result["content"])
        
        # Reranking boost/penalty logic:
        # - Add signal term count as percentage boost
        # - Heavily penalize chunks with no signal terms
        base_similarity = result["similarity"]
        
        if not has_signal:
            # Penalize zero-signal chunks: reduce similarity by 60%
            reranked = base_similarity * 0.4
        else:
            # Boost for signal terms: +10% per term found (capped at +50%)
            boost = min(0.5, signal_term_count * 0.1)
            reranked = min(1.0, base_similarity + boost)
        
        result["reranked_similarity"] = reranked
    
    # Sort by reranked similarity
    results.sort(key=lambda x: x["reranked_similarity"], reverse=True)
    
    # Return top_k after reranking
    return results[:top_k]


def extract_answer(question: str, chunks: list[dict]) -> str:
    """Extract answer extractively from top chunks with signal term validation.
    
    Strategy: return first sentence from top chunk that contains key terms from question
    AND contains at least one signal term. If no match, return first sentence with signal term.
    If still no match, return refusal.
    """
    if not chunks:
        return "No evidence in corpus for this question."
    
    # First pass: find sentence with both question relevance and signal terms
    for chunk in chunks:
        content = chunk["content"]
        # Split into sentences
        sentences = re.split(r"[.!?]+", content)
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            
            # Check if sentence has signal terms
            if _has_signal_terms(sentence):
                # Additional validation: check for required signal terms or question specificity
                sentence_lower = sentence.lower()
                question_lower = question.lower()
                
                # If question asks about buying cycle/stage, require those terms
                if any(term in question_lower for term in ["buying", "cycle", "stage", "earliest"]):
                    if any(term in sentence_lower for term in ["buying", "cycle", "stage", "earliest", "erp", "rfp"]):
                        return sentence + "."
                # If question asks about money/budget/vendor
                elif any(term in question_lower for term in ["money", "budget", "vendor", "finance"]):
                    if any(term in sentence_lower for term in ["money", "budget", "vendor", "finance", "approval", "vote"]):
                        return sentence + "."
                # Otherwise just require a signal term
                else:
                    return sentence + "."
    
    # Second pass: return first sentence with signal term from any chunk
    for chunk in chunks:
        content = chunk["content"]
        sentences = re.split(r"[.!?]+", content)
        
        for sentence in sentences:
            sentence = sentence.strip()
            if sentence and _has_signal_terms(sentence):
                return sentence + "."
    
    return "No evidence in corpus for this question."


def get_territory_brief():
    """Get latest signal per town with citations and rule-based next steps.
    
    Returns:
        List of TerritorySignal objects ordered by meeting_date descending.
        Only includes signals with relevant signal terms.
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
        
        # Skip chunks without signal terms
        if not _has_signal_terms(content):
            continue
        
        # Extract first sentence as latest signal
        sentences = re.split(r"[.!?]+", content)
        signal = None
        
        # Find first sentence with signal terms
        for s in sentences:
            s = s.strip()
            if s and _has_signal_terms(s):
                signal = s + "."
                break
        
        if not signal:
            signal = content[:100]
        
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

