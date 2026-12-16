"""Query endpoint implementation: hybrid search + GTM-aware structured answers."""
from datetime import datetime, date
from typing import Optional
import re

from app import db
from app import gtm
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
    """Execute hybrid search and generate GTM-aware structured answer.
    
    Uses GTM layer for:
    1. Intent detection (earliest/latest/money/next_step/competitor)
    2. Stage classification and ranking
    3. Junk term filtering
    4. Structured answer with town, stage, evidence, next step
    
    Returns:
        QueryResponse with structured answer, citations, and retrieved chunks.
    """
    from app.main import Citation, QueryResponse, RetrievedChunk
    
    # Embed the question
    question_embedding = embed([question])[0]
    
    # Detect intent from question (early to inform hybrid search)
    intent = gtm.detect_intent(question)
    
    # Increase fetch size for intent-based queries to ensure good reranking
    # Normal: fetch top_k * 3, return top_k
    # Intent-based: fetch top_k * 10, return top_k (more candidates for GTM reranking)
    fetch_multiplier = 10 if intent else 3
    
    # Execute hybrid search with signal-aware reranking
    chunks_with_scores = hybrid_search(
        embedding=question_embedding,
        question=question,
        top_k=top_k,
        town=town,
        signal_tag=signal_tag,
        fetch_multiplier=fetch_multiplier,
    )
    
    if not chunks_with_scores or chunks_with_scores[0]["reranked_similarity"] < SIMILARITY_THRESHOLD:
        return QueryResponse(
            answer="No evidence in corpus for this question.",
            citations=[],
            retrieved_chunks=[],
        )
    
    # Rerank by stage and intent
    chunks_with_scores = gtm.rank_by_stage_and_score(chunks_with_scores, intent)
    
    # Filter out junk signals
    clean_chunks = [c for c in chunks_with_scores if not gtm.is_junk_signal(c["content"])]
    if not clean_chunks:
        clean_chunks = chunks_with_scores  # Fallback if all filtered
    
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
        for c in clean_chunks[:top_k]
    ]
    
    # Generate structured answer from top chunk
    top_chunk = clean_chunks[0]
    
    # Try to get stage from chunk content
    stage_evidence = gtm.classify_stage(top_chunk["content"])
    stage = stage_evidence.stage if stage_evidence else gtm.Stage.ADVISORY
    
    # Build structured answer
    structured = gtm.structure_answer(
        town=top_chunk["town"],
        state=top_chunk["state"],
        text=top_chunk["content"],
        stage=stage,
    )
    
    # Format answer text with town and stage
    answer = f"({structured.stage.name}) {structured.evidence}"
    if structured.money:
        answer += f" [${structured.money}]"
    if structured.vendor:
        answer += f" [{structured.vendor}]"
    
    # Build citations from clean chunks with signal terms
    citations = []
    seen_towns = set()  # Dedup by town
    for c in clean_chunks[:top_k]:
        town_key = f"{c['town']},{c['state']}"
        if town_key in seen_towns:
            continue
        
        # Include citation if has signal terms and good similarity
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
            seen_towns.add(town_key)
    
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
    fetch_multiplier: int = 3,
) -> list[dict]:
    """Hybrid search: pgvector cosine similarity + signal term reranking.
    
    Args:
        fetch_multiplier: How many times top_k to fetch before reranking.
                         Higher values help GTM reranking find better matches.
    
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
        params.append(top_k * fetch_multiplier)  # Use fetch_multiplier instead of hardcoded 3
        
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
        from app import gtm
        signal_term_count = _get_signal_term_count(result["content"])
        has_signal = _has_signal_terms(result["content"])
        is_junk = gtm.is_junk_signal(result["content"])
        
        # Check for ERP-specific terms (must be prioritized over generic advisory/agreement)
        content_lower = result["content"].lower()
        has_erp = "erp" in content_lower or "enterprise resource planning" in content_lower
        
        # Reranking boost/penalty logic:
        # - Add signal term count as percentage boost
        # - Heavily penalize chunks with no signal terms
        # - HEAVILY penalize junk chunks to filter them out
        # - Apply stage-based boost to help GTM reranking
        # - PRIORITIZE ERP-specific chunks
        base_similarity = result["similarity"]
        
        if is_junk:
            # Penalize junk chunks: reduce similarity by 95% (nearly exclude)
            reranked = base_similarity * 0.05
        elif not has_signal:
            # Penalize zero-signal chunks: reduce similarity by 60%
            reranked = base_similarity * 0.4
        else:
            # Boost for signal terms: +10% per term found (capped at +50%)
            boost = min(0.5, signal_term_count * 0.1)
            # Additional boost for early stages (ADVISORY) to help intent-based queries
            stage_evidence = gtm.classify_stage(result["content"])
            if stage_evidence and stage_evidence.stage == gtm.Stage.ADVISORY:
                boost += 0.2  # Extra +20% boost for advisory chunks
            # HUGE boost for ERP-specific chunks: +0.3 (prioritizes true ERP over generic advisory)
            if has_erp:
                boost += 0.3
            reranked = base_similarity + boost  # Don't cap so differentiation persists
        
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
    """Get best signal per town using GTM ranking (stage + score).
    
    Returns list of TerritorySignal objects ordered by stage+score.
    Filters out junk signals. Provides specific AE next steps per town/stage.
    """
    from app.main import Citation, TerritorySignal
    
    with db.connect() as conn:
        rows = conn.execute("""
        SELECT 
            d.id,
            d.town,
            d.state,
            d.meeting_date,
            d.source_url,
            c.id as chunk_id,
            c.page,
            c.content,
            c.signal_tags
        FROM documents d
        JOIN chunks c ON d.id = c.document_id
        ORDER BY d.town, d.meeting_date DESC, c.chunk_index DESC
        """).fetchall()
    
    # Group by town, find best signal (highest stage + signal quality)
    town_signals = {}
    
    for row in rows:
        doc_id, town, state, meeting_date, source_url, chunk_id, page, content, signal_tags = row
        
        town_key = f"{town},{state}"
        
        # Skip junk signals
        if gtm.is_junk_signal(content):
            continue
        
        # Must have signal terms
        if not _has_signal_terms(content):
            continue
        
        # Classify stage
        stage_evidence = gtm.classify_stage(content)
        stage = stage_evidence.stage if stage_evidence else gtm.Stage.ADVISORY
        
        # Score this candidate
        signal_count = sum(1 for term in gtm.SIGNAL_TERMS if term in content.lower())
        stage_score = stage.value * 10  # 10-50
        signal_score = min(30, signal_count * 2)
        
        # Boost for ERP-specific mentions (most important signal)
        erp_boost = 0
        if "enterprise resource planning" in content.lower():
            erp_boost = 20
        elif "erp" in content.lower():
            erp_boost = 15
        
        total_score = stage_score + signal_score + erp_boost
        
        # Extract best sentence (with stage keywords)
        sentences = re.split(r"[.!?]+", content)
        signal_text = None
        
        for s in sentences:
            s = s.strip()
            if s and _has_signal_terms(s) and len(s) > 10:
                signal_text = s
                break
        
        if not signal_text:
            signal_text = content[:200]
        
        # Extract metadata
        money = gtm.extract_money(signal_text)
        vendor = gtm.extract_vendor(signal_text)
        
        # Determine AE next step specific to town and stage
        next_step = gtm.determine_ae_next_step(town, state, stage, money, vendor)
        
        # Store if first for this town or better score
        if town_key not in town_signals or total_score > town_signals[town_key]["_score"]:
            town_signals[town_key] = {
                "_score": total_score,
                "town": town,
                "state": state,
                "meeting_date": meeting_date,
                "source_url": source_url,
                "chunk_id": chunk_id,
                "page": page,
                "content": signal_text,
                "signal_tags": signal_tags or [],
                "stage": stage,
                "next_step": next_step,
                "money": money,
                "vendor": vendor,
            }
    
    # Build results sorted by stage (latest stages first for AE)
    signals = []
    for town_key in sorted(town_signals.keys()):
        signal = town_signals[town_key]
        
        # Format evidence with metadata
        evidence = signal["content"]
        if signal["money"]:
            evidence += f" [{signal['money']}]"
        if signal["vendor"]:
            evidence += f" [{signal['vendor']}]"
        
        citation = Citation(
            town=signal["town"],
            state=signal["state"],
            meeting_date=_date_to_str(signal["meeting_date"]),
            page=signal["page"],
            source_url=signal["source_url"],
            chunk_id=signal["chunk_id"],
            similarity=1.0,  # Latest, so perfect match
        )
        
        signals.append(
            TerritorySignal(
                town=signal["town"],
                state=signal["state"],
                latest_signal=evidence,
                tags=signal["signal_tags"],
                meeting_date=_date_to_str(signal["meeting_date"]),
                citation=citation,
                next_step=signal["next_step"],
            )
        )
    
    # Sort by stage descending (go-live first) so AE sees advanced opportunities
    signals.sort(key=lambda x: gtm.classify_stage(x.latest_signal).stage if gtm.classify_stage(x.latest_signal) else gtm.Stage.ADVISORY, reverse=True)
    
    return signals

