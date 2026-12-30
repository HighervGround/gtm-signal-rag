"""Query endpoint implementation: hybrid search + GTM-aware structured answers."""
from datetime import datetime, date
from pathlib import Path
from typing import Optional
import json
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


_MANIFEST_PATH = Path(__file__).resolve().parent.parent / "data" / "manifest.json"
_manifest_towns_cache: Optional[list[str]] = None


def _normalize_town_name(name: str) -> str:
    """Normalize a town name for matching: 'St. Cloud'/'Saint Cloud' -> 'st cloud'."""
    normalized = re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()
    return re.sub(r"^saint\b", "st", normalized)


def _manifest_towns() -> list[str]:
    """Towns the corpus knows about, from data/manifest.json (cached).

    The manifest lists towns targeted for ingest; some (Suwanee, Duluth)
    are not ingested yet, so membership here does not mean evidence exists.
    """
    global _manifest_towns_cache
    if _manifest_towns_cache is None:
        try:
            entries = json.loads(_MANIFEST_PATH.read_text())
            _manifest_towns_cache = [e["town"] for e in entries if e.get("town")]
        except (OSError, ValueError, TypeError):
            _manifest_towns_cache = []
    return _manifest_towns_cache


def _mentioned_towns(question: str) -> list[str]:
    """Manifest towns named in the question, e.g. 'What is Suwanee replacing'."""
    normalized_question = f" {_normalize_town_name(question)} "
    return [
        town
        for town in _manifest_towns()
        if f" {_normalize_town_name(town)} " in normalized_question
    ]


def _missing_mentioned_towns(question: str, chunks: list[dict]) -> list[str]:
    """Towns named in the question with no retrieved chunk from that town.

    Semantic similarity alone cannot refuse these: 'What is Suwanee
    replacing' scores well against other towns' ERP text, so without this
    guard the answer silently substitutes a different town's evidence.
    """
    retrieved = {_normalize_town_name(c["town"]) for c in chunks}
    return [t for t in _mentioned_towns(question) if _normalize_town_name(t) not in retrieved]


def _like_pattern(value: str) -> str:
    """Escape LIKE wildcards so user filters match literally (substring match)."""
    escaped = value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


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
    
    # Filter out junk signals and non-ERP signals
    clean_chunks = []
    for c in chunks_with_scores:
        if gtm.is_junk_signal(c["content"]):
            # print(f"DEBUG: Skipping junk chunk {c['chunk_id']}")
            continue
        # For question-based queries, prefer ERP-specific signals
        content_lower = c["content"].lower()
        has_erp = "enterprise resource planning" in content_lower or re.search(r'\b(erp|e\.r\.p\.)\b', content_lower)
        has_tyler = "tyler" in content_lower
        has_gfoa = "gfoa" in content_lower
        is_erp_related = has_erp or (has_tyler and ("system" in content_lower or "rfp" in content_lower)) or (has_gfoa and "enterprise" in content_lower)
        if is_erp_related or not clean_chunks:
            # Include ERP-related chunks, or first non-junk chunk if no ERP found
            # print(f"DEBUG: Adding chunk {c['chunk_id']} (is_erp_related={is_erp_related}, clean_chunks_empty={not clean_chunks})")
            clean_chunks.append(c)
    
    if not clean_chunks:
        clean_chunks = chunks_with_scores  # Fallback if all filtered

    # Town-name guard: if the question names a town (e.g. Suwanee, Duluth)
    # and no surviving chunk is from that town, refuse rather than answer
    # with another town's evidence.
    if _missing_mentioned_towns(question, clean_chunks):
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
        for c in clean_chunks[:top_k]
    ]
    
    # Multi-town for money/earliest, else top
    selected=[]
    seen=set()
    for c in clean_chunks:
        if c["town"] in seen: continue
        seen.add(c["town"]); selected.append(c)
        if intent not in (gtm.Intent.MONEY,gtm.Intent.EARLIEST) or len(selected)>=3: break
    parts=[]
    for c in selected:
        ev=gtm.classify_stage(c["content"]); stage=ev.stage if ev else gtm.Stage.ADVISORY
        st=gtm.structure_answer(c["town"],c["state"],c["content"],stage)
        label=stage.name.replace("_"," ").title()
        parts.append(f"{c['town']}, {c['state']} ({label}): {st.evidence}. Next: {st.next_step}.")
    answer=" ".join(parts)
    # Build citations from clean chunks with signal terms
    citations = []
    seen_towns = set()  # Dedup by town
    for c in clean_chunks[:top_k]:
        town_key = f"{c['town']},{c['state']}"
        if town_key in seen_towns:
            continue
        
        # Include citation if has signal terms and good similarity
        if c["reranked_similarity"] >= 0.3 and _has_signal_terms(c["content"]):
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
            params.append(_like_pattern(town))
        
        if signal_tag:
            where_clauses.append("c.signal_tags::text ILIKE %s")
            params.append(_like_pattern(signal_tag))
        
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
            params.append(_like_pattern(town))
        if signal_tag:
            params.append(_like_pattern(signal_tag))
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
        has_erp = "enterprise resource planning" in content_lower or re.search(r'\b(erp|e\.r\.p\.)\b', content_lower)
        has_tyler = "tyler" in content_lower
        has_gfoa = "gfoa" in content_lower
        is_erp_related = has_erp or (has_tyler and ("system" in content_lower or "rfp" in content_lower)) or (has_gfoa and "enterprise" in content_lower)
        
        # Reranking boost/penalty logic:
        # - HEAVILY penalize junk chunks to effectively exclude them
        # - Add signal term count as percentage boost
        # - Heavily penalize chunks with no signal terms
        # - PRIORITIZE true ERP-related chunks (erp, tyler, gfoa)
        # - Apply stage-based boost to help GTM reranking
        base_similarity = result["similarity"]
        
        if is_junk:
            # ZERO out junk chunks: reduce similarity by 99% (effectively exclude)
            reranked = base_similarity * 0.001
        elif not has_signal:
            # Penalize zero-signal chunks: reduce similarity by 90% (nearly exclude)
            reranked = base_similarity * 0.1
        elif not is_erp_related:
            # Penalize non-ERP chunks even if they have generic signal terms
            # (e.g., "agreement", "budget" in plumbing contract)
            reranked = base_similarity * 0.5
        else:
            # Only ERP-related chunks with signal terms get boosted
            # Boost for signal terms: +15% per term found (capped at +60%)
            boost = min(0.6, signal_term_count * 0.15)
            # Additional boost for early stages (ADVISORY) to help intent-based queries
            stage_evidence = gtm.classify_stage(result["content"])
            if stage_evidence and stage_evidence.stage == gtm.Stage.ADVISORY:
                boost += 0.25  # Extra +25% boost for advisory chunks
            # HUGE boost for strong ERP signals: +0.4
            if has_erp:
                boost += 0.4
            # Additional boost for Tyler
            if has_tyler:
                boost += 0.2
            # Additional boost for GFOA
            if has_gfoa:
                boost += 0.15
            reranked = base_similarity + boost
        
        result["reranked_similarity"] = reranked
    
    # Sort by reranked similarity
    results.sort(key=lambda x: x["reranked_similarity"], reverse=True)
    
    return results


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
        
        # Must have ERP-specific signal (erp, enterprise resource planning, tyler, gfoa)
        content_lower = content.lower()
        has_erp = "enterprise resource planning" in content_lower or re.search(r'\b(erp|e\.r\.p\.)\b', content_lower)
        has_tyler = "tyler" in content_lower
        has_gfoa = "gfoa" in content_lower
        is_erp_related = has_erp or (has_tyler and ("system" in content_lower or "rfp" in content_lower)) or (has_gfoa and "enterprise" in content_lower)
        if not is_erp_related:
            continue
        
        # Classify stage
        stage_evidence = gtm.classify_stage(content)
        stage = stage_evidence.stage if stage_evidence else gtm.Stage.ADVISORY
        
        # Score this candidate
        signal_count = sum(1 for term in gtm.SIGNAL_TERMS if term in content_lower)
        stage_score = stage.value * 10  # 10-50
        signal_score = min(30, signal_count * 2)
        
        # Boost for ERP-specific mentions (most important signal)
        erp_boost = 0
        if "enterprise resource planning" in content_lower:
            erp_boost = 25
        elif "erp" in content_lower:
            erp_boost = 20
        
        # Boost for Tyler (key competitor)
        if "tyler" in content_lower:
            erp_boost += 15
        
        # Boost for GFOA (advisory)
        if "gfoa" in content_lower:
            erp_boost += 10
        
        total_score = stage_score + signal_score + erp_boost
        
        # Extract best sentence (with stage keywords)
        # Split sentences more carefully (avoid splitting on "St.", "Dr.", etc.)
        # Replace common abbreviations temporarily
        temp_content = content.replace("St.", "ST_ABBREV").replace("Dr.", "DR_ABBREV").replace("Mr.", "MR_ABBREV")
        temp_content = temp_content.replace("RFP No.", "RFP_NO_ABBREV").replace("RFB No.", "RFB_NO_ABBREV")
        sentences = re.split(r"[.!?]+", temp_content)
        # Restore abbreviations
        sentences = [s.replace("ST_ABBREV", "St.").replace("DR_ABBREV", "Dr.").replace("MR_ABBREV", "Mr.")
                     .replace("RFP_NO_ABBREV", "RFP No.").replace("RFB_NO_ABBREV", "RFB No.") for s in sentences]
        
        signal_text = None
        
        # First pass: look for most specific ERP keywords (erp system, rfp, enterprise resource planning)
        priority_keywords = ["enterprise resource planning", "erp system", "rfp no", "erp", "gfoa"]
        for priority_kw in priority_keywords:
            for s in sentences:
                s = s.strip()
                if s and len(s) > 10 and priority_kw in s.lower() and not gtm.has_hard_junk(s):
                    signal_text = s
                    break
            if signal_text:
                break
        
        # Second pass: look for other ERP keywords
        if not signal_text:
            erp_keywords = ["tyler", "agreement", "vendor", "rfp", "implementation"]
            for s in sentences:
                s = s.strip()
                if s and len(s) > 10:
                    s_lower = s.lower()
                    # Check if sentence has strong ERP signal
                    if any(kw in s_lower for kw in erp_keywords) and not gtm.has_hard_junk(s):
                        signal_text = s
                        break
        
        # Fallback: any sentence with signal terms
        if not signal_text:
            for s in sentences:
                s = s.strip()
                if s and _has_signal_terms(s) and len(s) > 10 and not gtm.has_hard_junk(s):
                    signal_text = s
                    break
        
        # Fallback: first 200 chars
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

