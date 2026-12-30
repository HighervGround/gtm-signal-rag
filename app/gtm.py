"""GTM layer: stage modeling, intent detection, and structured answer generation."""
import re
from dataclasses import dataclass
from enum import IntEnum
from typing import Optional


class Stage(IntEnum):
    """ERP procurement stage progression."""
    ADVISORY = 1
    RFP = 2
    BUDGET_VOTE = 3
    VENDOR_AGREEMENT = 4
    GO_LIVE = 5


class Intent(str):
    """AE query intents."""
    EARLIEST = "earliest"
    LATEST = "latest"
    MONEY = "money"
    NEXT_STEP = "next_step"
    COMPETITOR = "competitor"


@dataclass
class StageEvidence:
    """Evidence for stage classification."""
    stage: Stage
    keywords: list[str]
    confidence: float


@dataclass
class StructuredAnswer:
    """AE-ready answer: town, stage, evidence, next step."""
    town: str
    state: str
    stage: Stage
    evidence: str  # single sentence with money/vendor/date if present
    money: Optional[str] = None
    vendor: Optional[str] = None
    date: Optional[str] = None
    next_step: str = ""  # AE-specific action


# Stage classifiers: keywords -> stage
STAGE_KEYWORDS = {
    Stage.ADVISORY: {
        "advisory", "evaluating", "assessment", "study", "exploration",
        "exploring", "considering", "early signal", "erp advisory",
        "consulting", "review", "audit", "planning", "preliminary"
    },
    Stage.RFP: {
        "rfp", "request for proposal", "rfi", "request for information",
        "bid", "bidding", "soliciting", "proposals", "qualified vendors",
        "vendor evaluation", "vendor selection", "procurement", "erp rfp",
        "enterprise resource planning system"
    },
    Stage.BUDGET_VOTE: {
        "budget", "appropriation", "approval", "vote", "council approval",
        "council voted", "funding", "fund", "allocation", "investment",
        "motion", "approved", "council approved"
    },
    Stage.VENDOR_AGREEMENT: {
        "contract", "agreement", "executed", "signed", "vendor selected",
        "selected vendor", "implementation partner", "provider selected",
        "erp system selected", "implementation agreement"
    },
    Stage.GO_LIVE: {
        "go-live", "implementation underway", "implemented", "live", "deployment", "launch",
        "deployed", "launched", "in production", "operational",
        "cutover", "transition", "migration", "post-implementation"
    },
}

# Reverse mapping for detection
KEYWORDS_TO_STAGE = {}
for stage, keywords in STAGE_KEYWORDS.items():
    for keyword in keywords:
        KEYWORDS_TO_STAGE[keyword] = stage


# Money patterns
MONEY_PATTERN = re.compile(
    r"\$[\d,]+(?:\.\d{2})?|\b(?:million|thousand|hundred thousand|k|m)\b",
    re.IGNORECASE
)

# Vendor names (Tyler, Accela, etc.)
VENDOR_KEYWORDS = {
    "tyler", "accela", "plex", "gfoa", "cloud", "cerner", "workday",
    "salesforce", "sap", "oracle", "microsoft", "infor", "appxpress"
}

# Signal terms for reranking and answer validation
SIGNAL_TERMS = {
    "erp", "enterprise resource planning",
    "advisory", "rfp", "request for proposal",
    "tyler", "budget", "agreement", "procurement",
    "finance", "money", "vendor", "stage",
    "council", "city", "town", "buying", "cycle",
    "implementation", "go-live", "selection",
}

# Intent detection patterns
INTENT_PATTERNS = {
    Intent.EARLIEST: r"\bearliest|first.*signal|earliest.*stage",
    Intent.LATEST: r"\blatest|most recent|current.*status",
    Intent.MONEY: r"\bmoney|budget|cost|investment|funding|amount",
    Intent.NEXT_STEP: r"\bnext.*step|what.*should|recommendation|action",
    Intent.COMPETITOR: r"\bcompet|tyler|accela|competitor",
}

# Junk terms that should NOT appear in AE-facing answers
JUNK_TERMS = {
    # Procedural terms
    "regularly scheduled",
    "ordinance",
    "motion to approve ordinance",
    "motion passes",
    "the motion passes",
    "motion fails",
    "councilmember",
    # Real estate/zoning (not finance)
    "parcel",
    "zoning",
    "rezoned",
    "encroachment",
    "gdot",
    "right of way",
    # Non-ERP procurement
    "vehicle",
    "equipment purchase",
    "parking",
    "the car was",
    "car was parked",
    "fleet",
    "plumbing",
    "installation services",
    "maintenance services",
    # Legal/HR (not finance)
    "executive session",
    "litigation",
    "personnel",
    "tree lighting",
    "overdose",
    "recognition of",
    "inmates",
    # Specific exclusions from requirements
    "gma lease",
    "lease supplement",
    "gdot encroachment",
    "regularly scheduled meeting",
    # Infrastructure works (not finance software)
    "sewer",
    "terra cotta",
    "terracotta",
    "wastewater",
}

# Terms that disqualify a sentence even when an ERP signal shares the chunk
HARD_JUNK_TERMS = {"sewer", "terra cotta", "terracotta", "wastewater"}


def has_hard_junk(text: str) -> bool:
    text_lower = text.lower()
    return any(term in text_lower for term in HARD_JUNK_TERMS)


def classify_stage(text: str) -> Optional[StageEvidence]:
    """Classify text into ERP stage (1-5).
    
    Returns:
        StageEvidence with stage, keywords found, and confidence score.
        Returns None if text doesn't clearly match a stage.
    """
    text_lower = text.lower()
    stage_scores = {}
    
    weights={Stage.ADVISORY:3,Stage.RFP:3,Stage.BUDGET_VOTE:1,Stage.VENDOR_AGREEMENT:2,Stage.GO_LIVE:2}
    for stage, keywords in STAGE_KEYWORDS.items():
        matches = 0
        for keyword in keywords:
            if keyword in text_lower:
                matches += weights[stage] * (2 if len(keyword)>8 else 1)
        # Specific phrases dominate generic council language
        if stage==Stage.ADVISORY and ("gfoa" in text_lower or "erp advisory" in text_lower or "advisory services" in text_lower): matches+=20
        if stage==Stage.RFP and ("rfp no" in text_lower or "enterprise resource planning" in text_lower): matches+=20
        if stage==Stage.VENDOR_AGREEMENT and "tyler" in text_lower and "agreement" in text_lower: matches+=20
        if matches > 0:
            stage_scores[stage] = matches
    
    if not stage_scores:
        return None
    
    best_stage = max(stage_scores, key=stage_scores.get)
    score = stage_scores[best_stage]
    keywords_found = [k for k in STAGE_KEYWORDS[best_stage] if k in text_lower]
    
    # Confidence: 0.0-1.0 based on keyword density and presence
    # At least one keyword found = minimum 0.6 confidence
    confidence = min(1.0, max(0.6, score / 2.0))
    
    return StageEvidence(
        stage=best_stage,
        keywords=keywords_found,
        confidence=confidence,
    )


def detect_intent(question: str) -> Optional[Intent]:
    """Detect primary intent from question.
    
    Returns:
        One of: earliest, latest, money, next_step, competitor.
        Returns None if no clear intent.
    """
    question_lower = question.lower()
    
    for intent, pattern in INTENT_PATTERNS.items():
        if re.search(pattern, question_lower):
            return intent
    
    return None


def extract_money(text: str) -> Optional[str]:
    """Extract first money amount from text.
    
    Returns:
        First money amount found, or None.
    """
    match = MONEY_PATTERN.search(text)
    if match:
        return match.group(0)
    return None


def extract_vendor(text: str) -> Optional[str]:
    """Extract vendor name if mentioned.
    
    Returns:
        Vendor name, or None.
    """
    text_lower = text.lower()
    for vendor in VENDOR_KEYWORDS:
        if vendor in text_lower:
            # Return capitalized version
            return vendor.title()
    return None


def extract_date(text: str) -> Optional[str]:
    """Extract date if mentioned.
    
    Returns:
        ISO date string, or None.
    """
    # Match patterns like "January 15, 2025", "2025-01-15", etc.
    date_pattern = re.compile(
        r"\d{1,2}[-/]\d{1,2}[-/]\d{4}|"
        r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4}",
        re.IGNORECASE
    )
    match = date_pattern.search(text)
    if match:
        return match.group(0)
    return None


def structure_answer(
    town: str,
    state: str,
    text: str,
    stage: Optional[Stage] = None,
) -> StructuredAnswer:
    """Create structured answer from raw text.
    
    Args:
        town: Territory name
        state: State abbreviation
        text: Raw answer text
        stage: Optional stage override
    
    Returns:
        StructuredAnswer with town, stage, evidence, money, vendor, date, next_step.
    """
    # Auto-classify stage if not provided
    if stage is None:
        evidence = classify_stage(text)
        stage = evidence.stage if evidence else Stage.ADVISORY
    
    # Extract metadata
    money = extract_money(text)
    vendor = extract_vendor(text)
    date = extract_date(text)
    
    # Build evidence sentence (find best sentence that is not junk)
    # Split sentences more carefully (avoid splitting on "St.", "Dr.", etc.)
    temp_text = text.replace("RFP No.", "RFP_NO_ABBREV").replace("St.", "ST_ABBREV").replace("Dr.", "DR_ABBREV").replace("Mr.", "MR_ABBREV")
    sentences = re.split(r"[.!?]+", temp_text)
    sentences = [s.replace("RFP_NO_ABBREV", "RFP No.").replace("ST_ABBREV", "St.").replace("DR_ABBREV", "Dr.").replace("MR_ABBREV", "Mr.") for s in sentences]
    evidence_text = ""
    
    def score_sentence(x):
        xl=x.lower(); sc=0
        for term,w in [("enterprise resource planning",30),("erp",25),("gfoa",25),("tyler",25),("rfp no",25),("advisory",15),("financial",10),("revenue management",15),("agreement",8),("budget",5)]:
            if term in xl: sc+=w
        if "$" in x: sc+=15
        if is_junk_signal(x) or has_hard_junk(x): sc-=100
        if len(x)<25: sc-=10
        if len(x)>350: sc-=10
        return sc
    cands=[x.strip() for x in sentences if len(x.strip())>10]
    if cands:
        evidence_text=max(cands,key=score_sentence)
    if not evidence_text:
        evidence_text=text[:200]
    # Determine AE next step based on town, stage, and context
    next_step = determine_ae_next_step(town, state, stage, money, vendor)
    
    return StructuredAnswer(
        town=town,
        state=state,
        stage=stage,
        evidence=evidence_text,
        money=money,
        vendor=vendor,
        date=date,
        next_step=next_step,
    )


def determine_ae_next_step(
    town: str,
    state: str,
    stage: Stage,
    money: Optional[str],
    vendor: Optional[str],
) -> str:
    """Generate AE-specific next step based on stage and context.
    
    Returns:
        Specific action recommendation for AE.
    """
    town_normalized = town.lower().strip()
    
    # Territory-specific next steps
    if town_normalized == "st. cloud" or town_normalized == "st cloud":
        if stage == Stage.ADVISORY:
            return "Engage finance/IT director before requirements lock"
        elif stage == Stage.RFP:
            return "Provide RFP response timeline, ask about go-live target"
        elif stage in (Stage.BUDGET_VOTE, Stage.VENDOR_AGREEMENT):
            return "Schedule contract review, clarify implementation timeline"
    
    elif town_normalized == "columbus":
        if stage == Stage.RFP:
            return "Ask winner timeline, identify module gaps, demo gaps"
        elif stage == Stage.BUDGET_VOTE:
            return "Confirm budget allocation, ask for procurement timeline"
        elif stage == Stage.VENDOR_AGREEMENT:
            return "Understand contract terms, map implementation phases"
    
    elif town_normalized == "garden city":
        if stage == Stage.VENDOR_AGREEMENT:
            return "Land contract, expand to Tyler modules, clarify displacement timing"
        elif stage == Stage.GO_LIVE:
            return "Confirm cutover plan, offer post-go-live support"
    
    # Generic stage-based next steps
    stage_steps = {
        Stage.ADVISORY: f"Schedule discovery call with {town} decision makers",
        Stage.RFP: f"Prepare response to {town} RFP, ask timeline",
        Stage.BUDGET_VOTE: f"Monitor budget vote in {town}, prepare for approval",
        Stage.VENDOR_AGREEMENT: f"Support contract negotiations in {town}",
        Stage.GO_LIVE: f"Prepare implementation support for {town}",
    }
    
    return stage_steps.get(stage, f"Follow up with {town}, {state}")


def is_junk_signal(text: str) -> bool:
    """Check if text contains junk terms not useful for AE.
    
    However, if text contains true ERP signals (erp, enterprise resource planning,
    tyler, rfp with erp context), do NOT filter it out even if it contains junk terms,
    because the junk may be coexisting in the same chunk.
    
    Returns:
        True if text contains ordinance, zoning, parcel, vehicle, regularly scheduled, etc.
        AND does not contain ERP-specific signals.
    """
    text_lower = text.lower()
    
    # Helper function: check for ERP-specific keyword with word boundaries
    def has_erp_keyword():
        return ("enterprise resource planning" in text_lower or 
                re.search(r'\b(erp|e\.r\.p\.)\b', text_lower))
    
    # First check: does this contain true ERP signals?
    # Use proper word boundaries to avoid matching "waterproofing" as "erp"
    has_erp_signal = (
        has_erp_keyword() or
        ("rfp" in text_lower and (has_erp_keyword() or "enterprise" in text_lower)) or
        ("tyler" in text_lower and (has_erp_keyword() or "system" in text_lower or "rfp" in text_lower)) or
        ("gfoa" in text_lower and "enterprise resource" in text_lower)
    )
    
    # If strong ERP signal, do NOT filter as junk
    if has_erp_signal:
        return False
    
    # Otherwise check for junk terms
    for junk in JUNK_TERMS:
        if junk in text_lower:
            return True
    return False


def rank_by_stage_and_score(
    chunks: list[dict],
    intent: Optional[Intent] = None,
) -> list[dict]:
    """Rerank chunks by stage priority and relevance.
    
    For 'earliest' intent, prioritize advisory over RFP.
    For 'latest' intent, prioritize go-live/agreement over advisory.
    
    Returns:
        Reranked list of chunks.
    """
    def total(chunk):
        content=chunk.get("content",""); ev=classify_stage(content); stage=ev.stage if ev else Stage.ADVISORY
        rel=chunk.get("reranked_similarity",chunk.get("similarity",0))
        xl=content.lower(); bonus=0
        if intent==Intent.EARLIEST: bonus=(5-stage)*0.5
        elif intent==Intent.LATEST: bonus=stage*0.2
        elif intent==Intent.MONEY: bonus=(0.6 if "$" in content else 0)+(0.3 if stage in (Stage.BUDGET_VOTE,Stage.VENDOR_AGREEMENT,Stage.ADVISORY) else 0)
        elif intent==Intent.COMPETITOR: bonus=1.0 if "tyler" in xl else 0
        else: bonus=0
        if is_junk_signal(content): bonus-=10
        return rel+bonus
    for chunk in chunks: chunk["stage_priority_score"]=total(chunk)
    chunks.sort(key=lambda x:-x.get("stage_priority_score",0))
    return chunks
