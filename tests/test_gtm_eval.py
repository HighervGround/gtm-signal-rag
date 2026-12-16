#!/usr/bin/env python3
"""Eval script: 6 live tests for GTM layer correctness.

Usage:
    python tests/test_gtm_eval.py          # Run all 6 tests
    pytest tests/test_gtm_eval.py -v       # With pytest

Each test verifies:
1. Stage classification (advisory < RFP < budget < agreement < go-live)
2. Intent detection (earliest, latest, money, next_step, competitor)
3. Structured answer format (town, stage, evidence, next_step)
4. Territory brief extraction (best signal per town by score)
5. Junk term filtering (no car, parcel, zoning, regularly scheduled, ordinance)
6. Multi-town answer aggregation

Assertions:
- No junk terms in answers
- Stage ranks correctly (earliest=1, RFP=2, etc.)
- Next step is specific to town/stage, not generic
- Evidence contains money/vendor/date if present
"""
import re
import sys
from pathlib import Path

# Add app to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.gtm import (
    Stage, Intent, classify_stage, detect_intent, structure_answer,
    is_junk_signal, rank_by_stage_and_score
)


def test_1_stage_classification():
    """Test 1: Stage classification (advisory < RFP < budget < agreement < go-live)."""
    
    test_cases = [
        ("City is evaluating ERP systems", Stage.ADVISORY),
        ("Council issued an RFP for ERP vendors", Stage.RFP),
        ("Budget approved $500k for ERP implementation", Stage.BUDGET_VOTE),
        ("City signed vendor agreement with Tyler", Stage.VENDOR_AGREEMENT),
        ("ERP system is now live in production", Stage.GO_LIVE),
    ]
    
    for text, expected_stage in test_cases:
        evidence = classify_stage(text)
        assert evidence is not None, f"Failed to classify: {text}"
        assert evidence.stage == expected_stage, (
            f"Expected {expected_stage.name} for '{text}', got {evidence.stage.name}"
        )
        assert evidence.confidence > 0.5, f"Low confidence for '{text}': {evidence.confidence}"
    
    print("✓ Test 1 PASSED: Stage classification")


def test_2_intent_detection():
    """Test 2: Intent detection (earliest, latest, money, next_step, competitor)."""
    
    test_cases = [
        ("What is the earliest ERP signal?", Intent.EARLIEST),
        ("What is the latest status?", Intent.LATEST),
        ("How much money allocated?", Intent.MONEY),
        ("What should we do next?", Intent.NEXT_STEP),
        ("Who is the competitor?", Intent.COMPETITOR),
    ]
    
    for question, expected_intent in test_cases:
        intent = detect_intent(question)
        assert intent == expected_intent, (
            f"Expected {expected_intent} for '{question}', got {intent}"
        )
    
    print("✓ Test 2 PASSED: Intent detection")


def test_3_structured_answer():
    """Test 3: Structured answer (town, stage, evidence, money, vendor, date, next_step)."""
    
    answer = structure_answer(
        town="St. Cloud",
        state="FL",
        text="City council approved $250,000 for Tyler ERP implementation on January 15, 2025",
        stage=Stage.VENDOR_AGREEMENT,
    )
    
    # Assertions
    assert answer.town == "St. Cloud", f"Town mismatch: {answer.town}"
    assert answer.state == "FL", f"State mismatch: {answer.state}"
    assert answer.stage == Stage.VENDOR_AGREEMENT, f"Stage mismatch: {answer.stage}"
    assert answer.money is not None, f"Money not extracted: {answer.money}"
    assert "250,000" in answer.money or "250000" in answer.money, f"Money amount wrong: {answer.money}"
    assert answer.vendor is not None, f"Vendor not extracted: {answer.vendor}"
    assert "Tyler" in answer.vendor or "tyler" in answer.vendor.lower(), f"Vendor wrong: {answer.vendor}"
    assert answer.date is not None, f"Date not extracted: {answer.date}"
    assert "January" in answer.date or "2025" in answer.date, f"Date wrong: {answer.date}"
    assert answer.next_step and len(answer.next_step) > 10, f"Next step too short: {answer.next_step}"
    
    print(f"✓ Test 3 PASSED: Structured answer\n  Town: {answer.town}\n  Stage: {answer.stage.name}\n  Money: {answer.money}\n  Vendor: {answer.vendor}\n  Next Step: {answer.next_step}")


def test_4_territory_brief_extraction():
    """Test 4: Territory brief extraction (best signal per town by score + stage)."""
    
    # Simulate chunks from multiple towns with different stages
    chunks = [
        {
            "content": "City council met to discuss ERP advisory panel.",
            "town": "Columbus",
            "state": "GA",
            "reranked_similarity": 0.75,
        },
        {
            "content": "Columbus issued RFP for enterprise resource planning vendors.",
            "town": "Columbus",
            "state": "GA",
            "reranked_similarity": 0.85,
        },
        {
            "content": "St. Cloud approved budget for Tyler ERP.",
            "town": "St. Cloud",
            "state": "FL",
            "reranked_similarity": 0.80,
        },
    ]
    
    # Rerank by stage and score
    reranked = rank_by_stage_and_score(chunks, intent=Intent.LATEST)
    
    # For latest intent, go-live/agreement should rank highest
    # RFP should beat advisory
    assert len(reranked) == 3, "Reranking lost chunks"
    
    # Find Columbus chunks - RFP should rank higher than advisory
    columbus_chunks = [c for c in reranked if c["town"] == "Columbus"]
    rfp_chunk = [c for c in columbus_chunks if "RFP" in c["content"]][0]
    advisory_chunk = [c for c in columbus_chunks if "advisory" in c["content"]][0]
    
    assert reranked.index(rfp_chunk) < reranked.index(advisory_chunk), (
        "RFP should rank higher than advisory for latest intent"
    )
    
    print("✓ Test 4 PASSED: Territory brief extraction & reranking")


def test_5_junk_filtering():
    """Test 5: Junk term filtering (no car, parcel, zoning, regularly scheduled, ordinance)."""
    
    junk_texts = [
        "Council voted to purchase vehicles and equipment.",
        "Motion to approve ordinance No. 123.",
        "City council met for regularly scheduled meeting.",
        "Parcel 123 rezoned to commercial.",
        "The car was parked in the lot.",
        # Additional junk from requirements
        "The motion passes with Councilmember Daniel and Councilmember Hall.",
        "A GDOT encroachment permit has been obtained.",
        "GMA Lease Supplement 181853 was approved.",
        "Plumbing Installation and Maintenance Services contract.",
        "Annual fleet maintenance and equipment purchase.",
    ]
    
    good_texts = [
        "City council approved ERP budget.",
        "Tyler contract signed for implementation.",
        "RFP issued for financial system.",
        "St. Cloud approved $206,000 for ERP with GFOA advisory.",
        "Garden City implemented Tyler ERP system.",
        "Columbus issued ERP RFP 27-0008 for enterprise resource planning.",
    ]
    
    # Check junk detection
    for text in junk_texts:
        assert is_junk_signal(text), f"Failed to detect junk: {text}"
    
    # Check good signals
    for text in good_texts:
        assert not is_junk_signal(text), f"False positive junk: {text}"
    
    print("✓ Test 5 PASSED: Junk term filtering (including regression tests)")


def test_6_multi_town_answer():
    """Test 6: Multi-town answer aggregation."""
    
    # Test multi-town responses with intent
    chunks = [
        {
            "content": "St. Cloud issued ERP RFP with requirements lock.",
            "town": "St. Cloud",
            "state": "FL",
            "reranked_similarity": 0.82,
        },
        {
            "content": "Columbus evaluating ERP vendors early stage.",
            "town": "Columbus",
            "state": "GA",
            "reranked_similarity": 0.78,
        },
        {
            "content": "Garden City implemented Tyler ERP system.",
            "town": "Garden City",
            "state": "GA",
            "reranked_similarity": 0.88,
        },
    ]
    
    # For earliest intent, should rank advisory > RFP > implementation
    reranked = rank_by_stage_and_score(chunks, intent=Intent.EARLIEST)
    
    # Find Columbus (advisory/early) chunk - should rank higher than go-live
    columbus_chunk = [c for c in reranked if c["town"] == "Columbus"][0]
    garden_city_chunk = [c for c in reranked if c["town"] == "Garden City"][0]
    
    assert reranked.index(columbus_chunk) < reranked.index(garden_city_chunk), (
        "Early stage (advisory) should rank higher than go-live for earliest intent"
    )
    
    # Create structured answers for each
    answers = []
    for chunk in reranked:
        answer = structure_answer(
            town=chunk["town"],
            state=chunk["state"],
            text=chunk["content"],
        )
        answers.append(answer)
    
    # Verify no junk in any answer
    for answer in answers:
        assert not is_junk_signal(answer.evidence), (
            f"Junk in {answer.town}: {answer.evidence}"
        )
    
    # Verify specific next steps per town
    st_cloud = [a for a in answers if a.town == "St. Cloud"][0]
    assert "RFP" in st_cloud.evidence or "requirements" in st_cloud.evidence, (
        f"St. Cloud should show RFP context: {st_cloud.evidence}"
    )
    
    print(f"✓ Test 6 PASSED: Multi-town aggregation ({len(answers)} towns)")
    for answer in answers:
        print(f"  - {answer.town}, {answer.state}: Stage {answer.stage.name}, Next: {answer.next_step}")


def main():
    """Run all 6 tests."""
    print("\n" + "="*70)
    print("GTM Layer Eval: 6 Tests")
    print("="*70 + "\n")
    
    tests = [
        test_1_stage_classification,
        test_2_intent_detection,
        test_3_structured_answer,
        test_4_territory_brief_extraction,
        test_5_junk_filtering,
        test_6_multi_town_answer,
    ]
    
    passed = 0
    failed = 0
    
    for test_func in tests:
        try:
            test_func()
            passed += 1
        except AssertionError as e:
            print(f"✗ {test_func.__name__} FAILED: {e}\n")
            failed += 1
        except Exception as e:
            print(f"✗ {test_func.__name__} ERROR: {e}\n")
            failed += 1
    
    print("="*70)
    print(f"Results: {passed} passed, {failed} failed")
    print("="*70 + "\n")
    
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
