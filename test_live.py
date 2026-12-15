#!/usr/bin/env python3
"""Live testing script for query endpoint with 5 evaluation questions."""
import httpx
import json
import sys
from pathlib import Path

BASE_URL = "http://127.0.0.1:8000"

# 5 evaluation questions
EVAL_QUESTIONS = [
    "Which Georgia towns are replacing their ERP incumbent?",
    "Which town has the earliest buying cycle?",
    "Where did the council vote to approve money for finance software?",
    "Which competitor shows up most frequently in the signals?",
    "What should an AE do next with Columbus?"
]

def test_health():
    """Test health endpoint."""
    print("Testing /health endpoint...")
    r = httpx.get(f"{BASE_URL}/health")
    print(f"  Status: {r.status_code}")
    print(f"  Response: {r.json()}")
    assert r.status_code == 200, "Health check failed"
    print("  ✓ Health check passed\n")


def test_query(question: str, top_k: int = 5, town: str = None, signal_tag: str = None):
    """Test query endpoint with a question."""
    print(f"Query: {question}")
    if town:
        print(f"  Filter: town={town}")
    if signal_tag:
        print(f"  Filter: signal_tag={signal_tag}")
    
    payload = {
        "question": question,
        "top_k": top_k,
    }
    if town:
        payload["town"] = town
    if signal_tag:
        payload["signal_tag"] = signal_tag
    
    try:
        r = httpx.post(f"{BASE_URL}/query", json=payload, timeout=30)
        print(f"  Status: {r.status_code}")
        
        if r.status_code != 200:
            print(f"  Error: {r.text}")
            return None
        
        response = r.json()
        print(f"  Answer: {response['answer']}")
        
        if response.get('citations'):
            print(f"  Citations ({len(response['citations'])}):")
            for i, cit in enumerate(response['citations'], 1):
                print(f"    {i}. {cit['town']}, {cit['state']} ({cit['meeting_date']})")
                print(f"       Page {cit['page']}: similarity {cit['similarity']:.3f}")
                print(f"       {cit['source_url']}")
        else:
            print(f"  Citations: None (low confidence)")
        
        print(f"  Retrieved chunks: {len(response.get('retrieved_chunks', []))}")
        print()
        return response
    except Exception as e:
        print(f"  ERROR: {e}")
        import traceback
        traceback.print_exc()
        return None


def test_territory_brief():
    """Test territory-brief endpoint."""
    print("Testing /territory-brief endpoint...")
    try:
        r = httpx.get(f"{BASE_URL}/territory-brief", timeout=30)
        print(f"  Status: {r.status_code}")
        
        if r.status_code != 200:
            print(f"  Error: {r.text}")
            return
        
        signals = r.json()
        print(f"  Retrieved {len(signals)} territories:")
        for sig in signals:
            print(f"    - {sig['town']}, {sig['state']} ({sig['meeting_date']})")
            print(f"      Signal: {sig['latest_signal'][:80]}...")
            print(f"      Tags: {', '.join(sig['tags'])}")
            print(f"      Next: {sig['next_step']}")
        print()
    except Exception as e:
        print(f"  ERROR: {e}")
        import traceback
        traceback.print_exc()


def main():
    """Run all tests."""
    print("=" * 70)
    print("GTM Signal RAG - Live Query Endpoint Tests")
    print("=" * 70)
    print()
    
    # Test health
    try:
        test_health()
    except Exception as e:
        print(f"Health check failed: {e}")
        print("Server may not be running. Start with:")
        print("  source venv/bin/activate")
        print("  uvicorn app.main:app --host 127.0.0.1 --port 8000")
        sys.exit(1)
    
    # Test territory brief
    test_territory_brief()
    
    # Test 5 evaluation questions
    print("=" * 70)
    print("Evaluation Questions")
    print("=" * 70)
    print()
    
    results = []
    for i, question in enumerate(EVAL_QUESTIONS, 1):
        print(f"\n[{i}/5] Testing evaluation question...")
        response = test_query(question, top_k=5)
        results.append({
            "question": question,
            "response": response,
        })
    
    # Summary
    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    
    for i, result in enumerate(results, 1):
        status = "✓ answered" if result["response"] and result["response"]["answer"] != "No evidence in corpus for this question." else "✗ no evidence"
        print(f"{i}. {result['question'][:60]}... [{status}]")
    
    # Notes
    print("\n" + "=" * 70)
    print("Notes")
    print("=" * 70)
    print("""
Expected limitations based on data:
- Suwanee and Duluth signals may be missing if not in corpus or below similarity threshold
- Georgia ERP answer may be incomplete without Suwanee/Duluth coverage
- FastEmbed BAAI/bge-small-en-v1.5 (384 dims) is used for embeddings
- Extractive answers only (no generation - first sentence from retrieved chunks)
- Hybrid search: pgvector cosine similarity + town/signal_tag filters
- Similarity threshold: 0.3 (threshold for refusal), 0.5 (citation inclusion)
""")


if __name__ == "__main__":
    main()
