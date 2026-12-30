"""Eval harness: runs labeled questions against the live corpus (needs DATABASE_URL).

    python -m evals.run_eval            # print per-question results + summary
    python -m evals.run_eval --json     # machine-readable output

Metrics: refusal accuracy (answer vs refuse), and for answerable questions
town hit (expected town is the first citation), stage hit, and content hit.
"""
import argparse
import json
import sys
from pathlib import Path

QUESTIONS = Path(__file__).parent / "questions.json"
JUNK = ("zoning", "parcel", "regularly scheduled", "ordinance")


def load_questions(path: Path = QUESTIONS) -> list[dict]:
    items = json.loads(path.read_text())
    ids = [q["id"] for q in items]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate question ids")
    for q in items:
        if q.get("expect") not in ("answer", "refuse"):
            raise ValueError(f"{q['id']}: expect must be 'answer' or 'refuse'")
    return items


def is_refusal(resp) -> bool:
    return not resp.citations and not resp.retrieved_chunks


def score(q: dict, resp) -> dict:
    """Score one response against its label. Returns a dict of boolean checks."""
    refused = is_refusal(resp)
    checks = {"refusal": refused == (q["expect"] == "refuse")}
    if q["expect"] == "refuse":
        return checks
    answer = resp.answer.lower()
    first = resp.citations[0].town if resp.citations else ""
    if "town" in q:
        checks["town"] = first.lower() == q["town"].lower()
    if "towns_any" in q:
        got = {c.town.lower() for c in resp.citations}
        checks["towns_any"] = any(t.lower() in got for t in q["towns_any"])
    if "stage" in q:
        checks["stage"] = f"({q['stage']})".lower() in answer
    if "contains_any" in q:
        checks["contains"] = any(s.lower() in answer for s in q["contains_any"])
    checks["no_junk"] = not any(j in answer for j in JUNK)
    return checks


def summarize(results: list[dict]) -> dict:
    out = {"questions": len(results)}
    names = sorted({k for r in results for k in r["checks"]})
    for name in names:
        rel = [r for r in results if name in r["checks"]]
        out[name] = {"passed": sum(r["checks"][name] for r in rel), "of": len(rel)}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    from app import query

    results = []
    for q in load_questions():
        resp = query.answer_question(question=q["question"], top_k=5, town=q.get("town_filter"))
        results.append({"id": q["id"], "checks": score(q, resp), "answer": resp.answer})
    summary = summarize(results)
    if args.json:
        print(json.dumps({"summary": summary, "results": results}, indent=2))
    else:
        for r in results:
            bad = [k for k, v in r["checks"].items() if not v]
            print(("PASS " if not bad else "FAIL ") + r["id"] + (f"  failed: {bad}" if bad else ""))
        print(json.dumps(summary, indent=2))
    return 0 if all(all(r["checks"].values()) for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
