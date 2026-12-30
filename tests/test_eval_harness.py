from types import SimpleNamespace as NS
import pytest
from evals import run_eval as ev


def resp(answer="", towns=()):
    cites = [NS(town=t) for t in towns]
    return NS(answer=answer, citations=cites, retrieved_chunks=cites)


def test_questions_file_is_valid_and_covers_refusals():
    qs = ev.load_questions()
    assert sum(q["expect"] == "refuse" for q in qs) >= 3
    assert sum(q["expect"] == "answer" for q in qs) >= 5


def test_refusal_scoring():
    q = {"id": "x", "expect": "refuse"}
    assert ev.score(q, resp())["refusal"]
    assert not ev.score(q, resp("St. Cloud, FL (Advisory): ...", ["St. Cloud"]))["refusal"]


def test_answer_scoring_town_stage_content():
    q = {"id": "x", "expect": "answer", "town": "St. Cloud", "stage": "Advisory", "contains_any": ["GFOA"]}
    good = ev.score(q, resp("St. Cloud, FL (Advisory): GFOA work", ["St. Cloud"]))
    assert all(good.values())
    bad = ev.score(q, resp("Columbus, GA (Rfp): zoning", ["Columbus"]))
    assert not bad["town"] and not bad["stage"] and not bad["contains"] and not bad["no_junk"]


def test_answering_when_should_refuse_fails_and_summary_counts():
    q = {"id": "x", "expect": "answer", "town": "Columbus"}
    r = ev.score(q, resp())
    assert not r["refusal"]
    s = ev.summarize([{"id": "x", "checks": r}, {"id": "y", "checks": {"refusal": True}}])
    assert s["refusal"] == {"passed": 1, "of": 2}


def test_duplicate_ids_rejected(tmp_path):
    p = tmp_path / "q.json"
    p.write_text('[{"id":"a","question":"q","expect":"refuse"},{"id":"a","question":"q","expect":"refuse"}]')
    with pytest.raises(ValueError):
        ev.load_questions(p)
