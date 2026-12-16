from app.gtm import has_hard_junk, structure_answer, Stage


def test_sewer_sentence_is_hard_junk():
    assert has_hard_junk("Replace terra cotta sewer lines on Main Street")
    assert has_hard_junk("Wastewater treatment plant upgrade")
    assert not has_hard_junk("Tyler Technologies financial agreement approved")


def test_brief_evidence_skips_sewer_sentence():
    text = (
        "Council discussed terra cotta sewer replacement near Tyler Street. "
        "Council approved the Tyler Technologies financial and revenue management "
        "system agreement budgeted in IT."
    )
    ans = structure_answer("Garden City", "GA", text, Stage.VENDOR_AGREEMENT)
    assert "sewer" not in ans.evidence.lower()
    assert "tyler technologies" in ans.evidence.lower()
