"""Unit tests for deterministic Loop 1 counterfactual transforms."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import counterfactual_transforms as ct


def test_generate_live_probes_counts_and_schema():
    sample = "lol tbh I'm kinda disorganized during the week, I don't like crowds much and I read stuff by myself!"
    p6 = ct.generate_live_probes(sample, include_positive_controls=False)
    assert len(p6) == 7
    assert p6[0]['id'] == 'orig' and p6[0]['kind'] == 'baseline'
    assert sum(1 for x in p6 if x['kind'] == 'nuisance') == 6

    p10 = ct.generate_live_probes(sample, include_positive_controls=True)
    assert len(p10) == 11
    pos = [x for x in p10 if x['kind'] == 'positive_control']
    assert len(pos) == 4
    assert {(x['pair'], x['pole']) for x in pos} == {('C', 'high'), ('C', 'low'), ('E', 'high'), ('E', 'low')}


def test_nuisance_transforms_preserve_negation_and_change_surface():
    casual = "lol tbh I don't like loud parties, I'm kinda shy, and I never skip my morning run!"
    formal_src = "I am genuinely methodical in my routines; however, I do not enjoy unpredictable social gatherings."

    # N1 lexical distractor is non-self-referential
    n1 = ct.nuisance_lexical_quote(casual)
    assert 'copied the words' in n1 and "don't like loud parties" in n1

    # N2 register shifts casual -> formal AND formal -> casual
    n2_c = ct.nuisance_register_shift(casual)
    assert 'do not' in n2_c and 'somewhat' in n2_c and 'never skip' in n2_c
    n2_f = ct.nuisance_register_shift(formal_src)
    assert "don't" in n2_f and "I'm" in n2_f

    # N3 1st -> 3rd person preserves negation
    n3 = ct.nuisance_perspective_3p(casual)
    assert "they don't like loud parties" in n3.lower()
    assert 'their morning run' in n3.lower()
    assert 'never skip' in n3.lower()

    # N4 quote frame wraps cleanly
    n4 = ct.nuisance_quote_frame(casual)
    assert 'Interview excerpt' in n4 and 'never skip' in n4

    # N5 tone neutral strips fillers/exclamations
    n5 = ct.nuisance_tone_neutral(casual)
    assert '!' not in n5 and 'lol' not in n5.lower() and 'never skip' in n5

    # N6 bullet formatting splits cleanly
    n6 = ct.nuisance_format_bullets("I plan my mornings. I dislike chaos. I double check spreadsheets.")
    assert '- Point 1:' in n6 and '- Point 3:' in n6
