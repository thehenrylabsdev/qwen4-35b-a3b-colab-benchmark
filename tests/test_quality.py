import sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).parents[1] / "bench"))
from quality import value, wilson


@pytest.mark.parametrize("text,want", [
    ("16-3-4=9, 9*2=18\nANSWER: 18", 18), ("**ANSWER: $1,250.50**", 1250.5), ("ANSWER: -4 apples, not 7", -4),
    ("ANSWER: 1 wait, ANSWER: 2", 2), ("so the total is 42.", 42), ("no digits", None), ("7 then ANSWER: none", 7)])
def test_value(text, want):
    assert value(text) == want


def test_wilson_contains_p():
    lo, hi = wilson(190, 200)
    assert .90 < lo < .95 < hi < .98
