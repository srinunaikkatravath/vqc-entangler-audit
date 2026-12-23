"""
tests/test_paper_linter.py

Unit test suite for scripts/lint_paper.py to ensure automated regression testing.
"""

import os
import pytest
from scripts.lint_paper import check_paper, get_contaminated_signatures

def test_paper_linter_syntax():
    """Verify that paper linter runs and catches missing files or runs cleanly when present."""
    if os.path.exists("paper/main.tex"):
        res = check_paper()
        assert res["status"] in ["passed", "failed"]
    else:
        res = check_paper()
        assert res["status"] == "error"

def test_contaminated_signatures_exist():
    """Verify that contaminated row signatures are extracted properly."""
    tokens, values = get_contaminated_signatures()
    assert "Best Feature Wire 0" in tokens
    assert "0.7329" in values
