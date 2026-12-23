"""
Unit test for Semantic Report Linter:
Verifies that the linter successfully passes on correct tables and reliably
detects and flags transposed rows, mismatched numbers, and cross-phase copied rows.
"""

import os
import sys
import pytest

sys.path.insert(0, os.path.abspath("."))
from scripts.lint_report import (
    lint_phase3b_classical_baselines,
    lint_phase4c_tables,
    lint_phase5b_tables,
    lint_narrative_prose,
    lint_claims_ledger,
)


def test_linter_passes_on_correct_table():
    correct_markdown = """
| Dataset | Classical Model | 4-Feature Input (Mean $\\pm$ 95% CI) | All Raw Features Input (Mean $\\pm$ 95% CI) | Raw Feature Gain ($\\Delta\\text{AUC}$) |
| :--- | :--- | :---: | :---: | :---: |
| **Ionosphere** ($D_{\\text{raw}}=34$) | Logistic Regression | $0.8167 \\pm 0.0246$ | $0.9099 \\pm 0.0163$ | $+0.0932$ |
| | Poly-Logistic Regression (Deg 2) | $0.9477 \\pm 0.0152$ | $0.9742 \\pm 0.0094$ | $+0.0265$ |
| | SVM-RBF | $0.9476 \\pm 0.0138$ | $\\mathbf{0.9802 \\pm 0.0073}$ | $+0.0326$ |
| | Tuned MLP (Grid Search) | $0.9413 \\pm 0.0147$ | $0.9607 \\pm 0.0128$ | $+0.0194$ |
| | XGBoost | $0.9521 \\pm 0.0128$ | $0.9641 \\pm 0.0077$ | $+0.0120$ |
"""
    res = lint_phase3b_classical_baselines(correct_markdown)
    assert res["status"] == "ok"
    assert res["flagged_count"] == 0


def test_linter_detects_transposed_row():
    # In this broken markdown, Ionosphere has Phoneme's values transposed:
    # LR: 0.8415 (untraced), Poly-LR: 0.8745 (Phoneme XGB), SVM: 0.8718 (untraced), MLP: 0.8467 (Phoneme Poly-LR)
    transposed_markdown = """
| Dataset | Classical Model | 4-Feature Input (Mean $\\pm$ 95% CI) | All Raw Features Input (Mean $\\pm$ 95% CI) | Raw Feature Gain ($\\Delta\\text{AUC}$) |
| :--- | :--- | :---: | :---: | :---: |
| **Ionosphere** ($D_{\\text{raw}}=34$) | Logistic Regression | $0.8415 \\pm 0.0249$ | $0.9099 \\pm 0.0163$ | $+0.0932$ |
| | Poly-Logistic Regression (Deg 2) | $0.8745 \\pm 0.0202$ | $0.9742 \\pm 0.0094$ | $+0.0265$ |
| | SVM-RBF | $0.8718 \\pm 0.0189$ | $\\mathbf{0.9802 \\pm 0.0073}$ | $+0.0326$ |
| | Tuned MLP (Grid Search) | $0.8467 \\pm 0.0238$ | $0.9312 \\pm 0.0194$ | $+0.0194$ |
| | XGBoost | $0.8660 \\pm 0.0203$ | $0.9641 \\pm 0.0077$ | $+0.0120$ |
"""
    res = lint_phase3b_classical_baselines(transposed_markdown)
    assert res["status"] == "ok"
    assert res["flagged_count"] > 0
    flagged_models = [fl["model"] for fl in res["flagged"]]
    assert "Logistic Regression" in flagged_models
    assert "Poly-Logistic Regression (Deg 2)" in flagged_models
    assert "SVM-RBF" in flagged_models
    assert "Tuned MLP (Grid Search)" in flagged_models
    assert "XGBoost" in flagged_models


def test_linter_detects_cross_phase_copied_row():
    # In this broken markdown for Table 16.1, the Full Ring row has copied the Phase 3B Re-uploading 20-seed value (0.9547)
    copied_markdown = """
### Table 16.1: Phase 4C Consolidated Benchmark on 10 Paired Seeds
| Dataset | Method | Protocol | Budget $k$ | Total Nfev | Test ROC-AUC (Mean $\\pm$ 95% CI) | SD |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Synthetic Interaction** | Full 8-CNOT Ring (Single-Encoding, 500 Evals) | Proto B | 8 | 500 | $0.9547 \\pm 0.0143$ | $0.0306$ |
"""
    res = lint_phase4c_tables(copied_markdown)
    assert res["flagged_count"] > 0
    errors = [fl["error"] for fl in res["flagged"]]
    assert any("CROSS-PHASE COPIED ROW ERROR" in err for err in errors)


def test_linter_detects_phase5b_mismatch():
    # 1. Correct Phase 5B Table snippet
    valid_p5b_md = """
### Table 18.2: Two One-Sided Tests (TOST) for Pruning vs. Fixed Linear Chain ($\\Delta = \\pm 0.02$)
| Dataset | Method Evaluated | Budget ($k$) | Evals | Paired Diff ($\\Delta$) $\\pm$ 95% CI | Paired SD ($s_d$) | 90% CI of Diff | Lower Test $t_1$ ($p_1$) | Upper Test $t_2$ ($p_2$) | Overall $p_{\\text{TOST}}$ | Conclusion (Margin $\\Delta=\\pm 0.02$) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| synthetic_interaction | **LOGO (Proto B)** | 4 | 500 | $-0.0004 \\pm 0.0451$ | 0.0631 | $-0.0369, +0.0362$ | 0.979 (0.1765) | -1.024 (0.1663) | **0.1765** | Equivalence NOT Established (Inconclusive) |
"""
    res_valid = lint_phase5b_tables(valid_p5b_md)
    assert res_valid["status"] == "ok"
    assert res_valid["flagged_count"] == 0

    # 2. Corrupted Phase 5B snippet (altering diff from -0.0004 to +0.0500)
    corrupted_p5b_md = """
### Table 18.2: Two One-Sided Tests (TOST) for Pruning vs. Fixed Linear Chain ($\\Delta = \\pm 0.02$)
| Dataset | Method Evaluated | Budget ($k$) | Evals | Paired Diff ($\\Delta$) $\\pm$ 95% CI | Paired SD ($s_d$) | 90% CI of Diff | Lower Test $t_1$ ($p_1$) | Upper Test $t_2$ ($p_2$) | Overall $p_{\\text{TOST}}$ | Conclusion (Margin $\\Delta=\\pm 0.02$) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| synthetic_interaction | **LOGO (Proto B)** | 4 | 500 | $+0.0500 \\pm 0.0451$ | 0.0631 | $-0.0369, +0.0362$ | 0.979 (0.1765) | -1.024 (0.1663) | **0.1765** | Equivalence NOT Established (Inconclusive) |
"""
    res_corrupt = lint_phase5b_tables(corrupted_p5b_md)
    assert res_corrupt["status"] == "ok"
    assert res_corrupt["flagged_count"] > 0
    assert any("Mean diff mismatch" in fl["error"] for fl in res_corrupt["flagged"])


def test_linter_narrative_prose_audit():
    # Valid prose containing canonical paper numbers
    valid_prose = """
    In Phase 4D, Greedy Forward Growth achieves 0.9835 on synthetic and 0.8594 on ionosphere.
    The validation oracle achieves 0.9706 on synthetic, yielding empirical regret of -0.0130.
    The single ring reference achieves 0.8840 on ionosphere and 0.9025 for re-uploading, while phoneme linear chain is 0.7961.
    At 6 qubits, greedy achieves 0.8243 on synthetic and 0.8564 on ionosphere, while full ring reaches 0.8795 and 0.8614.
    """
    res_valid = lint_narrative_prose(valid_prose)
    assert res_valid["status"] == "ok"
    assert res_valid["flagged_count"] == 0

    # Broken prose missing required canonical value 0.9835
    broken_prose = """
    In Phase 4D, Greedy Forward Growth achieves 0.9999 on synthetic.
    """
    res_broken = lint_narrative_prose(broken_prose)
    assert res_broken["status"] == "ok"
    assert res_broken["flagged_count"] > 0
    assert any("synthetic_4q_greedy_k4_mean" in fl["key"] for fl in res_broken["flagged"])


def test_lint_claims_ledger_passes_on_valid_ledger():
    res = lint_claims_ledger()
    assert res["status"] == "ok"
    assert res["flagged_count"] == 0
    assert res["total_checked"] >= 26


def test_lint_claims_ledger_detects_corrupted_metric():
    with open("CLAIMS_LEDGER.md", "r", encoding="utf-8") as f:
        text = f.read()

    # Corrupt C8: substitute 0.1686 with 0.1264
    corrupted_text = text.replace("0.1686", "0.1264")
    res = lint_claims_ledger(ledger_text=corrupted_text)
    assert res["status"] == "ok"
    assert res["flagged_count"] > 0
    flagged_ids = [fl["claim_id"] for fl in res["flagged"]]
    assert "C8" in flagged_ids


def test_lint_claims_ledger_detects_invalid_status_rule():
    with open("CLAIMS_LEDGER.md", "r", encoding="utf-8") as f:
        text = f.read()

    # Corrupt C6: change **Borderline to **Supported
    corrupted_text = text.replace("**Borderline (p_adj = 0.0504)**", "**Supported**")
    res = lint_claims_ledger(ledger_text=corrupted_text)
    assert res["status"] == "ok"
    assert res["flagged_count"] > 0
    flagged_ids = [fl["claim_id"] for fl in res["flagged"]]
    assert "C6" in flagged_ids


def test_lint_claims_ledger_detects_malformed_columns():
    with open("CLAIMS_LEDGER.md", "r", encoding="utf-8") as f:
        lines = f.readlines()

    # Corrupt first claim row by dropping columns (e.g. 10 columns instead of 13)
    corrupted_lines = []
    for l in lines:
        if l.strip().startswith("| **C1**"):
            parts = [p.strip() for p in l.split("|")[1:-1]]
            # Truncate to 10 parts
            corrupted_lines.append("| " + " | ".join(parts[:10]) + " |\n")
        else:
            corrupted_lines.append(l)

    corrupted_text = "".join(corrupted_lines)
    res = lint_claims_ledger(ledger_text=corrupted_text)
    assert res["status"] == "ok"
    assert res["flagged_count"] > 0
    assert any("Malformed row: expected exactly 13 columns" in fl["error"] for fl in res["flagged"])


def test_lint_claims_ledger_detects_20seed_mismatch():
    with open("CLAIMS_LEDGER.md", "r", encoding="utf-8") as f:
        text = f.read()

    # Corrupt Phoneme Ring Reup in C21b from 0.8256 to 0.8271
    corrupted_text = text.replace("0.8256", "0.8271")
    res = lint_claims_ledger(ledger_text=corrupted_text)
    assert res["status"] == "ok"
    assert res["flagged_count"] > 0
    flagged_ids = [fl["claim_id"] for fl in res["flagged"]]
    assert "C21b" in flagged_ids or "CONFLICT_CHECK" in flagged_ids


def test_lint_claims_ledger_detects_conflicting_values():
    with open("CLAIMS_LEDGER.md", "r", encoding="utf-8") as f:
        text = f.read()

    # Inject conflicting 0.9025 into ledger text
    corrupted_text = text.replace("0.9178", "0.9025")
    res = lint_claims_ledger(ledger_text=corrupted_text)
    assert res["status"] == "ok"
    assert res["flagged_count"] > 0
    flagged_ids = [fl["claim_id"] for fl in res["flagged"]]
    assert "CONFLICT_CHECK" in flagged_ids


def test_lint_claims_ledger_detects_c31b_matched_readout_corruption():
    with open("CLAIMS_LEDGER.md", "r", encoding="utf-8") as f:
        text = f.read()

    # Corrupt Phase 2f matched readout gain in C31b from -0.0276 to +0.0500
    corrupted_text = text.replace("-0.0276", "+0.0500")
    res = lint_claims_ledger(ledger_text=corrupted_text)
    assert res["status"] == "ok"
    assert res["flagged_count"] > 0
    flagged_ids = [fl["claim_id"] for fl in res["flagged"]]
    assert "C31b" in flagged_ids





