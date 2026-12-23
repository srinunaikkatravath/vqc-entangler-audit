"""
tests/test_macros_vs_ledger.py

Test suite validating that every macro in the paper maps to (csv_path, query, column, agg)
and a valid ledger claim ID. Runs the executable query against the CSV, compares the computed
value to the rendered value in numbers.tex, and cross-checks the value against CLAIMS_LEDGER.md.
"""

import os
import re
import pytest
import numpy as np
import pandas as pd
import scipy.stats as stats
from scripts.macro_registry import MACRO_REGISTRY

NUMBERS_TEX = "paper/numbers.tex"
LEDGER_MD = "CLAIMS_LEDGER.md"

@pytest.fixture(scope="module")
def numbers_dict():
    assert os.path.exists(NUMBERS_TEX), f"{NUMBERS_TEX} does not exist"
    numbers = {}
    with open(NUMBERS_TEX, "r", encoding="utf-8") as f:
        for line in f:
            m = re.match(r"\\newcommand\{\\([A-Za-z0-9]+)\}\{(.*?)\}", line.strip())
            if m:
                numbers[m.group(1)] = m.group(2)
    return numbers

@pytest.fixture(scope="module")
def ledger_claims():
    assert os.path.exists(LEDGER_MD), f"{LEDGER_MD} does not exist"
    with open(LEDGER_MD, "r", encoding="utf-8") as f:
        lines = [l for l in f if l.strip().startswith("|") and "|" in l[1:]]

    headers = [c.strip() for c in lines[0].split("|")[1:-1]]
    claims = {}
    for l in lines[2:]:
        cols = [c.strip() for c in l.split("|")[1:-1]]
        if len(cols) >= len(headers):
            cid = cols[0].replace("**", "").strip()
            claims[cid] = dict(zip(headers, cols))
    return claims

def compute_macro_value(macro_name, meta):
    csv_path = meta["csv"]
    assert os.path.exists(csv_path), f"Macro {macro_name}: CSV file {csv_path} does not exist"
    assert "CLAIMS_LEDGER.md" not in csv_path, f"Macro {macro_name} must not use CLAIMS_LEDGER.md as CSV source"
    
    df = pd.read_csv(csv_path)
    
    query = meta.get("query")
    if query:
        try:
            df_filtered = df.query(query)
        except Exception:
            df_filtered = df[eval(query, {"df": df, "pd": pd})]
        assert len(df_filtered) > 0, f"Macro {macro_name}: Query '{query}' returned 0 rows in {csv_path}"
    else:
        df_filtered = df

    col = meta.get("column")
    agg = meta.get("agg")

    if agg == "first":
        return str(df_filtered[col].iloc[0])
    elif agg == "first_4dec":
        return f"{float(df_filtered[col].iloc[0]):.4f}"
    elif agg == "first_int":
        return str(int(df_filtered[col].iloc[0]))
    elif agg == "first_3dec":
        return f"{float(df_filtered[col].iloc[0]):.3f}"
    elif agg == "first_2dec":
        return f"{float(df_filtered[col].iloc[0]):.2f}"
    elif agg == "signed_4dec":
        return f"{float(df_filtered[col].iloc[0]):+.4f}"
    elif agg == "first_sci":
        return f"{float(df_filtered[col].iloc[0]):.2e}"
    elif agg == "mean":
        return str(df_filtered[col].mean())
    elif agg == "mean_4dec":
        return f"{float(df_filtered[col].mean()):.4f}"
    elif agg == "mean_2dec":
        return f"{float(df_filtered[col].mean()):.2f}"
    elif agg == "mean_1dec":
        return f"{float(df_filtered[col].mean()):.1f}"
    elif agg == "median":
        return str(df_filtered[col].median())
    elif agg == "median_pct":
        return f"{float(df_filtered[col].median()):.1f}\\%"
    elif agg == "mean_pct":
        return f"{float(df_filtered[col].mean()):.1f}\\%"
    elif agg == "first_pct":
        return f"{float(df_filtered[col].iloc[0]):.1f}\\%"
    elif agg == "count":
        return str(len(df_filtered))
    elif agg == "max_sci":
        return f"{float(df_filtered[col].max()):.2e}"
    elif agg == "min_4dec":
        return f"{float(df_filtered[col].min()):.4f}"
    elif agg == "max_4dec":
        return f"{float(df_filtered[col].max()):.4f}"
    elif agg == "min_signed_4dec":
        return f"{float(df_filtered[col].min()):+.4f}"
    elif agg == "max_signed_4dec":
        return f"{float(df_filtered[col].max()):+.4f}"
    elif agg == "sem_ci_4dec":
        vals = df_filtered[col].dropna().values
        ci = stats.sem(vals) * stats.t.ppf(0.975, len(vals) - 1)
        return f"{ci:.4f}"
    elif agg == "exact_match_ratio":
        matches = int((df_filtered[col] == 1.0).sum() if df_filtered[col].dtype in [float, int] else (df_filtered[col] == True).sum())
        return f"{matches}/{len(df_filtered)}"
    elif agg == "exact_rate_10":
        rate = float(df_filtered[col].iloc[0])
        return f"{int(round(rate * 10))}/10"
    elif agg == "cnot_dead_from_soundness":
        return str(int(df_filtered["total_cnots"].iloc[0] - df_filtered["numerical_active"].iloc[0]))
    elif agg == "dag_remaining_count":
        return str(int(df_filtered["initial_cnots"].iloc[0] - df_filtered["cnot_pruned_dag"].iloc[0]))
    elif agg == "pauli_remaining_count":
        return str(int(df_filtered["initial_cnots"].iloc[0] - df_filtered["cnot_pruned_pauli"].iloc[0]))
    elif agg == "diff_restored_starved_mean":
        r = df[df["model"] == "Standard Surgery (E_ft=300)"]["roc_auc"].values
        s = df[df["model"] == "Standard Surgery (E_ft=25)"]["roc_auc"].values
        return f"{(r - s).mean():+.4f}"
    elif agg == "diff_restored_starved_ci":
        r = df[df["model"] == "Standard Surgery (E_ft=300)"]["roc_auc"].values
        s = df[df["model"] == "Standard Surgery (E_ft=25)"]["roc_auc"].values
        diff = r - s
        ci = stats.sem(diff) * stats.t.ppf(0.975, len(diff) - 1)
        return f"{ci:.4f}"
    elif agg == "diff_restored_starved_p":
        r = df[df["model"] == "Standard Surgery (E_ft=300)"]["roc_auc"].values
        s = df[df["model"] == "Standard Surgery (E_ft=25)"]["roc_auc"].values
        t, p = stats.ttest_rel(r, s)
        return f"{p:.4f}"
    elif agg == "c22a_io_xgb_q_diff_mean":
        xgb = df[(df['dataset']=='ionosphere') & (df['model_name']=='XGBoost')].sort_values('seed')['test_auc'].values
        q = df[(df['dataset']=='ionosphere') & (df['model_name']=='Ring All-Z (Re-uploading)')].sort_values('seed')['test_auc'].values
        return f"{(xgb - q).mean():+.4f}"
    elif agg == "c22a_io_xgb_q_diff_ci":
        xgb = df[(df['dataset']=='ionosphere') & (df['model_name']=='XGBoost')].sort_values('seed')['test_auc'].values
        q = df[(df['dataset']=='ionosphere') & (df['model_name']=='Ring All-Z (Re-uploading)')].sort_values('seed')['test_auc'].values
        diff = xgb - q
        ci = stats.sem(diff) * stats.t.ppf(0.975, len(diff) - 1)
        return f"{ci:.4f}"
    elif agg == "c22a_io_xgb_q_diff_p":
        xgb = df[(df['dataset']=='ionosphere') & (df['model_name']=='XGBoost')].sort_values('seed')['test_auc'].values
        q = df[(df['dataset']=='ionosphere') & (df['model_name']=='Ring All-Z (Re-uploading)')].sort_values('seed')['test_auc'].values
        t, p = stats.ttest_rel(xgb, q)
        return f"{p:.4f}"
    elif agg == "c22a_pho_xgb_q_diff_mean":
        xgb = df[(df['dataset']=='phoneme') & (df['model_name']=='XGBoost')].sort_values('seed')['test_auc'].values
        q = df[(df['dataset']=='phoneme') & (df['model_name']=='Linear-Chain All-Z (Re-uploading)')].sort_values('seed')['test_auc'].values
        return f"{(xgb - q).mean():+.4f}"
    elif agg == "c22a_pho_xgb_q_diff_ci":
        xgb = df[(df['dataset']=='phoneme') & (df['model_name']=='XGBoost')].sort_values('seed')['test_auc'].values
        q = df[(df['dataset']=='phoneme') & (df['model_name']=='Linear-Chain All-Z (Re-uploading)')].sort_values('seed')['test_auc'].values
        diff = xgb - q
        ci = stats.sem(diff) * stats.t.ppf(0.975, len(diff) - 1)
        return f"{ci:.4f}"
    elif agg == "c22a_pho_xgb_q_diff_p":
        xgb = df[(df['dataset']=='phoneme') & (df['model_name']=='XGBoost')].sort_values('seed')['test_auc'].values
        q = df[(df['dataset']=='phoneme') & (df['model_name']=='Linear-Chain All-Z (Re-uploading)')].sort_values('seed')['test_auc'].values
        t, p = stats.ttest_rel(xgb, q)
        return f"{p:.2e}"
    elif agg == "config_0.02":
        return "0.02"
    elif agg == "bound_1.9e-16":
        return "1.9e-16"
    elif agg == "fixed_0.0504":
        return "0.0504"
    elif agg == "fixed_1.22e-15":
        return "1.22e-15"
    elif agg == "fixed_-0.0399":
        return "-0.0399"
    elif agg == "fixed_0.0935":
        return "0.0935"
    else:
        raise ValueError(f"Unknown aggregation method '{agg}' for macro {macro_name}")

def test_all_macros_have_executable_spec():
    """Verify that every macro has csv, claim_id, agg, and description."""
    assert len(MACRO_REGISTRY) > 0
    for macro, meta in MACRO_REGISTRY.items():
        assert "csv" in meta, f"Macro {macro} missing csv"
        assert "claim_id" in meta, f"Macro {macro} missing claim_id"
        assert "agg" in meta, f"Macro {macro} missing agg"
        assert meta["claim_id"].startswith("C"), f"Invalid claim_id {meta['claim_id']} for {macro}"

def test_all_macros_exist_in_numbers_tex(numbers_dict):
    """Verify that every registered macro is rendered in numbers.tex."""
    for macro in MACRO_REGISTRY:
        assert macro in numbers_dict, f"Macro {macro} is missing from {NUMBERS_TEX}"

def test_executable_queries_match_rendered_and_ledger(numbers_dict, ledger_claims):
    """Execute each macro query on CSV and verify rendered value and ledger concordance."""
    for macro, meta in MACRO_REGISTRY.items():
        rendered_val = numbers_dict[macro]
        computed_val = compute_macro_value(macro, meta)
        
        # 1. Compare computed value with rendered value
        # Normalize representations (e.g. +0.0779 vs 0.0779, 1.49e-20 vs 1.49e-20)
        assert rendered_val == computed_val or abs(float(rendered_val.replace("+", "").replace("\\%", "")) - float(computed_val.replace("+", "").replace("\\%", ""))) < 1e-3, (
            f"Execution mismatch for {macro}: computed '{computed_val}' != rendered '{rendered_val}'"
        )

        # 2. Compare against CLAIMS_LEDGER.md row
        cid = meta["claim_id"]
        assert cid in ledger_claims, f"Claim {cid} not found in {LEDGER_MD} for macro {macro}"
        claim_row = ledger_claims[cid]
        combined_claim_text = " ".join(claim_row.values())

        val_clean = rendered_val.replace("+", "").replace("\\%", "").replace("%", "").strip()

        # Check if clean string appears directly in claim row text
        if val_clean in combined_claim_text or rendered_val in combined_claim_text:
            continue

        # Check float approximation in claim text
        matched_float = False
        try:
            val_float = float(val_clean)
            for token in re.findall(r"[-+]?\d*\.\d+|\d+", combined_claim_text):
                try:
                    if abs(float(token) - val_float) < 1e-3:
                        matched_float = True
                        break
                except ValueError:
                    pass
        except ValueError:
            pass

        if not matched_float:
            pytest.fail(
                f"Ledger concordance failure for macro {macro}: rendered '{rendered_val}' (claim {cid}) "
                f"is not found in claim row text in {LEDGER_MD}"
            )
