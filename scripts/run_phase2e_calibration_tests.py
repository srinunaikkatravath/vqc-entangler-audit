"""
Phase 2e Item 6: Calibration Paired Tests Across 20 Seeds.
Evaluates:
- Uncalibrated VQC
- Platt Scaling (logistic sigmoid calibration on validation set)
- Isotonic Regression (piecewise non-decreasing calibration on validation set)
Across 20 random seeds on Pima test set.
Metrics:
- Expected Calibration Error (ECE)
- Brier Score Loss
- ROC-AUC
Computes paired differences, Student's t 95% CIs, Wilcoxon signed-rank tests,
and Holm-Bonferroni step-down correction.
Labels results as 'Statistically Significant' if Holm p < 0.05, else 'Suggestive'.
"""

import os
import sys
sys.path.insert(0, os.path.abspath("."))
os.environ["MPLCONFIGDIR"] = ".mplcache"

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression

from src.federated.circuit import FederatedVQC
from src.federated.client import HospitalClient
from src.federated.server import compute_ece
from scripts.execute_phase2c import load_splits, t_ci

SEEDS_20 = [42, 123, 999, 101, 777, 12, 34, 56, 78, 90, 111, 222, 333, 444, 555, 666, 778, 888, 998, 1000]
OUT_DIR = "results"
os.makedirs(OUT_DIR, exist_ok=True)


def holm_bonferroni(p_values):
    p_values = np.asarray(p_values)
    m = len(p_values)
    sort_idx = np.argsort(p_values)
    sorted_p = p_values[sort_idx]
    
    adj_p = np.zeros(m)
    cum_max = 0.0
    for k in range(m):
        raw_adj = sorted_p[k] * (m - k)
        raw_adj = min(1.0, max(cum_max, raw_adj))
        cum_max = raw_adj
        adj_p[k] = raw_adj
        
    orig_adj = np.zeros(m)
    orig_adj[sort_idx] = adj_p
    return orig_adj


def run_calibration_evaluation():
    print("=" * 80)
    print("PHASE 2e - ITEM 6: CALIBRATION ABLATION & PAIRED TESTS (20 SEEDS)")
    print("=" * 80)

    raw_records = []

    for s in SEEDS_20:
        X_tr, y_tr, X_val, y_val, X_te, y_te = load_splits(s)

        client = HospitalClient(client_id=0, X_train=X_tr, y_train=y_tr, random_state=s)
        client.train_local(max_iter=150, surgery_mode=None)

        # Uncalibrated raw probabilities
        val_probs = client.vqc.predict_proba(X_val)[:, 1]
        te_probs_raw = client.vqc.predict_proba(X_te)[:, 1]

        ece_raw = compute_ece(te_probs_raw, y_te)
        brier_raw = float(brier_score_loss(y_te, te_probs_raw))
        auc_raw = float(roc_auc_score(y_te, te_probs_raw))

        # 1. Platt scaling (Logistic Regression on validation probabilities)
        platt = LogisticRegression(C=1e5, solver="lbfgs")
        platt.fit(val_probs.reshape(-1, 1), y_val)
        te_probs_platt = platt.predict_proba(te_probs_raw.reshape(-1, 1))[:, 1]

        ece_platt = compute_ece(te_probs_platt, y_te)
        brier_platt = float(brier_score_loss(y_te, te_probs_platt))
        auc_platt = float(roc_auc_score(y_te, te_probs_platt))

        # 2. Isotonic Regression on validation probabilities
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(val_probs, y_val)
        te_probs_iso = iso.predict(te_probs_raw)

        ece_iso = compute_ece(te_probs_iso, y_te)
        brier_iso = float(brier_score_loss(y_te, te_probs_iso))
        auc_iso = float(roc_auc_score(y_te, te_probs_iso))

        raw_records.append({
            "seed": s,
            "ece_uncalibrated": ece_raw,
            "ece_platt": ece_platt,
            "ece_isotonic": ece_iso,
            "brier_uncalibrated": brier_raw,
            "brier_platt": brier_platt,
            "brier_isotonic": brier_iso,
            "auc_uncalibrated": auc_raw,
            "auc_platt": auc_platt,
            "auc_isotonic": auc_iso
        })

    df_raw = pd.DataFrame(raw_records)
    csv_raw = os.path.join(OUT_DIR, "phase2e_calibration_20seeds.csv")
    df_raw.to_csv(csv_raw, index=False)
    print(f"Saved raw 20-seed calibration results to {csv_raw}\n")

    # Paired comparisons
    comparisons = [
        ("Isotonic vs Uncalibrated", "ece_isotonic", "ece_uncalibrated", "brier_isotonic", "brier_uncalibrated"),
        ("Platt vs Uncalibrated", "ece_platt", "ece_uncalibrated", "brier_platt", "brier_uncalibrated"),
        ("Isotonic vs Platt", "ece_isotonic", "ece_platt", "brier_isotonic", "brier_platt"),
    ]

    summary_records = []
    t_ece_pvals, wilc_ece_pvals = [], []
    t_brier_pvals, wilc_brier_pvals = [], []

    for name, ece_col_a, ece_col_b, brier_col_a, brier_col_b in comparisons:
        diff_ece = df_raw[ece_col_a].values - df_raw[ece_col_b].values
        diff_brier = df_raw[brier_col_a].values - df_raw[brier_col_b].values

        m_ece, h_ece, _ = t_ci(diff_ece)
        m_brier, h_brier, _ = t_ci(diff_brier)

        t_ece = stats.ttest_rel(df_raw[ece_col_a], df_raw[ece_col_b]).pvalue
        w_ece = stats.wilcoxon(df_raw[ece_col_a], df_raw[ece_col_b]).pvalue

        t_brier = stats.ttest_rel(df_raw[brier_col_a], df_raw[brier_col_b]).pvalue
        w_brier = stats.wilcoxon(df_raw[brier_col_a], df_raw[brier_col_b]).pvalue

        t_ece_pvals.append(t_ece)
        wilc_ece_pvals.append(w_ece)
        t_brier_pvals.append(t_brier)
        wilc_brier_pvals.append(w_brier)

        summary_records.append({
            "comparison": name,
            "mean_paired_diff_ece": m_ece,
            "ci95_paired_diff_ece": h_ece,
            "ttest_ece_p": t_ece,
            "wilcoxon_ece_p": w_ece,
            "mean_paired_diff_brier": m_brier,
            "ci95_paired_diff_brier": h_brier,
            "ttest_brier_p": t_brier,
            "wilcoxon_brier_p": w_brier
        })

    # Apply Holm correction across comparisons
    holm_w_ece = holm_bonferroni(wilc_ece_pvals)
    holm_w_brier = holm_bonferroni(wilc_brier_pvals)

    for i in range(len(summary_records)):
        summary_records[i]["holm_wilcoxon_ece_p"] = holm_w_ece[i]
        summary_records[i]["holm_wilcoxon_brier_p"] = holm_w_brier[i]
        sig_ece = holm_w_ece[i] < 0.05
        sig_brier = holm_w_brier[i] < 0.05
        summary_records[i]["ece_status"] = "Statistically Significant Reduction" if (sig_ece and summary_records[i]["mean_paired_diff_ece"] < 0) else "Suggestive (p >= 0.05)"
        summary_records[i]["brier_status"] = "Statistically Significant Reduction" if (sig_brier and summary_records[i]["mean_paired_diff_brier"] < 0) else "Suggestive (p >= 0.05)"

    df_sum = pd.DataFrame(summary_records)
    csv_sum = os.path.join(OUT_DIR, "phase2e_calibration_summary.csv")
    df_sum.to_csv(csv_sum, index=False)
    print(f"Saved calibration summary results to {csv_sum}\n")

    print(df_sum[["comparison", "mean_paired_diff_ece", "ci95_paired_diff_ece", "holm_wilcoxon_ece_p", "ece_status", "mean_paired_diff_brier", "holm_wilcoxon_brier_p", "brier_status"]].to_string(index=False))


if __name__ == "__main__":
    run_calibration_evaluation()
