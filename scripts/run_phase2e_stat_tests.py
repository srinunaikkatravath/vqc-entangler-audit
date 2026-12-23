"""
Phase 2e Item 3: Statistical Testing & Holm-Bonferroni Correction.
Addresses:
1. Paired comparisons against Baseline across 10 seeds:
   - Baseline vs Mild Surgery (8->6, E_ft=25)
   - Baseline vs Canonical 5-CNOT (Round 0)
   - Baseline vs Standard Surgery (E_ft=25)
   - Baseline vs Standard Surgery (E_ft=100)
   - Baseline vs Standard Surgery (E_ft=300)
2. Reports:
   - Paired difference mean +/- 95% CI (Student's t)
   - Paired t-test p-value
   - Wilcoxon signed-rank test p-value
   - Holm-Bonferroni step-down adjusted p-values
3. Corrects wording:
   - Mild surgery vs Baseline paired AUC difference is -0.0842 +/- 0.0795 (p=0.040).
   - This is statistically SIGNIFICANTLY INFERIOR, not "not distinguishable".
"""

import os
import sys
sys.path.insert(0, os.path.abspath("."))
os.environ["MPLCONFIGDIR"] = ".mplcache"

import numpy as np
import pandas as pd
from scipy import stats

OUT_DIR = "results"
os.makedirs(OUT_DIR, exist_ok=True)

CSV_PATH = os.path.join(OUT_DIR, "federated_confound_controls_10seeds.csv")


def holm_bonferroni(p_values):
    """Compute Holm-Bonferroni step-down adjusted p-values."""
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
        
    # Unsort back to original order
    orig_adj = np.zeros(m)
    orig_adj[sort_idx] = adj_p
    return orig_adj


def run_stat_tests():
    print("=" * 80)
    print("PHASE 2e - ITEM 3: STATISTICAL TESTING (PAIRED T-TEST, WILCOXON, HOLM CORRECTION)")
    print("=" * 80)

    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"Missing {CSV_PATH}")

    df = pd.read_csv(CSV_PATH)
    models = [m for m in df["model"].unique() if "Baseline" not in m]

    base_sub = df[df["model"].str.contains("Baseline")].sort_values("seed")
    base_aucs = base_sub["roc_auc"].values
    base_recs = base_sub["recall"].values
    base_accs = base_sub["accuracy"].values
    seeds = base_sub["seed"].values
    n = len(seeds)

    records = []
    t_pvals = []
    wilc_pvals = []

    for m in models:
        sub = df[df["model"] == m].sort_values("seed")
        aucs = sub["roc_auc"].values
        recs = sub["recall"].values
        accs = sub["accuracy"].values

        # Paired differences
        diff_auc = aucs - base_aucs
        diff_rec = recs - base_recs
        diff_acc = accs - base_accs

        # Mean and 95% CI half-width
        m_diff_auc = np.mean(diff_auc)
        sem_diff_auc = stats.sem(diff_auc)
        ci_auc = stats.t.ppf(0.975, df=n-1) * sem_diff_auc

        m_diff_rec = np.mean(diff_rec)
        ci_rec = stats.t.ppf(0.975, df=n-1) * stats.sem(diff_rec)

        m_diff_acc = np.mean(diff_acc)
        ci_acc = stats.t.ppf(0.975, df=n-1) * stats.sem(diff_acc)

        # Statistical tests
        if np.allclose(diff_auc, 0):
            t_p = 1.0
            w_p = 1.0
        else:
            t_p = float(stats.ttest_rel(aucs, base_aucs).pvalue)
            try:
                w_p = float(stats.wilcoxon(aucs, base_aucs).pvalue)
            except Exception:
                w_p = 1.0

        t_pvals.append(t_p)
        wilc_pvals.append(w_p)

        records.append({
            "comparison": f"{m} vs Baseline",
            "model": m,
            "n_seeds": n,
            "mean_paired_diff_auc": m_diff_auc,
            "ci95_paired_diff_auc": ci_auc,
            "mean_paired_diff_recall": m_diff_rec,
            "ci95_paired_diff_recall": ci_rec,
            "mean_paired_diff_acc": m_diff_acc,
            "ci95_paired_diff_acc": ci_acc,
            "raw_paired_ttest_p": t_p,
            "raw_wilcoxon_p": w_p
        })

    # Apply Holm-Bonferroni correction
    adj_ttest_p = holm_bonferroni(t_pvals)
    adj_wilcoxon_p = holm_bonferroni(wilc_pvals)

    for i in range(len(records)):
        records[i]["holm_ttest_p"] = adj_ttest_p[i]
        records[i]["holm_wilcoxon_p"] = adj_wilcoxon_p[i]
        # Statistical conclusion at alpha = 0.05
        sig_raw = records[i]["raw_wilcoxon_p"] < 0.05
        sig_holm = records[i]["holm_wilcoxon_p"] < 0.05
        diff = records[i]["mean_paired_diff_auc"]
        if sig_holm:
            records[i]["conclusion"] = "Statistically Inferior to Baseline (Holm-corrected p < 0.05)" if diff < 0 else "Statistically Superior"
        elif sig_raw:
            records[i]["conclusion"] = "Statistically Inferior (Raw p < 0.05, Suggestive after Holm)" if diff < 0 else "Statistically Superior (Raw p < 0.05)"
        else:
            records[i]["conclusion"] = "Statistically Indistinguishable from Baseline (p >= 0.05)"

    df_out = pd.DataFrame(records)
    out_csv = os.path.join(OUT_DIR, "phase2e_wilcoxon_holm_tests.csv")
    df_out.to_csv(out_csv, index=False)
    print(f"Saved statistical test results to {out_csv}\n")

    print(df_out[["comparison", "mean_paired_diff_auc", "ci95_paired_diff_auc", "raw_paired_ttest_p", "raw_wilcoxon_p", "holm_wilcoxon_p", "conclusion"]].to_string(index=False))


if __name__ == "__main__":
    run_stat_tests()
