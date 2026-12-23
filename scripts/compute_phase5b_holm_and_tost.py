"""
Phase 5B: Holm-Bonferroni Correction & TOST Equivalence Recomputation.

1. Pre-specified Confirmatory Family for Table 16.4 (4 Qubits):
   - Datasets: Synthetic Bilinear Interaction + Ionosphere Radar
   - Comparison: Greedy Forward Growth vs Matched-Compute Random Search
   - Budgets: k in {2, 3, 4, 5, 6, 7}
   - Family size: m = 12 tests.
   - Applies Holm step-down adjustment: p_(i)^adj = min(1, max_{j<=i} (m - j + 1) p_(j)).
   - Phoneme is labeled strictly exploratory (unadjusted / separate exploratory family).

2. Pre-specified Confirmatory Family for Table 17.3 (6 Qubits):
   - Datasets: Synthetic + Ionosphere (nq=6, k=3)
   - Family size: m = 2 tests.
   - Sonar is labeled strictly exploratory.

3. True Two-Sided TOST for LOGO-500 vs Linear-500:
   - Evaluates on Synthetic, Ionosphere, Phoneme (k=4, 500 evals, n=10 paired seeds).
   - Equivalence margin: Delta = +-0.02.
   - Reports paired mean diff, s_d, SE_d, t1, p_lower, t2, p_upper, p_TOST = max(p_lower, p_upper).
   - Equivalence is confirmed ONLY if p_TOST < 0.05.
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy import stats

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)


def holm_adjust(p_values):
    """
    Computes Holm-Bonferroni step-down adjusted p-values.
    p_adj_(i) = min(1, max_{j <= i} (m - j + 1) * p_(j))
    """
    p_vals = np.asarray(p_values, dtype=float)
    m = len(p_vals)
    order = np.argsort(p_vals)
    sorted_p = p_vals[order]
    
    adj_sorted = np.zeros(m)
    current_max = 0.0
    for i in range(m):
        rank = i + 1
        adj = (m - rank + 1) * sorted_p[i]
        current_max = max(current_max, adj)
        adj_sorted[i] = min(1.0, current_max)
        
    adj_p = np.zeros(m)
    adj_p[order] = adj_sorted
    return adj_p


def compute_table16_4_holm():
    in_csv = os.path.join(RESULTS_DIR, "phase4d_greedy_vs_random_paired.csv")
    df = pd.read_csv(in_csv)

    # Pre-specified confirmatory family: Synthetic + Ionosphere
    conf_mask = df["dataset"].isin(["synthetic_interaction", "ionosphere"])
    df_conf = df[conf_mask].copy()
    
    # Sort for inspection
    df_conf["t_p_adj_holm"] = holm_adjust(df_conf["paired_t_p"].values)
    df_conf["w_p_adj_holm"] = holm_adjust(df_conf["wilcoxon_p"].values)
    df_conf["significant_holm_05"] = df_conf["t_p_adj_holm"] < 0.05

    # Exploratory: Phoneme
    df_expl = df[~conf_mask].copy()
    df_expl["t_p_adj_holm"] = np.nan
    df_expl["w_p_adj_holm"] = np.nan
    df_expl["significant_holm_05"] = np.nan

    df_out = pd.concat([df_conf, df_expl], ignore_index=True)
    out_csv = os.path.join(RESULTS_DIR, "phase5b_table16_4_holm.csv")
    df_out.to_csv(out_csv, index=False)
    print(f"Saved Table 16.4 Holm-adjusted results to {out_csv}")
    return df_out


def compute_table17_3_holm():
    in_csv = os.path.join(RESULTS_DIR, "phase5a_greedy_vs_random.csv")
    df = pd.read_csv(in_csv)
    df_6q = df[df["nq"] == 6].copy()

    # Pre-specified confirmatory family: Synthetic + Ionosphere
    conf_mask = df_6q["dataset"].isin(["synthetic", "ionosphere"])
    df_conf = df_6q[conf_mask].copy()

    df_conf["t_p_adj_holm"] = holm_adjust(df_conf["paired_t_p"].values)
    df_conf["w_p_adj_holm"] = holm_adjust(df_conf["wilcoxon_p"].values)
    df_conf["significant_holm_05"] = df_conf["t_p_adj_holm"] < 0.05

    # Exploratory: Sonar
    df_expl = df_6q[~conf_mask].copy()
    df_expl["t_p_adj_holm"] = np.nan
    df_expl["w_p_adj_holm"] = np.nan
    df_expl["significant_holm_05"] = np.nan

    df_out = pd.concat([df_conf, df_expl], ignore_index=True)
    out_csv = os.path.join(RESULTS_DIR, "phase5b_table17_3_holm.csv")
    df_out.to_csv(out_csv, index=False)
    print(f"Saved Table 17.3 Holm-adjusted results to {out_csv}")
    return df_out


def compute_tost_recomputation():
    in_csv = os.path.join(RESULTS_DIR, "phase4c_master_all_runs.csv")
    df = pd.read_csv(in_csv)

    tost_records = []
    delta = 0.02

    datasets = ["synthetic_interaction", "ionosphere", "phoneme"]
    for ds in datasets:
        sub = df[df["dataset"] == ds]
        lin_rows = sub[(sub["method_name"].str.contains("Linear Chain")) & (sub["budget"] == 4)].sort_values("seed")
        
        for m_name in ["LOGO (Proto A)", "LOGO (Proto B)"]:
            logo_rows = sub[(sub["method_name"] == m_name) & (sub["budget"] == 4)].sort_values("seed")
            merged = pd.merge(logo_rows, lin_rows, on="seed", suffixes=("_logo", "_lin"))
            if len(merged) == 10:
                d = merged["test_auc_logo"].values - merged["test_auc_lin"].values
                d_bar = float(np.mean(d))
                s_d = float(np.std(d, ddof=1))
                se_d = s_d / np.sqrt(10)
                
                # Paired t-test
                t_paired = d_bar / se_d
                p_paired = float(2 * (1 - stats.t.cdf(abs(t_paired), df=9)))
                
                # Two One-Sided Tests (TOST):
                # Test 1 (Lower bound): H01: d <= -delta vs H11: d > -delta
                t1 = (d_bar - (-delta)) / se_d
                p_lower = float(1 - stats.t.cdf(t1, df=9))
                
                # Test 2 (Upper bound): H02: d >= +delta vs H12: d < +delta
                t2 = (d_bar - delta) / se_d
                p_upper = float(stats.t.cdf(t2, df=9))
                
                # Overall TOST p-value
                p_tost = max(p_lower, p_upper)
                equiv_passed = (p_tost < 0.05)
                
                # 90% and 95% Confidence Intervals
                ci90_half = float(stats.t.ppf(0.95, df=9) * se_d)
                ci95_half = float(stats.t.ppf(0.975, df=9) * se_d)

                tost_records.append({
                    "dataset": ds,
                    "method": m_name,
                    "comparator": "Linear Chain (500 Evals)",
                    "budget_k": 4,
                    "n_seeds": 10,
                    "mean_diff": d_bar,
                    "paired_sd": s_d,
                    "se_diff": se_d,
                    "ci95_half": ci95_half,
                    "ci90_lower": d_bar - ci90_half,
                    "ci90_upper": d_bar + ci90_half,
                    "t_paired": t_paired,
                    "p_paired": p_paired,
                    "margin_delta": delta,
                    "t1_lower": t1,
                    "p_lower": p_lower,
                    "t2_upper": t2,
                    "p_upper": p_upper,
                    "p_tost": p_tost,
                    "conclusion": "Equivalence Confirmed" if equiv_passed else "Equivalence NOT Established (Inconclusive)"
                })

    df_tost = pd.DataFrame(tost_records)
    out_csv = os.path.join(RESULTS_DIR, "phase5b_tost_recomputation.csv")
    df_tost.to_csv(out_csv, index=False)
    print(f"Saved TOST recomputations to {out_csv}")
    return df_tost


if __name__ == "__main__":
    print("=" * 80)
    print("PHASE 5B: STATISTICAL ADJUSTMENTS AND EQUIVALENCE RECOMPUTATION")
    print("=" * 80)
    df_16_4 = compute_table16_4_holm()
    df_17_3 = compute_table17_3_holm()
    df_tost = compute_tost_recomputation()
    print("\n--- TOST SUMMARY ---")
    print(df_tost[["dataset", "method", "mean_diff", "paired_sd", "t1_lower", "p_lower", "t2_upper", "p_upper", "p_tost", "conclusion"]])
