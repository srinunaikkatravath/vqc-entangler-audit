"""
Phase 4D Step 2: Greedy vs. Matched-Compute Random Search Analysis.

Computes:
1. Paired t-test, Wilcoxon signed-rank test, mean difference, paired SD (s_d),
   and 95% CI of difference between Greedy Forward and Matched-Compute Random Search
   across 10 paired seeds, for each dataset and each budget k in {2..7}.
2. Generating pair recovery analysis on Synthetic Interaction at k=2 and k=4:
   - Evaluates whether selected mask contains (0,1) and (2,3) [CNOTs (0 or 4) and (2 or 6)]
   - Precision, Recall, Exact Match across 10 paired seeds.

Outputs:
- results/phase4d_greedy_vs_random_paired.csv
- results/phase4d_pair_recovery.csv
- results/table16_4_greedy_vs_random.md
- results/table16_5_pair_recovery.md
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.abspath("."))
from src.vqc_audit.fast_simulator import int_to_mask

SEEDS_10 = [42, 123, 999, 101, 777, 12, 34, 56, 78, 90]
DATASETS = ["synthetic_interaction", "ionosphere", "phoneme"]
BUDGETS = [2, 3, 4, 5, 6, 7]


def compute_paired_stats(s_greedy, s_random):
    diffs = np.array(s_greedy) - np.array(s_random)
    n = len(diffs)
    mean_d = float(np.mean(diffs))
    sd_d = float(np.std(diffs, ddof=1)) if n > 1 else 0.0
    se_d = sd_d / np.sqrt(n) if n > 1 else 0.0
    t_stat, t_pval = stats.ttest_rel(s_greedy, s_random)
    
    # Wilcoxon signed rank
    try:
        # Check if all diffs are identical
        if np.all(diffs == 0):
            w_pval = 1.0
        else:
            w_res = stats.wilcoxon(diffs, zero_method="pratt")
            w_pval = float(w_res.pvalue)
    except Exception:
        w_pval = 1.0

    t_crit = stats.t.ppf(0.975, df=n - 1) if n > 1 else 0.0
    ci95_low = mean_d - t_crit * se_d
    ci95_high = mean_d + t_crit * se_d
    ci95_half = t_crit * se_d

    return {
        "n": n,
        "mean_diff": mean_d,
        "sd_diff": sd_d,
        "se_diff": se_d,
        "ci95_low": ci95_low,
        "ci95_high": ci95_high,
        "ci95_half": ci95_half,
        "t_stat": float(t_stat),
        "t_pval": float(t_pval),
        "w_pval": float(w_pval),
    }


def analyze_greedy_vs_random():
    df_greedy = pd.read_csv("results/phase4b_greedy_crx.csv")
    df_matched = pd.read_csv("results/phase4c_matched_search.csv")

    df_greedy = df_greedy[(df_greedy["seed"].isin(SEEDS_10)) & (df_greedy["method"] == "greedy_forward")]
    df_matched = df_matched[(df_matched["seed"].isin(SEEDS_10)) & (df_matched["method"] == "matched_random_cv")]

    records = []
    for ds in DATASETS:
        for k in BUDGETS:
            sub_g = df_greedy[(df_greedy["dataset"] == ds) & (df_greedy["budget"] == k)]
            sub_m = df_matched[(df_matched["dataset"] == ds) & (df_matched["budget"] == k)]

            merged = pd.merge(sub_g, sub_m, on="seed", suffixes=("_greedy", "_random"))
            if len(merged) < 10:
                print(f"Warning: {ds} k={k} has only {len(merged)} paired seeds")

            st = compute_paired_stats(merged["test_auc_greedy"], merged["test_auc_random"])
            mean_g = float(merged["test_auc_greedy"].mean())
            std_g = float(merged["test_auc_greedy"].std(ddof=1))
            mean_r = float(merged["test_auc_random"].mean())
            std_r = float(merged["test_auc_random"].std(ddof=1))

            records.append({
                "dataset": ds,
                "budget": k,
                "n_seeds": len(merged),
                "greedy_mean": round(mean_g, 4),
                "greedy_std": round(std_g, 4),
                "random_mean": round(mean_r, 4),
                "random_std": round(std_r, 4),
                "mean_diff": round(st["mean_diff"], 4),
                "sd_diff": round(st["sd_diff"], 4),
                "ci95_half": round(st["ci95_half"], 4),
                "ci95_low": round(st["ci95_low"], 4),
                "ci95_high": round(st["ci95_high"], 4),
                "paired_t_p": round(st["t_pval"], 4),
                "wilcoxon_p": round(st["w_pval"], 4),
            })

    df_out = pd.DataFrame(records)
    df_out.to_csv("results/phase4d_greedy_vs_random_paired.csv", index=False)
    print("Saved results/phase4d_greedy_vs_random_paired.csv")

    # -------------------------------------------------------------------------
    # 2. Pair Recovery on Synthetic Interaction
    # -------------------------------------------------------------------------
    # Target pairs: (0,1) and (2,3)
    # In ring CNOT indexing:
    # Layer 0: cnot 0 is (0,1), cnot 1 is (1,2), cnot 2 is (2,3), cnot 3 is (3,0)
    # Layer 1: cnot 4 is (0,1), cnot 5 is (1,2), cnot 6 is (2,3), cnot 7 is (3,0)
    # A circuit covers pair (0,1) if cnot 0 or cnot 4 is 1.
    # A circuit covers pair (2,3) if cnot 2 or cnot 6 is 1.
    # Spurious pairs: (1,2) [cnot 1 or 5] and (3,0) [cnot 3 or 7].

    def evaluate_mask_recovery(mask_int):
        m = int_to_mask(mask_int)
        c01 = (m[0] == 1) or (m[4] == 1)
        c23 = (m[2] == 1) or (m[6] == 1)
        c12 = (m[1] == 1) or (m[5] == 1)
        c30 = (m[3] == 1) or (m[7] == 1)

        # Unique pair edges present
        pairs_present = set()
        if c01: pairs_present.add("0-1")
        if c23: pairs_present.add("2-3")
        if c12: pairs_present.add("1-2")
        if c30: pairs_present.add("3-0")

        true_pairs = {"0-1", "2-3"}
        tp = len(pairs_present.intersection(true_pairs))
        fp = len(pairs_present - true_pairs)
        fn = len(true_pairs - pairs_present)

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / len(true_pairs)
        exact = 1.0 if pairs_present == true_pairs else 0.0
        return prec, rec, exact, tp, fp, fn

    rec_list = []
    for method_name, df_src in [("Greedy Forward", df_greedy), ("Matched Random Search", df_matched)]:
        sub_synth = df_src[(df_src["dataset"] == "synthetic_interaction") & (df_src["budget"].isin([2, 4]))]
        for k in [2, 4]:
            sub_k = sub_synth[sub_synth["budget"] == k]
            precs, recs, exacts = [], [], []
            for _, row in sub_k.iterrows():
                p, r, e, _, _, _ = evaluate_mask_recovery(int(row["mask_int"]))
                precs.append(p)
                recs.append(r)
                exacts.append(e)

            rec_list.append({
                "method": method_name,
                "budget_k": k,
                "precision_mean": round(float(np.mean(precs)), 4),
                "precision_std": round(float(np.std(precs, ddof=1)), 4),
                "recall_mean": round(float(np.mean(recs)), 4),
                "recall_std": round(float(np.std(recs, ddof=1)), 4),
                "exact_match_rate": round(float(np.mean(exacts)), 4),
            })

    df_rec = pd.DataFrame(rec_list)
    df_rec.to_csv("results/phase4d_pair_recovery.csv", index=False)
    print("Saved results/phase4d_pair_recovery.csv")
    print(df_rec.to_string())


if __name__ == "__main__":
    analyze_greedy_vs_random()
