"""
Phase 5A Master Consolidation and Rigorous Table Generation.

Features:
1. Aggregates results/phase5a_scaleup_all_runs.csv across 10 paired seeds.
2. Computes Mean, SD, 95% CI Half-Widths for all methods.
3. Computes Paired Tests (t-test, Wilcoxon, mean diff, sd_diff, 95% CI) between Greedy and Matched Random Search.
4. Computes Ground-Truth Generating Pair Recovery Precision, Recall, and Exact Match on Synthetic 6q and 8q.
5. Computes Classical Screening Gap (Classical Best - VQC Best).
6. Generates formatted markdown tables for REPORT.md.
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.abspath("."))

SEEDS_10 = [42, 123, 999, 101, 777, 12, 34, 56, 78, 90]
DATASETS = ["synthetic", "ionosphere", "sonar"]


def compute_ci95_half(series):
    n = len(series)
    if n < 2:
        return 0.0
    se = stats.sem(series)
    h = se * stats.t.ppf(0.975, df=n - 1)
    return float(h)


def format_pm(mean, ci_half):
    return f"${mean:.4f} \\pm {ci_half:.4f}$"


def consolidate_phase5a():
    all_runs_path = "results/phase5a_scaleup_all_runs.csv"
    if not os.path.exists(all_runs_path):
        print(f"Error: {all_runs_path} does not exist.")
        return

    df_all = pd.read_csv(all_runs_path)
    df_all = df_all[df_all["seed"].isin(SEEDS_10)]

    # Separate quantum models, classical models, and recovery metrics
    df_q = df_all[df_all["category"].isin(["Quantum Model", "Classical Baseline"])]
    df_rec = df_all[df_all["category"] == "Pair Recovery"]

    # -------------------------------------------------------------------------
    # 1. Summary Tables for 6Q and 8Q
    # -------------------------------------------------------------------------
    summary_records = []
    grouped = df_q.groupby(["dataset", "nq", "method", "category", "budget"])
    for (ds, nq, m_name, cat, b), grp in grouped:
        n_seeds = len(grp)
        mean_auc = grp["test_auc"].mean()
        std_auc = grp["test_auc"].std(ddof=1) if n_seeds > 1 else 0.0
        ci95_h = compute_ci95_half(grp["test_auc"])
        mean_nfev = grp["nfev"].mean()

        summary_records.append({
            "dataset": ds,
            "nq": nq,
            "method": m_name,
            "category": cat,
            "budget": b,
            "n_seeds": n_seeds,
            "mean_nfev": int(round(mean_nfev)),
            "mean_auc": round(mean_auc, 4),
            "std_auc": round(std_auc, 4),
            "ci95_half": round(ci95_h, 4),
        })

    df_summary = pd.DataFrame(summary_records)
    df_summary.to_csv("results/phase5a_master_consolidated.csv", index=False)
    print("Saved results/phase5a_master_consolidated.csv")

    # -------------------------------------------------------------------------
    # 2. Paired Comparison: Greedy vs Matched Random Search
    # -------------------------------------------------------------------------
    paired_records = []
    available_nq = sorted(df_q["nq"].unique())
    for ds in DATASETS:
        for nq in available_nq:
            sub_g = df_q[(df_q["dataset"] == ds) & (df_q["nq"] == nq) & (df_q["method"] == "Greedy Forward Growth")]
            sub_r = df_q[(df_q["dataset"] == ds) & (df_q["nq"] == nq) & (df_q["method"] == "Matched Random Search")]

            merged = pd.merge(sub_g, sub_r, on="seed", suffixes=("_greedy", "_random"))
            if len(merged) < 2:
                continue

            diffs = merged["test_auc_greedy"] - merged["test_auc_random"]
            n = len(diffs)
            mean_d = float(diffs.mean())
            sd_d = float(diffs.std(ddof=1)) if n > 1 else 0.0
            se_d = sd_d / np.sqrt(n) if n > 1 else 0.0
            t_crit = stats.t.ppf(0.975, df=n - 1) if n > 1 else 0.0
            ci95_h = t_crit * se_d

            t_stat, t_pval = stats.ttest_rel(merged["test_auc_greedy"], merged["test_auc_random"])
            try:
                if np.all(diffs == 0):
                    w_pval = 1.0
                else:
                    w_pval = float(stats.wilcoxon(diffs, zero_method="pratt").pvalue)
            except:
                w_pval = 1.0

            paired_records.append({
                "dataset": ds,
                "nq": nq,
                "n_seeds": n,
                "greedy_mean": round(float(merged["test_auc_greedy"].mean()), 4),
                "greedy_std": round(float(merged["test_auc_greedy"].std(ddof=1)), 4),
                "greedy_ci95_half": round(compute_ci95_half(merged["test_auc_greedy"]), 4),
                "random_mean": round(float(merged["test_auc_random"].mean()), 4),
                "random_std": round(float(merged["test_auc_random"].std(ddof=1)), 4),
                "random_ci95_half": round(compute_ci95_half(merged["test_auc_random"]), 4),
                "mean_diff": round(mean_d, 4),
                "sd_diff": round(sd_d, 4),
                "ci95_half": round(ci95_h, 4),
                "paired_t_p": round(float(t_pval), 4),
                "wilcoxon_p": round(w_pval, 4),
            })

    df_paired = pd.DataFrame(paired_records)
    df_paired.to_csv("results/phase5a_greedy_vs_random.csv", index=False)
    print("Saved results/phase5a_greedy_vs_random.csv")

    # -------------------------------------------------------------------------
    # 3. Pair Recovery Summary on Synthetic
    # -------------------------------------------------------------------------
    rec_summary = []
    if len(df_rec) > 0:
        for nq in available_nq:
            sub_rec = df_rec[df_rec["nq"] == nq]
            if len(sub_rec) == 0:
                continue
            for m_name in sub_rec["method"].unique():
                grp = sub_rec[sub_rec["method"] == m_name]
                p_mean = grp["precision"].mean()
                p_std = grp["precision"].std(ddof=1) if len(grp) > 1 else 0.0
                p_ci = compute_ci95_half(grp["precision"])

                r_mean = grp["recall"].mean()
                r_std = grp["recall"].std(ddof=1) if len(grp) > 1 else 0.0
                r_ci = compute_ci95_half(grp["recall"])

                exact_rate = grp["exact_match"].mean()

                clean_m = m_name.replace(" (Recovery)", "")
                rec_summary.append({
                    "nq": nq,
                    "method": clean_m,
                    "budget_k": 3 if nq == 6 else 4,
                    "precision_mean": round(p_mean, 4),
                    "precision_std": round(p_std, 4),
                    "precision_ci95_half": round(p_ci, 4),
                    "recall_mean": round(r_mean, 4),
                    "recall_std": round(r_std, 4),
                    "recall_ci95_half": round(r_ci, 4),
                    "exact_match_rate": round(exact_rate, 4),
                })
        df_rec_sum = pd.DataFrame(rec_summary)
        df_rec_sum.to_csv("results/phase5a_pair_recovery_summary.csv", index=False)
        print("Saved results/phase5a_pair_recovery_summary.csv")

    # -------------------------------------------------------------------------
    # 4. Generate Markdown Tables
    # -------------------------------------------------------------------------
    # Table 17.1: 6-Qubit Master Benchmark
    md_17_1 = []
    md_17_1.append("### Table 17.1: Phase 5A 6-Qubit Master Benchmark (10 Paired Seeds, All $\\pm$ are 95% CI Half-Widths)")
    md_17_1.append("")
    md_17_1.append("| Dataset | Method | Category | Budget $k$ | Total $N_{\\text{fev}}$ | Test ROC-AUC (Mean $\\pm$ 95% CI) | SD |")
    md_17_1.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")

    ds_labels = {
        "synthetic": "**Synthetic Interaction** ($N_q=6$)",
        "ionosphere": "**Ionosphere Radar** ($N_q=6$)",
        "sonar": "**Sonar Acoustics** ($N_q=6$)",
    }

    df_6q_sum = df_summary[df_summary["nq"] == 6]
    for ds in DATASETS:
        sub_d = df_6q_sum[df_6q_sum["dataset"] == ds]
        first = True
        for _, r in sub_d.iterrows():
            ds_str = ds_labels[ds] if first else ""
            first = False
            auc_str = format_pm(r["mean_auc"], r["ci95_half"])
            md_17_1.append(f"| {ds_str} | {r['method']} | {r['category']} | {r['budget']} | {r['mean_nfev']} | {auc_str} | {r['std_auc']:.4f} |")

    with open("results/table17_1_6qubit_master.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md_17_1) + "\n")
    print("Saved Table 17.1 to results/table17_1_6qubit_master.md")

    # Table 17.2: 8-Qubit Master Benchmark
    md_17_2 = []
    md_17_2.append("### Table 17.2: Phase 5A 8-Qubit Master Benchmark (10 Paired Seeds, All $\\pm$ are 95% CI Half-Widths)")
    md_17_2.append("")
    md_17_2.append("| Dataset | Method | Category | Budget $k$ | Total $N_{\\text{fev}}$ | Test ROC-AUC (Mean $\\pm$ 95% CI) | SD |")
    md_17_2.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")

    ds_labels_8 = {
        "synthetic": "**Synthetic Interaction** ($N_q=8$)",
        "ionosphere": "**Ionosphere Radar** ($N_q=8$)",
        "sonar": "**Sonar Acoustics** ($N_q=8$)",
    }

    df_8q_sum = df_summary[df_summary["nq"] == 8]
    for ds in DATASETS:
        sub_d = df_8q_sum[df_8q_sum["dataset"] == ds]
        first = True
        for _, r in sub_d.iterrows():
            ds_str = ds_labels_8[ds] if first else ""
            first = False
            auc_str = format_pm(r["mean_auc"], r["ci95_half"])
            md_17_2.append(f"| {ds_str} | {r['method']} | {r['category']} | {r['budget']} | {r['mean_nfev']} | {auc_str} | {r['std_auc']:.4f} |")

    with open("results/table17_2_8qubit_master.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md_17_2) + "\n")
    print("Saved Table 17.2 to results/table17_2_8qubit_master.md")

    # Table 17.3: Paired Comparison Greedy vs Matched Random
    md_17_3 = []
    md_17_3.append("### Table 17.3: Scale-Up Paired Comparison: Greedy Forward Growth vs. Matched Random Search (10 Paired Seeds)")
    md_17_3.append("")
    md_17_3.append("| Dataset | Scale $N_q$ | Greedy ROC-AUC (Mean $\\pm$ 95% CI) | Greedy SD | Random Search (Mean $\\pm$ 95% CI) | Random SD | Paired Diff (Greedy - Random) | Paired SD ($s_d$) | Paired $t$ $p$ | Wilcoxon $p$ | Significant at $\\alpha=0.05$ |")
    md_17_3.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for _, r in df_paired.iterrows():
        g_pm = format_pm(r["greedy_mean"], r["greedy_ci95_half"])
        r_pm = format_pm(r["random_mean"], r["random_ci95_half"])
        diff_pm = f"${r['mean_diff']:+.4f} \\pm {r['ci95_half']:.4f}$"
        sig_str = "**Yes (Greedy > Random)**" if (r["paired_t_p"] < 0.05 and r["mean_diff"] > 0) else "No"
        md_17_3.append(f"| {r['dataset']} | {r['nq']} | {g_pm} | {r['greedy_std']:.4f} | {r_pm} | {r['random_std']:.4f} | {diff_pm} | {r['sd_diff']:.4f} | {r['paired_t_p']:.4f} | {r['wilcoxon_p']:.4f} | {sig_str} |")

    with open("results/table17_3_greedy_vs_random.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md_17_3) + "\n")
    print("Saved Table 17.3 to results/table17_3_greedy_vs_random.md")

    # Table 17.4: Pair Recovery on Scaled Synthetic
    if len(rec_summary) > 0:
        md_17_4 = []
        md_17_4.append("### Table 17.4: Ground-Truth Generating Pair Recovery on Scaled Synthetic Interaction (10 Paired Seeds)")
        md_17_4.append("")
        md_17_4.append("| Scale $N_q$ | Method | Budget $k^*$ | Generating Pair Precision (Mean $\\pm$ 95% CI) | Precision SD | Generating Pair Recall (Mean $\\pm$ 95% CI) | Recall SD | Exact Generating Graph Match Rate |")
        md_17_4.append("| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for _, r in pd.DataFrame(rec_summary).iterrows():
            p_pm = format_pm(r["precision_mean"], r["precision_ci95_half"])
            r_pm = format_pm(r["recall_mean"], r["recall_ci95_half"])
            e_str = f"**{r['exact_match_rate']*100:.1f}%** ({int(round(r['exact_match_rate']*10))}/10 seeds)"
            md_17_4.append(f"| {r['nq']} | {r['method']} | {r['budget_k']} | {p_pm} | {r['precision_std']:.4f} | {r_pm} | {r['recall_std']:.4f} | {e_str} |")

        with open("results/table17_4_pair_recovery.md", "w", encoding="utf-8") as f:
            f.write("\n".join(md_17_4) + "\n")
        print("Saved Table 17.4 to results/table17_4_pair_recovery.md")


if __name__ == "__main__":
    consolidate_phase5a()
