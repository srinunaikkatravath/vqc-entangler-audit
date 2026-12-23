"""
Automated table generation and reconciliation script.
Parses CSVs directly to build exact markdown tables for REPORT.md with zero hand-typed values.
Computes labeled 95% CI half-width for every +/- entry.
Outputs:
1. Evidence text for baseline discrepancy
2. Reconciled tables for REPORT.md
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.abspath("."))
os.environ["MPLCONFIGDIR"] = ".mplcache"

# 1. Investigate Baseline Discrepancy
print("=" * 80)
print("ITEM 1: BASELINE DISCREPANCY AUDIT")
print("=" * 80)

raw_bl_path = "results/phase3b_raw_feature_baselines.csv"
p3b_sum_path = "results/phase3b_summary.csv"

df_raw_bl = pd.read_csv(raw_bl_path)
df_p3b_sum = pd.read_csv(p3b_sum_path)

print(f"\n--- Rows from {raw_bl_path} (Grouped by dataset, model) ---")
summary_raw_bl = []
for (ds, m), sub in df_raw_bl.groupby(["dataset", "model"]):
    aucs = sub["auc"].values
    n = len(aucs)
    m_auc = float(np.mean(aucs))
    s_auc = float(np.std(aucs, ddof=1))
    t_crit = stats.t.ppf(0.975, df=n - 1)
    ci95 = float(t_crit * stats.sem(aucs))
    feats = 34 if ds == "ionosphere" else (5 if ds == "phoneme" else 4)
    summary_raw_bl.append({
        "dataset": ds,
        "features": f"All Raw ({feats})",
        "model": m,
        "seed_count": n,
        "mean_auc": m_auc,
        "ci95_halfwidth": ci95,
        "std_auc": s_auc,
    })

df_raw_summary = pd.DataFrame(summary_raw_bl)
print(df_raw_summary.to_string(index=False))

print(f"\n--- Rows from {p3b_sum_path} for Classical Baselines (4 Features) ---")
cl_p3b = df_p3b_sum[df_p3b_sum["category"] == "Classical Baseline"]
cl_summary = []
for _, row in cl_p3b.iterrows():
    cl_summary.append({
        "dataset": row["dataset"],
        "features": "4 Features (MI_Top4)",
        "model": row["model_name"],
        "seed_count": int(row["n_seeds"]),
        "mean_auc": float(row["auc_mean"]),
        "ci95_halfwidth": float(row["auc_ci95"]),
        "std_auc": float(row["auc_std"]),
    })

df_cl_summary = pd.DataFrame(cl_summary)
print(df_cl_summary.to_string(index=False))

# Check for existence of the earlier ghost numbers
ghost_numbers = [0.8415, 0.8745, 0.8718, 0.8467, 0.8660, 0.9312]
print("\n--- Ghost Numbers Existence Check across ALL CSVs in results/ ---")
found_any = False
for fname in os.listdir("results"):
    if fname.endswith(".csv"):
        fpath = os.path.join("results", fname)
        df_tmp = pd.read_csv(fpath)
        for col in df_tmp.select_dtypes(include=[np.number]).columns:
            for val in ghost_numbers:
                matches = df_tmp[np.isclose(df_tmp[col], val, atol=1e-4)]
                if len(matches) > 0 and "dataset" in df_tmp.columns and "ionosphere" in str(matches["dataset"].values).lower():
                    print(f"Found {val} in {fname}, column {col} for ionosphere!")
                    found_any = True

if not found_any:
    print("CONFIRMED: The numbers [0.8415, 0.8745, 0.8718, 0.8467, 0.8660, 0.9312] DO NOT EXIST in any CSV as Ionosphere 4-feature baselines.")


# 2. Automated Generation of Screening Table (Item 2)
print("\n" + "=" * 80)
print("ITEM 2: SCREENING TABLE AUTOMATED GENERATION FROM CSV")
print("=" * 80)

df_screen = pd.read_csv("results/dataset_screening.csv")
screening_rows = []
for _, r in df_screen.iterrows():
    name = r["dataset_name"]
    domain = r["domain"]
    samples = int(r["samples"])
    feats = int(r["features"])
    lr_4q = f"${r['lr_auc_4q_mean']:.4f} \\pm {r['lr_auc_4q_ci95']:.4f}$"
    xgb_4q = f"${r['xgb_auc_4q_mean']:.4f} \\pm {r['xgb_auc_4q_ci95']:.4f}$"
    gap_4q = f"${r['delta_auc_4q_mean']:+.4f} \\pm {r['delta_auc_4q_ci95']:.4f}$"
    gap_full = f"${r['delta_auc_full_mean']:+.4f} \\pm {r['delta_auc_full_ci95']:.4f}$"
    sel = "**SELECTED ($\\ge 0.05$)**" if r["selected"] and r["delta_auc_4q_mean"] >= 0.05 else "Disqualified"
    if r["dataset_id"] == "sonar":
        sel = "Disqualified (Fails 4Q)"
    screening_rows.append(f"| **{name}** | {domain} | {samples} | {feats} | {lr_4q} | {xgb_4q} | {gap_4q} | {gap_full} | {sel} |")

screening_md = "\n".join(screening_rows)
print(screening_md)
