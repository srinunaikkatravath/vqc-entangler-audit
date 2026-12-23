"""
Run multi-seed benchmark on Pima Diabetes (alpha=0.5, noise=5%) across 3 seeds
and report mean +/- std for all metrics.
"""
import os
import sys
sys.path.insert(0, os.path.abspath("."))
import numpy as np
import pandas as pd

os.environ["MPLCONFIGDIR"] = os.path.abspath(".matplotlib")
os.makedirs(".matplotlib", exist_ok=True)

from src.federated.pipeline import run_federated_benchmark

SEEDS = [42, 123, 999]
dfs = []

for s in SEEDS:
    print(f"\n{'#'*70}\nRunning Seed: {s}\n{'#'*70}")
    df_s = run_federated_benchmark(
        dataset_name="pima",
        alpha=0.5,
        noise_rate=0.05,
        K=5,
        rounds=6,
        local_epochs=50,
        finetune_epochs=25,
        random_state=s,
        output_dir="results/federated/seeds",
    )
    df_s["seed"] = s
    dfs.append(df_s)

all_seeds_df = pd.concat(dfs, ignore_index=True)
all_seeds_df.to_csv("results/federated/pima_multiseed_raw.csv", index=False)

# Aggregate mean and std per model
numeric_cols = [
    "accuracy", "precision", "recall", "Recall_Retention_%",
    "f1", "roc_auc", "TreeSHAP_rho", "Brier_Calib", "demographic_parity_gap"
]

summary_rows = []
for model_name, grp in all_seeds_df.groupby("Model", sort=False):
    row = {
        "Model": model_name,
        "CNOTs": int(grp["CNOTs"].iloc[0]),
    }
    for col in numeric_cols:
        mean_val = grp[col].mean()
        std_val = grp[col].std()
        row[col] = f"{mean_val:.4f} +/- {std_val:.4f}"
    summary_rows.append(row)

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv("results/federated/pima_multiseed_summary.csv", index=False)

print("\n" + "="*110)
print("MULTI-SEED STATISTICAL SUMMARY (3 SEEDS: 42, 123, 999) - PIMA DIABETES (alpha=0.5, noise=5%)")
print("="*110)
print(summary_df.to_string(index=False))
print("="*110)
