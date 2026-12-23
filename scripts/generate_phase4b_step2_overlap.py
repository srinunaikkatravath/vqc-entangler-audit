import os
import sys
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.abspath("."))
from src.vqc_audit.fast_simulator import int_to_mask

df_prune = pd.read_csv("results/phase4a_pruning_suite.csv")
df_prune.to_csv("results/phase4b_pruning_suite.csv", index=False)
print(f"Saved {len(df_prune)} rows to results/phase4b_pruning_suite.csv")

logo_df = df_prune[df_prune["method"] == "logo"][["dataset", "seed", "budget", "mask_int"]].drop_duplicates()
vit_df = df_prune[df_prune["method"] == "vitality"][["dataset", "seed", "budget", "mask_int"]].drop_duplicates()

merged = pd.merge(logo_df, vit_df, on=["dataset", "seed", "budget"], suffixes=("_logo", "_vitality"))

overlap_records = []
for _, row in merged.iterrows():
    m_logo = int_to_mask(int(row["mask_int_logo"]))
    m_vit = int_to_mask(int(row["mask_int_vitality"]))
    set_l = set(i for i, b in enumerate(m_logo) if b == 1)
    set_v = set(i for i, b in enumerate(m_vit) if b == 1)
    jaccard = len(set_l & set_v) / len(set_l | set_v) if (set_l | set_v) else 1.0
    overlap_records.append({
        "dataset": row["dataset"],
        "seed": int(row["seed"]),
        "budget": int(row["budget"]),
        "logo_mask_int": int(row["mask_int_logo"]),
        "vitality_mask_int": int(row["mask_int_vitality"]),
        "jaccard_similarity": jaccard,
        "identical_mask": bool(row["mask_int_logo"] == row["mask_int_vitality"]),
    })

df_overlap = pd.DataFrame(overlap_records)
df_overlap.to_csv("results/phase4b_mask_overlap.csv", index=False)
print(f"Saved {len(df_overlap)} overlap records to results/phase4b_mask_overlap.csv")

print("\n=== LOGO vs Vitality Jaccard Overlap across 10 Seeds ===")
for ds in df_overlap["dataset"].unique():
    sub = df_overlap[df_overlap["dataset"] == ds]
    mean_j = sub["jaccard_similarity"].mean()
    ident = sub["identical_mask"].mean() * 100.0
    print(f"Dataset {ds:25s}: Mean Jaccard = {mean_j:.3f}, Identical Masks = {ident:.1f}%")
