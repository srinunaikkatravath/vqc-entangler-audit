import pandas as pd
import numpy as np

sweep = pd.read_csv("results/phase4b_exhaustive_sweep.csv")
greedy = pd.read_csv("results/phase4b_greedy_crx.csv")
regret = pd.read_csv("results/phase4b_regret_analysis.csv")

sub_sw = sweep[(sweep["dataset"] == "synthetic_interaction") & (sweep["budget"] == 4)].sort_values("seed")
sub_gr = greedy[(greedy["dataset"] == "synthetic_interaction") & (greedy["budget"] == 4) & (greedy["method"] == "greedy_forward")].sort_values("seed")

print("Seeds in sweep:", sub_sw["seed"].tolist())
print("Seeds in greedy:", sub_gr["seed"].tolist())

merged = pd.merge(sub_sw, sub_gr, on="seed", suffixes=("_oracle", "_greedy"))
print("\nPer-seed comparison (k=4 Synthetic):")
for _, r in merged.iterrows():
    diff = r["test_auc_oracle"] - r["test_auc_greedy"]
    print(f"Seed {int(r['seed']):4d}: Oracle={r['test_auc_oracle']:.4f}, Greedy={r['test_auc_greedy']:.4f}, Oracle - Greedy = {diff:+.4f}")

mean_o = merged["test_auc_oracle"].mean()
mean_g = merged["test_auc_greedy"].mean()
mean_d = (merged["test_auc_oracle"] - merged["test_auc_greedy"]).mean()
print(f"\nMean Oracle: {mean_o:.4f}")
print(f"Mean Greedy: {mean_g:.4f}")
print(f"Mean Oracle - Mean Greedy: {mean_o - mean_g:+.4f}")
print(f"Mean of Paired (Oracle - Greedy): {mean_d:+.4f}")

sub_reg = regret[(regret["dataset"] == "synthetic_interaction") & (regret["budget"] == 4) & (regret["method"] == "Greedy Forward")]
print("\nRow in phase4b_regret_analysis.csv:")
print(sub_reg.to_string())
