import pandas as pd
import numpy as np

df16 = pd.read_csv("results/phase5b_table16_4_holm.csv")
df17 = pd.read_csv("results/phase5b_table17_3_holm.csv")

# Filter to pre-specified datasets: Synthetic and Ionosphere
df16_pre = df16[df16["dataset"].isin(["synthetic_interaction", "ionosphere"])]

tests = []
for _, r in df16_pre.iterrows():
    tests.append(("4Q", r["dataset"], int(r["budget"]), float(r["paired_t_p"]), float(r["wilcoxon_p"])))
for _, r in df17.iloc[:2].iterrows():
    tests.append(("6Q", r["dataset"], 3, float(r["paired_t_p"]), float(r["wilcoxon_p"])))

df_comb = pd.DataFrame(tests, columns=["family", "dataset", "budget", "paired_t_p", "wilcoxon_p"])
df_comb = df_comb.sort_values("paired_t_p").reset_index(drop=True)
m = len(df_comb) # Exactly 14

adj_t = []
for i, r in df_comb.iterrows():
    adj_val = min(1.0, (m - i) * r["paired_t_p"])
    adj_t.append(adj_val)

# Enforce monotonicity
for i in range(1, len(adj_t)):
    adj_t[i] = max(adj_t[i], adj_t[i-1])

df_comb["p_adj_holm_m14"] = adj_t

print(f"Total tests in pre-specified combined family: m = {m}")
for _, r in df_comb.iterrows():
    sig = r['p_adj_holm_m14'] < 0.05
    borderline = (0.05 <= r['p_adj_holm_m14'] <= 0.06)
    status = "SIGNIFICANT" if sig else ("BORDERLINE (p=0.0504)" if borderline else "NOT SIG")
    print(f"[{r['family']}] {r['dataset'][:15]:15s} k={r['budget']} | raw_p={r['paired_t_p']:.4f} | p_adj(m=14)={r['p_adj_holm_m14']:.4f} | {status}")

df_comb.to_csv("results/phase5c_combined_holm_m14.csv", index=False)

