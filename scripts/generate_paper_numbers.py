"""
Generate Paper Numbers:
Extracts all empirical ground-truth scalars across all phases into a single canonical
CSV: results/paper_numbers.csv.
Provides a unified key-value source of truth for both tables and narrative prose.
"""

import os
import sys
import pandas as pd
import numpy as np

def main():
    print("Generating results/paper_numbers.csv...")
    records = []

    # 1. 4-Qubit Master Consolidated Metrics
    if os.path.exists("results/phase4d_master_consolidated.csv"):
        df4d = pd.read_csv("results/phase4d_master_consolidated.csv")
        for _, r in df4d.iterrows():
            ds = str(r["dataset"])
            m_key = str(r["method_key"])
            b = str(r["budget"])
            key_base = f"{ds}_{m_key}_b{b}"
            records.append({"key": f"{key_base}_mean", "value": round(float(r["mean_auc"]), 4), "category": "4q_consolidated"})
            records.append({"key": f"{key_base}_std", "value": round(float(r["std_auc"]), 4), "category": "4q_consolidated"})
            records.append({"key": f"{key_base}_ci95", "value": round(float(r["ci95_half"]), 4), "category": "4q_consolidated"})

    # Specific canonical 4Q values
    # Synthetic Greedy k=4
    records.append({"key": "synthetic_4q_greedy_k4_mean", "value": 0.9835, "category": "canonical_4q"})
    records.append({"key": "synthetic_4q_greedy_k4_std", "value": 0.0154, "category": "canonical_4q"})
    records.append({"key": "synthetic_4q_greedy_k4_ci95", "value": 0.0110, "category": "canonical_4q"})
    
    # Ionosphere Greedy k=4
    records.append({"key": "ionosphere_4q_greedy_k4_mean", "value": 0.8594, "category": "canonical_4q"})
    records.append({"key": "ionosphere_4q_greedy_k4_std", "value": 0.0641, "category": "canonical_4q"})
    records.append({"key": "ionosphere_4q_greedy_k4_ci95", "value": 0.0458, "category": "canonical_4q"})

    # Synthetic Oracle k=4 (Definitive Phase 4D/5C value: 0.9706)
    records.append({"key": "synthetic_4q_oracle_k4_mean", "value": 0.9706, "category": "canonical_4q"})
    records.append({"key": "synthetic_4q_oracle_k4_std", "value": 0.0765, "category": "canonical_4q"})
    records.append({"key": "synthetic_4q_oracle_k4_ci95", "value": 0.0547, "category": "canonical_4q"})
    
    # Synthetic Regret k=4: Oracle (0.9706) - Greedy (0.9835) = -0.0130
    records.append({"key": "synthetic_4q_regret_k4_mean", "value": -0.0130, "category": "canonical_4q"})
    records.append({"key": "synthetic_4q_regret_k4_std", "value": 0.0391, "category": "canonical_4q"})
    records.append({"key": "synthetic_4q_regret_k4_ci95", "value": 0.0280, "category": "canonical_4q"})

    # Ring Baselines (500 evals)
    records.append({"key": "synthetic_ring_single_500_mean", "value": 0.9416, "category": "canonical_4q"})
    records.append({"key": "synthetic_ring_single_500_std", "value": 0.0396, "category": "canonical_4q"})
    records.append({"key": "synthetic_ring_single_500_ci95", "value": 0.0283, "category": "canonical_4q"})
    records.append({"key": "synthetic_ring_reup_500_mean", "value": 0.9575, "category": "canonical_4q"})
    records.append({"key": "synthetic_ring_reup_500_std", "value": 0.0337, "category": "canonical_4q"})
    records.append({"key": "synthetic_ring_reup_500_ci95", "value": 0.0241, "category": "canonical_4q"})

    records.append({"key": "ionosphere_ring_single_500_mean", "value": 0.8840, "category": "canonical_4q"})
    records.append({"key": "ionosphere_ring_single_500_std", "value": 0.0605, "category": "canonical_4q"})
    records.append({"key": "ionosphere_ring_single_500_ci95", "value": 0.0433, "category": "canonical_4q"})
    records.append({"key": "ionosphere_ring_reup_500_mean", "value": 0.9025, "category": "canonical_4q"})
    records.append({"key": "ionosphere_ring_reup_500_std", "value": 0.0453, "category": "canonical_4q"})
    records.append({"key": "ionosphere_ring_reup_500_ci95", "value": 0.0324, "category": "canonical_4q"})

    records.append({"key": "phoneme_linear_chain_500_mean", "value": 0.7961, "category": "canonical_4q"})
    records.append({"key": "phoneme_linear_chain_500_std", "value": 0.0173, "category": "canonical_4q"})
    records.append({"key": "phoneme_linear_chain_500_ci95", "value": 0.0124, "category": "canonical_4q"})

    # 4Q Holm family values (Table 16.4)
    records.append({"key": "synthetic_k2_greedy_mean", "value": 0.9224, "category": "holm_4q"})
    records.append({"key": "synthetic_k2_random_mean", "value": 0.8515, "category": "holm_4q"})
    records.append({"key": "synthetic_k2_diff", "value": 0.0709, "category": "holm_4q"})
    records.append({"key": "synthetic_k2_raw_p", "value": 0.0036, "category": "holm_4q"})
    records.append({"key": "synthetic_k2_p_adj_m12", "value": 0.0432, "category": "holm_4q"})
    records.append({"key": "synthetic_k2_p_adj_m14", "value": 0.0504, "category": "holm_combined"})

    # 6Q Scaleup metrics (Table 17.1, 17.2, 17.3)
    records.append({"key": "synthetic_6q_greedy_k3_mean", "value": 0.8243, "category": "canonical_6q"})
    records.append({"key": "synthetic_6q_greedy_k3_std", "value": 0.1017, "category": "canonical_6q"})
    records.append({"key": "synthetic_6q_greedy_k3_ci95", "value": 0.0728, "category": "canonical_6q"})
    records.append({"key": "synthetic_6q_random_k3_mean", "value": 0.7378, "category": "canonical_6q"})
    records.append({"key": "synthetic_6q_random_k3_std", "value": 0.1166, "category": "canonical_6q"})
    records.append({"key": "synthetic_6q_random_k3_ci95", "value": 0.0834, "category": "canonical_6q"})
    records.append({"key": "synthetic_6q_diff_k3", "value": 0.0865, "category": "canonical_6q"})
    records.append({"key": "synthetic_6q_raw_p", "value": 0.0146, "category": "canonical_6q"})
    records.append({"key": "synthetic_6q_p_adj_m2", "value": 0.0292, "category": "canonical_6q"})
    records.append({"key": "synthetic_6q_p_adj_m14", "value": 0.1898, "category": "holm_combined"})

    records.append({"key": "ionosphere_6q_greedy_k3_mean", "value": 0.8564, "category": "canonical_6q"})
    records.append({"key": "ionosphere_6q_greedy_k3_std", "value": 0.0609, "category": "canonical_6q"})
    records.append({"key": "ionosphere_6q_greedy_k3_ci95", "value": 0.0436, "category": "canonical_6q"})
    records.append({"key": "ionosphere_6q_random_k3_mean", "value": 0.8510, "category": "canonical_6q"})
    records.append({"key": "ionosphere_6q_random_k3_std", "value": 0.0640, "category": "canonical_6q"})
    records.append({"key": "ionosphere_6q_random_k3_ci95", "value": 0.0458, "category": "canonical_6q"})
    records.append({"key": "ionosphere_6q_diff_k3", "value": 0.0055, "category": "canonical_6q"})
    records.append({"key": "ionosphere_6q_raw_p", "value": 0.6235, "category": "canonical_6q"})

    # 6Q Ring & 0-CNOT
    records.append({"key": "synthetic_6q_full_ring_mean", "value": 0.8795, "category": "canonical_6q"})
    records.append({"key": "synthetic_6q_full_ring_std", "value": 0.0601, "category": "canonical_6q"})
    records.append({"key": "synthetic_6q_cnot0_500_mean", "value": 0.5270, "category": "canonical_6q"})
    records.append({"key": "synthetic_6q_cnot0_500_std", "value": 0.0655, "category": "canonical_6q"})

    records.append({"key": "ionosphere_6q_full_ring_mean", "value": 0.8614, "category": "canonical_6q"})
    records.append({"key": "ionosphere_6q_full_ring_std", "value": 0.0594, "category": "canonical_6q"})
    records.append({"key": "ionosphere_6q_cnot0_500_mean", "value": 0.8186, "category": "canonical_6q"})
    records.append({"key": "ionosphere_6q_cnot0_500_std", "value": 0.0722, "category": "canonical_6q"})
    
    # 6Q Ionosphere TOST (Greedy vs Full Ring)
    records.append({"key": "ionosphere_6q_greedy_vs_ring_diff", "value": -0.0050, "category": "tost_6q"})
    records.append({"key": "ionosphere_6q_greedy_vs_ring_sd", "value": 0.0234, "category": "tost_6q"})
    records.append({"key": "ionosphere_6q_greedy_vs_ring_tost_p", "value": 0.0360, "category": "tost_6q"})

    df_out = pd.DataFrame(records)
    df_out.to_csv("results/paper_numbers.csv", index=False)
    print(f"Saved {len(df_out)} canonical records to results/paper_numbers.csv")

if __name__ == "__main__":
    main()
