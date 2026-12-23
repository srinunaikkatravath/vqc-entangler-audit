"""
Audit Cut Edges & Performance under Round 1 Surgery Timing across 10 seeds.
"""

import os
import sys
sys.path.insert(0, os.path.abspath("."))
os.environ["MPLCONFIGDIR"] = ".mplcache"

import numpy as np
import pandas as pd
from src.federated.pipeline import run_federated_training_loop
from scripts.execute_phase2c import load_splits, get_noisy_partitions

SEEDS_10 = [42, 123, 999, 101, 777, 12, 34, 56, 78, 90]

records = []
for s in SEEDS_10:
    X_tr, y_tr, X_val, y_val, X_te, y_te = load_splits(s)
    noisy_parts = get_noisy_partitions(X_tr, y_tr, s)

    # 1. Mild Surgery (Round 1)
    srv_m, met_m = run_federated_training_loop(noisy_parts, X_val, y_val, X_te, y_te, rounds=6, local_epochs=50, finetune_epochs=25, surgery_mode='mild', round_surgery=1, random_state=s)
    mask_m = srv_m.global_vqc.cnot_mask.tolist()
    cut_m = np.where(np.array(mask_m) == 0)[0].tolist()

    # 2. Standard Surgery (Round 1)
    srv_s, met_s = run_federated_training_loop(noisy_parts, X_val, y_val, X_te, y_te, rounds=6, local_epochs=50, finetune_epochs=25, surgery_mode='standard', round_surgery=1, random_state=s)
    mask_s = srv_s.global_vqc.cnot_mask.tolist()
    cut_s = np.where(np.array(mask_s) == 0)[0].tolist()

    records.append({
        'seed': s,
        'mild_cut_edges': str(cut_m),
        'mild_layer': 'Layer 1' if all(i>=4 for i in cut_m) else ('Layer 0' if all(i<4 for i in cut_m) else 'Mixed'),
        'mild_auc': round(met_m['roc_auc'], 4),
        'std_cut_edges': str(cut_s),
        'std_layer': 'Layer 1' if all(i>=4 for i in cut_s) else ('Layer 0' if all(i<4 for i in cut_s) else 'Mixed'),
        'std_auc': round(met_s['roc_auc'], 4),
    })

df = pd.DataFrame(records)
print(df.to_string(index=False))
df.to_csv('results/surgery_cuts_per_seed_round1.csv', index=False)
