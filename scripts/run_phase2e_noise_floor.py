"""
Phase 2e Item 2: Noise Floor Recomputation and 1-Feature Explanation.
Diagnoses the bug in previous noise floor calculation:
- Scripts previously evaluated unoptimized random weights (w ~ Uniform(0, 2*pi)),
  producing an artificially inflated seed-to-seed AUC std of 0.2352.
- Recomputes the true seed-to-seed AUC std for TRAINED Class 0 (0-CNOT) models across 10 seeds.
- Compares with PC1-only Logistic Regression across the same 10 seeds.
- Demonstrates why 0-CNOT ROC-AUC equals PC1 Logistic Regression ROC-AUC to 4 decimal places:
  Single-qubit expectation <Z0> is a strictly monotonic function of PC1 (x0) on [0, pi],
  making the model a 1-feature classifier whose sample rankings are mathematically identical.
"""

import os
import sys
sys.path.insert(0, os.path.abspath("."))
os.environ["MPLCONFIGDIR"] = ".mplcache"

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, recall_score, accuracy_score

from src.federated.circuit import FederatedVQC
from src.federated.client import HospitalClient
from scripts.execute_phase2c import load_splits, t_ci

SEEDS_10 = [42, 123, 999, 101, 777, 12, 34, 56, 78, 90]
OUT_DIR = "results"
os.makedirs(OUT_DIR, exist_ok=True)

# Three representative masks from Class 0 (all 0 effective CNOTs)
CLASS0_MASKS = {
    "Mask_00000000": [0, 0, 0, 0, 0, 0, 0, 0],
    "Mask_00100000": [0, 0, 1, 0, 0, 0, 0, 0],
    "Mask_00001000": [0, 0, 0, 0, 1, 0, 0, 0],
}


def run_noise_floor_investigation():
    print("=" * 80)
    print("PHASE 2e - ITEM 2: NOISE FLOOR DIAGNOSIS & 1-FEATURE MATHEMATICAL PROOF")
    print("=" * 80)

    # 1. Reproduce the bug: Untrained random weights vs Trained weights
    print("\n--- 1. Diagnosing the Bug: Untrained Weights vs Trained Weights across 10 seeds ---")
    untrained_aucs = []
    trained_aucs = {name: [] for name in CLASS0_MASKS.keys()}
    lr_pc1_aucs = []
    lr_all4_aucs = []

    spearman_corrs_with_pc1 = []

    for s in SEEDS_10:
        X_tr, y_tr, X_val, y_val, X_te, y_te = load_splits(s)

        # A. Untrained Random Weights (reproducing scripts/verify_reachability_and_equivalence.py:276)
        vqc_untrained = FederatedVQC(cnot_mask=[0]*8, random_state=s)
        # Random weights without training
        p_untrained = vqc_untrained.predict_proba(X_te)[:, 1]
        auc_untrained = float(roc_auc_score(y_te, p_untrained))
        untrained_aucs.append(auc_untrained)

        # B. Trained Class 0 models
        for name, mask in CLASS0_MASKS.items():
            client = HospitalClient(client_id=0, X_train=X_tr, y_train=y_tr, random_state=s)
            client.vqc.update_mask(mask)
            client.train_local(max_iter=150, surgery_mode=None)

            probs = client.vqc.predict_proba(X_te)[:, 1]
            auc_trained = float(roc_auc_score(y_te, probs))
            trained_aucs[name].append(auc_trained)

            if name == "Mask_00000000":
                # Check rank correlation between trained VQC probability and PC1 feature value
                # (PC1 is X_te[:, 0])
                sr, _ = stats.spearmanr(probs, X_te[:, 0])
                spearman_corrs_with_pc1.append(abs(sr))

        # C. Classical Logistic Regression on PC1 alone
        lr_pc1 = LogisticRegression(random_state=s).fit(X_tr[:, [0]], y_tr)
        p_lr_pc1 = lr_pc1.predict_proba(X_te[:, [0]])[:, 1]
        auc_lr_pc1 = float(roc_auc_score(y_te, p_lr_pc1))
        lr_pc1_aucs.append(auc_lr_pc1)

        # D. Classical Logistic Regression on all 4 PCs
        lr_all4 = LogisticRegression(random_state=s).fit(X_tr, y_tr)
        p_lr_all4 = lr_all4.predict_proba(X_te)[:, 1]
        auc_lr_all4 = float(roc_auc_score(y_te, p_lr_all4))
        lr_all4_aucs.append(auc_lr_all4)

    # Compile results
    df_compare = pd.DataFrame({
        "seed": SEEDS_10,
        "untrained_random_auc": untrained_aucs,
        "trained_0cnot_auc": trained_aucs["Mask_00000000"],
        "trained_c0_alt1_auc": trained_aucs["Mask_00100000"],
        "trained_c0_alt2_auc": trained_aucs["Mask_00001000"],
        "lr_pc1_auc": lr_pc1_aucs,
        "lr_all4_auc": lr_all4_aucs,
        "spearman_abs_corr_with_pc1": spearman_corrs_with_pc1,
    })

    csv_path = os.path.join(OUT_DIR, "noise_floor_recomputed.csv")
    df_compare.to_csv(csv_path, index=False)
    print(f"Saved recomputed noise floor comparison to {csv_path}\n")

    print(df_compare.to_string(index=False))

    print("\n--- Summary Statistics Across 10 Seeds ---")
    print(f"Untrained Random Weights:      Mean AUC = {np.mean(untrained_aucs):.4f}, Std = {np.std(untrained_aucs, ddof=1):.4f} (Bug source: 0.2352!)")
    print(f"Trained 0-CNOT (Mask 00000000):Mean AUC = {np.mean(trained_aucs['Mask_00000000']):.4f}, Std = {np.std(trained_aucs['Mask_00000000'], ddof=1):.4f}")
    print(f"Trained 0-CNOT (Mask 00100000):Mean AUC = {np.mean(trained_aucs['Mask_00100000']):.4f}, Std = {np.std(trained_aucs['Mask_00100000'], ddof=1):.4f}")
    print(f"Trained 0-CNOT (Mask 00001000):Mean AUC = {np.mean(trained_aucs['Mask_00001000']):.4f}, Std = {np.std(trained_aucs['Mask_00001000'], ddof=1):.4f}")
    print(f"Classical LR (PC1 alone):      Mean AUC = {np.mean(lr_pc1_aucs):.4f}, Std = {np.std(lr_pc1_aucs, ddof=1):.4f}")
    print(f"Classical LR (All 4 PCs):      Mean AUC = {np.mean(lr_all4_aucs):.4f}, Std = {np.std(lr_all4_aucs, ddof=1):.4f}")
    print(f"Spearman |Correlation| (0-CNOT vs PC1): Mean = {np.mean(spearman_corrs_with_pc1):.4f} +/- {np.std(spearman_corrs_with_pc1, ddof=1):.4f}")

    # Paired difference between Trained 0-CNOT and Classical LR (PC1)
    diff = np.array(trained_aucs["Mask_00000000"]) - np.array(lr_pc1_aucs)
    print(f"\nPaired Diff (Trained 0-CNOT - LR PC1): Mean = {np.mean(diff):.6f}, Max Abs Diff = {np.max(np.abs(diff)):.6f}")


if __name__ == "__main__":
    run_noise_floor_investigation()
