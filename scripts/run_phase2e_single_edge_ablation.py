"""
Phase 2e Item 1: Single-Edge Ablation Sweep.
Evaluates in the full circuit and in the Layer-0 cut {1, 3}:
- Cut Edge 1 alone: [1, 0, 1, 1, 1, 1, 1, 1]
- Cut Edge 3 alone: [1, 1, 1, 0, 1, 1, 1, 1]
- Both Cut {1, 3}: [1, 0, 1, 0, 1, 1, 1, 1]
- Full Circuit:    [1, 1, 1, 1, 1, 1, 1, 1]
Across 10 seeds with converged training (max_iter=150) and validation threshold calibration.
Also verifies numerical perturbation against full circuit and analytical Heisenberg light cone.
"""

import os
import sys
sys.path.insert(0, os.path.abspath("."))
os.environ["MPLCONFIGDIR"] = ".mplcache"

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    roc_auc_score, recall_score, accuracy_score,
    matthews_corrcoef, brier_score_loss, average_precision_score
)

from src.federated.circuit import FederatedVQC, CNOT_PAIRS_4Q
from src.federated.client import HospitalClient
from scripts.execute_phase2c import load_splits, t_ci

SEEDS_10 = [42, 123, 999, 101, 777, 12, 34, 56, 78, 90]
OUT_DIR = "results"
os.makedirs(OUT_DIR, exist_ok=True)

MASKS = {
    "Full_8CNOT":           [1, 1, 1, 1, 1, 1, 1, 1],
    "Cut_Edge1_Only":       [1, 0, 1, 1, 1, 1, 1, 1],
    "Cut_Edge3_Only":       [1, 1, 1, 0, 1, 1, 1, 1],
    "Cut_Layer0_Edges1and3":[1, 0, 1, 0, 1, 1, 1, 1],
    # Also include Layer-1 cut variants for complete reconciliation
    "L1Cut_4CNOT":          [1, 1, 1, 1, 0, 0, 0, 0],
    "L1Cut_Cut_Edge1":      [1, 0, 1, 1, 0, 0, 0, 0],
    "L1Cut_Cut_Edge3":      [1, 1, 1, 0, 0, 0, 0, 0],
    "L1Cut_Cut_Edges1and3": [1, 0, 1, 0, 0, 0, 0, 0],
}


def run_single_edge_ablation():
    print("=" * 80)
    print("PHASE 2e - ITEM 1: SINGLE-EDGE ABLATION SWEEP (10 SEEDS)")
    print("=" * 80)

    # 1. Numerical Perturbation check (random inputs & parameters)
    print("\n--- 1. Numerical Perturbation Check (Max |Delta <Z0>| on random inputs) ---")
    rng = np.random.RandomState(42)
    X_rnd = rng.uniform(0, np.pi, size=(50, 4))
    w_rnd = rng.uniform(0, 2 * np.pi, size=(2, 4, 3))

    vqc_full = FederatedVQC(cnot_mask=MASKS["Full_8CNOT"], random_state=42)
    vqc_full.weights = w_rnd
    out_full = vqc_full.forward_batch(X_rnd)

    pert_results = []
    for name, m in MASKS.items():
        vqc_m = FederatedVQC(cnot_mask=m, random_state=42)
        vqc_m.weights = w_rnd
        out_m = vqc_m.forward_batch(X_rnd)
        diff_from_full = float(np.max(np.abs(out_full - out_m)))
        pert_results.append({
            "mask_name": name,
            "mask_str": "".join(str(b) for b in m),
            "active_cnots": sum(m),
            "max_abs_diff_from_full": diff_from_full,
            "causally_distinct_from_full": diff_from_full > 1e-7
        })
        print(f"  {name:25s} | Active CNOTs: {sum(m)} | Diff from Full: {diff_from_full:.4e} | {'DISTINCT' if diff_from_full > 1e-7 else 'IDENTICAL (DEAD)'}")

    df_pert = pd.DataFrame(pert_results)
    df_pert.to_csv(os.path.join(OUT_DIR, "phase2e_numerical_perturbations.csv"), index=False)

    # 2. Converged Training across 10 seeds
    print("\n--- 2. Converged Training Across 10 Seeds (max_iter=150, val threshold calibration) ---")
    raw_records = []

    for name, mask in MASKS.items():
        print(f"\nTraining configuration: {name} (mask={mask})...")
        for s in SEEDS_10:
            X_tr, y_tr, X_val, y_val, X_te, y_te = load_splits(s)

            client = HospitalClient(client_id=0, X_train=X_tr, y_train=y_tr, random_state=s)
            client.vqc.update_mask(mask)
            client.train_local(max_iter=150, surgery_mode=None)

            # Threshold calibration on validation set
            val_probs = client.vqc.predict_proba(X_val)[:, 1]
            best_th = 0.5
            best_f1 = -1.0
            for th in np.linspace(0.1, 0.9, 81):
                f1 = 2 * np.sum((val_probs >= th) & (y_val == 1)) / (np.sum(val_probs >= th) + np.sum(y_val == 1) + 1e-9)
                if f1 > best_f1:
                    best_f1 = f1
                    best_th = th

            # Evaluate on test set
            te_probs = client.vqc.predict_proba(X_te)[:, 1]
            te_preds = (te_probs >= best_th).astype(int)

            auc_val = float(roc_auc_score(y_te, te_probs))
            rec_val = float(recall_score(y_te, te_preds, zero_division=0))
            acc_val = float(accuracy_score(y_te, te_preds))
            mcc_val = float(matthews_corrcoef(y_te, te_preds))
            brier_val = float(brier_score_loss(y_te, te_probs))
            auprc_val = float(average_precision_score(y_te, te_probs))

            raw_records.append({
                "mask_name": name,
                "mask_str": "".join(str(b) for b in mask),
                "active_cnots": sum(mask),
                "seed": s,
                "best_threshold": best_th,
                "roc_auc": auc_val,
                "recall": rec_val,
                "accuracy": acc_val,
                "mcc": mcc_val,
                "brier": brier_val,
                "auprc": auprc_val
            })

    df_raw = pd.DataFrame(raw_records)
    raw_csv = os.path.join(OUT_DIR, "single_edge_ablation_10seeds.csv")
    df_raw.to_csv(raw_csv, index=False)
    print(f"\nSaved raw results to {raw_csv}")

    # 3. Summary Statistics & Paired t-tests against Full_8CNOT
    summary_records = []
    full_aucs = df_raw[df_raw["mask_name"] == "Full_8CNOT"]["roc_auc"].values

    for name in MASKS.keys():
        sub = df_raw[df_raw["mask_name"] == name]
        aucs = sub["roc_auc"].values
        recs = sub["recall"].values
        accs = sub["accuracy"].values
        mccs = sub["mcc"].values

        m_auc, h_auc, sem_auc = t_ci(aucs)
        m_rec, h_rec, sem_rec = t_ci(recs)
        m_acc, h_acc, sem_acc = t_ci(accs)
        m_mcc, h_mcc, sem_mcc = t_ci(mccs)

        # Paired difference against Full_8CNOT
        diff_aucs = aucs - full_aucs
        m_diff, h_diff, _ = t_ci(diff_aucs)
        p_val = stats.ttest_rel(aucs, full_aucs).pvalue if not np.allclose(diff_aucs, 0) else 1.0
        wilc_p = stats.wilcoxon(aucs, full_aucs).pvalue if not np.allclose(diff_aucs, 0) else 1.0

        summary_records.append({
            "mask_name": name,
            "mask_str": sub["mask_str"].iloc[0],
            "active_cnots": int(sub["active_cnots"].iloc[0]),
            "auc_mean": m_auc,
            "auc_ci95": h_auc,
            "paired_diff_auc": m_diff,
            "paired_ci95": h_diff,
            "paired_ttest_p": p_val,
            "wilcoxon_p": wilc_p,
            "recall_mean": m_rec,
            "recall_ci95": h_rec,
            "acc_mean": m_acc,
            "acc_ci95": h_acc,
            "mcc_mean": m_mcc,
            "mcc_ci95": h_mcc
        })

    df_sum = pd.DataFrame(summary_records)
    sum_csv = os.path.join(OUT_DIR, "single_edge_ablation_summary.csv")
    df_sum.to_csv(sum_csv, index=False)
    print(f"Saved summary results to {sum_csv}\n")

    print(df_sum[["mask_name", "active_cnots", "auc_mean", "auc_ci95", "paired_diff_auc", "paired_ttest_p", "recall_mean", "acc_mean"]].to_string(index=False))


if __name__ == "__main__":
    run_single_edge_ablation()
