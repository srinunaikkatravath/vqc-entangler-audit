"""
Fast, Leak-Free Protocol Reconciliation & Threshold Fix Script for Phase 2d.
Computes:
1. The exact cut layer and edges for Mild and Standard surgery across all 10 seeds.
2. Compares Round 1 vs Round 5 (final round) surgery timing.
3. Reruns Canonical 5-CNOT with threshold calibration across all 10 seeds.
4. Generates the exact reconciliation table.
"""

import os
import sys
sys.path.insert(0, os.path.abspath("."))
os.environ["MPLCONFIGDIR"] = ".mplcache"

import time
import copy
import numpy as np
import pandas as pd
from scipy import stats

from src.seed import set_all_seeds
from src.federated.circuit import FederatedVQC, CNOT_PAIRS_4Q
from src.federated.server import FederatedServer
from src.federated.client import HospitalClient
from src.federated.pipeline import run_federated_training_loop
from scripts.execute_phase2c import load_splits, get_noisy_partitions, t_ci

SEEDS_10 = [42, 123, 999, 101, 777, 12, 34, 56, 78, 90]
OUT_DIR = "results"
os.makedirs(OUT_DIR, exist_ok=True)


def run_reconciliation():
    print("="*80)
    print("PHASE 2d: PROTOCOL RECONCILIATION & CUT LAYER AUDIT (10 SEEDS)")
    print("="*80)

    # 1. Audit which layer and edges are cut by Mild and Standard across 10 seeds
    # In federated training, surgery is executed at round_surgery (default round 5 or round 1)
    # Let's inspect both Round 1 timing and Round 5 timing for all 10 seeds!
    
    rows = []
    for s in SEEDS_10:
        t0 = time.time()
        X_tr, y_tr, X_val, y_val, X_te, y_te = load_splits(s)
        noisy_parts = get_noisy_partitions(X_tr, y_tr, s)

        # Baseline
        srv_base, met_base = run_federated_training_loop(
            client_datasets=noisy_parts, X_val=X_val, y_val=y_val, X_test=X_te, y_test=y_te,
            rounds=6, local_epochs=50, finetune_epochs=25, surgery_mode=None, random_state=s
        )

        # Canonical 5-CNOT with threshold calibration
        srv_c5 = FederatedServer(X_test=X_te, y_test=y_te, random_state=s)
        can_mask = np.array([1, 1, 1, 0, 1, 0, 1, 0], dtype=int)
        srv_c5.global_vqc.update_mask(can_mask)
        clients_c5 = [HospitalClient(client_id=k, X_train=noisy_parts[k][0], y_train=noisy_parts[k][1], random_state=s) for k in range(5)]
        for k in range(5):
            clients_c5[k].vqc.update_mask(can_mask)
        for r in range(6):
            payloads = []
            for k in range(5):
                clients_c5[k].vqc = copy.deepcopy(srv_c5.global_vqc)
                payloads.append(clients_c5[k].train_local(max_iter=50, surgery_mode=None))
            srv_c5.aggregate(payloads)
        srv_c5.calibrate_threshold(X_val, y_val)
        met_c5 = srv_c5.evaluate()

        # Mild Surgery - Round 5 (Paper Table I / Phase 2b timing)
        srv_m_r5, met_m_r5 = run_federated_training_loop(
            client_datasets=noisy_parts, X_val=X_val, y_val=y_val, X_test=X_te, y_test=y_te,
            rounds=6, local_epochs=50, finetune_epochs=25, surgery_mode="mild", round_surgery=5, random_state=s
        )

        # Mild Surgery - Round 1 (default.yaml timing)
        srv_m_r1, met_m_r1 = run_federated_training_loop(
            client_datasets=noisy_parts, X_val=X_val, y_val=y_val, X_test=X_te, y_test=y_te,
            rounds=6, local_epochs=50, finetune_epochs=25, surgery_mode="mild", round_surgery=1, random_state=s
        )

        # Standard Surgery - Round 5 (Paper Table I / Phase 2b timing)
        srv_s_r5, met_s_r5 = run_federated_training_loop(
            client_datasets=noisy_parts, X_val=X_val, y_val=y_val, X_test=X_te, y_test=y_te,
            rounds=6, local_epochs=50, finetune_epochs=25, surgery_mode="standard", round_surgery=5, random_state=s
        )

        # Standard Surgery - Round 1 (default.yaml timing)
        srv_s_r1, met_s_r1 = run_federated_training_loop(
            client_datasets=noisy_parts, X_val=X_val, y_val=y_val, X_test=X_te, y_test=y_te,
            rounds=6, local_epochs=50, finetune_epochs=25, surgery_mode="standard", round_surgery=1, random_state=s
        )

        models = [
            ("Baseline (8-CNOT)", met_base, srv_base.global_vqc.cnot_mask, "N/A"),
            ("Canonical 5-CNOT (Calibrated)", met_c5, can_mask, "N/A"),
            ("Mild Surgery (Round 5)", met_m_r5, srv_m_r5.global_vqc.cnot_mask, "Round 5"),
            ("Mild Surgery (Round 1)", met_m_r1, srv_m_r1.global_vqc.cnot_mask, "Round 1"),
            ("Standard Surgery (Round 5)", met_s_r5, srv_s_r5.global_vqc.cnot_mask, "Round 5"),
            ("Standard Surgery (Round 1)", met_s_r1, srv_s_r1.global_vqc.cnot_mask, "Round 1"),
        ]

        for m_name, met, mask, timing in models:
            cut_indices = np.where(np.array(mask) == 0)[0].tolist()
            if len(cut_indices) == 0:
                cut_layer = "None"
            elif all(i < 4 for i in cut_indices):
                cut_layer = "Layer 0"
            elif all(i >= 4 for i in cut_indices):
                cut_layer = "Layer 1"
            else:
                cut_layer = "Mixed"

            rows.append({
                "seed": s,
                "model": m_name,
                "timing": timing,
                "active_cnots": int(np.sum(mask)),
                "cut_layer": cut_layer,
                "cut_edges": str(cut_indices),
                "threshold": round(met.get("threshold", 0.5), 4),
                "accuracy": round(met["accuracy"], 4),
                "recall": round(met["recall"], 4),
                "specificity": round(met["specificity"], 4),
                "roc_auc": round(met["roc_auc"], 4),
                "auprc": round(met.get("auprc", 0.0), 4),
                "sens_at_90_spec": round(met["sens_at_90_spec"], 4),
                "brier_score": round(met.get("brier_score", 0.0), 4),
            })
        print(f"Completed Seed {s:3d} in {time.time()-t0:.1f} s")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "phase2d_protocol_reconciliation_10seeds.csv"), index=False)
    print(f"\nSaved -> {os.path.join(OUT_DIR, 'phase2d_protocol_reconciliation_10seeds.csv')}")

    # Summary table
    print("\n" + "="*80)
    print("PROTOCOL RECONCILIATION SUMMARY (10 SEEDS, MEAN +/- 95% CI)")
    print("="*80)
    summary = []
    for m_name, grp in df.groupby("model", sort=False):
        m_auc, h_auc, _ = t_ci(grp["roc_auc"])
        m_rec, h_rec, _ = t_ci(grp["recall"])
        m_sens, h_sens, _ = t_ci(grp["sens_at_90_spec"])
        m_auprc, h_auprc, _ = t_ci(grp["auprc"])
        m_th, h_th, _ = t_ci(grp["threshold"])
        summary.append({
            "Model": m_name,
            "Timing": grp["timing"].iloc[0],
            "Active CNOTs": grp["active_cnots"].iloc[0],
            "Threshold": f"{m_th:.4f} +/- {h_th:.4f}",
            "ROC-AUC": f"{m_auc:.4f} +/- {h_auc:.4f}",
            "AUPRC": f"{m_auprc:.4f} +/- {h_auprc:.4f}",
            "Recall": f"{m_rec:.4f} +/- {h_rec:.4f}",
            "Sens@90%Spec": f"{m_sens:.4f} +/- {h_sens:.4f}",
        })
    df_sum = pd.DataFrame(summary)
    print(df_sum.to_string(index=False))

    # Cut analysis table
    print("\n" + "="*80)
    print("CUT LAYER AND EDGES PER SEED FOR MILD AND STANDARD SURGERY")
    print("="*80)
    sub = df[df["model"].str.contains("Mild|Standard")][["seed", "model", "cut_layer", "cut_edges", "roc_auc", "recall"]]
    print(sub.to_string(index=False))


if __name__ == "__main__":
    run_reconciliation()
