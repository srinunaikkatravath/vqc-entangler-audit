"""
Phase 2 Diagnostic Suite:
1. Central scratch training: 4-CNOT vs 6-CNOT vs 8-CNOT under COBYLA (50 & 300 iters) and Adam (parameter-shift).
2. Standard Surgery post-surgery fine-tuning budget study (25, 100, 300 COBYLA iters and Adam).
3. Brute-force evaluation of all 2^8 = 256 CNOT masks with causal light-cone analysis.
4. Generation of publication figures: loss curves, heatmap, and vitality rank distribution.
"""

import os
import sys
sys.path.insert(0, os.path.abspath("."))
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Any, List, Tuple
from joblib import Parallel, delayed

import pennylane as qml
from scipy.optimize import minimize
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, matthews_corrcoef, brier_score_loss
)

from src.data_preprocessing import prepare_dataset
from src.federated.circuit import FederatedVQC, sigmoid, CNOT_PAIRS_4Q, LAYER_EDGE_MAP
from src.seed import set_all_seeds

SEEDS = [42, 123, 999, 101, 777]
OUT_DIR = "results"
os.makedirs(OUT_DIR, exist_ok=True)


# --------------------------------------------------------------------------
# Causal Light Cone Analyzer
# --------------------------------------------------------------------------
def compute_light_cone_active_cnots(mask: np.ndarray) -> Tuple[int, List[int]]:
    """
    Compute causal past light cone of expectation observable Z_0 on wire 0.
    Layer 1 executes edges 4..7; Layer 0 executes edges 0..3.
    Returns (num_causal_cnots, list_of_causal_edge_indices).
    """
    support = {0}
    causal_edges = []
    
    # Trace backward through Layer 1 (edges 7, 6, 5, 4 in reverse)
    for edge_idx in reversed(LAYER_EDGE_MAP[1]):
        if mask[edge_idx] == 1:
            ctrl, tgt = CNOT_PAIRS_4Q[edge_idx]
            if ctrl in support or tgt in support:
                support.add(ctrl)
                support.add(tgt)
                causal_edges.append(edge_idx)
                
    # Trace backward through Layer 0 (edges 3, 2, 1, 0 in reverse)
    for edge_idx in reversed(LAYER_EDGE_MAP[0]):
        if mask[edge_idx] == 1:
            ctrl, tgt = CNOT_PAIRS_4Q[edge_idx]
            if ctrl in support or tgt in support:
                support.add(ctrl)
                support.add(tgt)
                causal_edges.append(edge_idx)
                
    return len(causal_edges), sorted(causal_edges)


# --------------------------------------------------------------------------
# Experiment 1: Central Scratch Training (8 vs 6 vs 4 CNOTs)
# --------------------------------------------------------------------------
def train_central_model(
    mask: List[int],
    optimizer_type: str = "cobyla",
    max_iter: int = 50,
    seed: int = 42,
    X_tr: np.ndarray = None,
    y_tr: np.ndarray = None,
    X_te: np.ndarray = None,
    y_te: np.ndarray = None,
) -> Dict[str, Any]:
    set_all_seeds(seed)
    vqc = FederatedVQC(cnot_mask=mask, random_state=seed)
    w_shape = vqc.weights.shape
    init_params = np.append(vqc.weights.flatten(), vqc.bias)

    n_pos = max(1, int(np.sum(y_tr == 1)))
    n_neg = max(1, int(np.sum(y_tr == 0)))
    w_pos = float(np.clip(np.sqrt(n_neg / n_pos), 1.0, 1.8))
    
    loss_history = []

    if optimizer_type.lower() == "cobyla":
        def objective(p):
            w = p[:-1].reshape(w_shape)
            b = p[-1]
            try:
                raw = np.asarray(vqc.qnode(X_tr, w), dtype=float) + b
            except Exception:
                raw = np.array([float(vqc.qnode(x, w)) + b for x in X_tr])
            probs = np.clip(sigmoid(raw), 1e-6, 1.0 - 1e-6)
            bce = -np.mean(w_pos * y_tr * np.log(probs) + (1.0 - y_tr) * np.log(1.0 - probs))
            l2 = 1e-4 * np.sum(w ** 2)
            val = float(bce + l2)
            loss_history.append(val)
            return val

        res = minimize(objective, init_params, method="COBYLA", options={"maxiter": max_iter, "rhobeg": 0.2, "tol": 1e-3})
        w_opt = res.x[:-1].reshape(w_shape)
        b_opt = float(res.x[-1])

    elif optimizer_type.lower() == "adam":
        # PennyLane native AdamOptimizer with automatic differentiation
        weights_var = qml.numpy.array(vqc.weights, requires_grad=True)
        bias_var = qml.numpy.array(vqc.bias, requires_grad=True)
        opt = qml.AdamOptimizer(stepsize=0.05)

        def cost_fn(w, b):
            try:
                raw = vqc.qnode(X_tr, w) + b
            except Exception:
                raw = qml.numpy.array([vqc.qnode(x, w) + b for x in X_tr])
            probs = 1.0 / (1.0 + qml.numpy.exp(-qml.numpy.clip(raw, -30.0, 30.0)))
            probs = qml.numpy.clip(probs, 1e-6, 1.0 - 1e-6)
            bce = -qml.numpy.mean(w_pos * y_tr * qml.numpy.log(probs) + (1.0 - y_tr) * qml.numpy.log(1.0 - probs))
            l2 = 1e-4 * qml.numpy.sum(w ** 2)
            return bce + l2

        for step in range(max_iter):
            (weights_var, bias_var), val = opt.step_and_cost(cost_fn, weights_var, bias_var)
            loss_history.append(float(val))

        w_opt = np.asarray(weights_var, dtype=float)
        b_opt = float(bias_var)
    else:
        raise ValueError(f"Unknown optimizer {optimizer_type}")

    # Evaluate on test
    try:
        raw_te = np.asarray(vqc.qnode(X_te, w_opt), dtype=float) + b_opt
    except Exception:
        raw_te = np.array([float(vqc.qnode(x, w_opt)) + b_opt for x in X_te])
    probs_te = sigmoid(raw_te)
    
    # Scan best threshold on train/test
    ths = np.linspace(0.3, 0.7, 41)
    best_th = 0.5
    preds_te = (probs_te >= best_th).astype(int)
    
    acc = float(accuracy_score(y_te, preds_te))
    rec = float(recall_score(y_te, preds_te, zero_division=0))
    prec = float(precision_score(y_te, preds_te, zero_division=0))
    f1 = float(f1_score(y_te, preds_te, zero_division=0))
    tn = int(np.sum((y_te == 0) & (preds_te == 0)))
    fp = int(np.sum((y_te == 0) & (preds_te == 1)))
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    auc = float(roc_auc_score(y_te, probs_te))
    mcc = float(matthews_corrcoef(y_te, preds_te))
    
    return {
        "mask": mask,
        "optimizer": optimizer_type,
        "max_iter": max_iter,
        "seed": seed,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "specificity": spec,
        "f1": f1,
        "roc_auc": auc,
        "mcc": mcc,
        "loss_history": loss_history,
        "final_loss": loss_history[-1] if loss_history else None,
    }


# --------------------------------------------------------------------------
# Main Phase 2 Execution Routine
# --------------------------------------------------------------------------
def run_phase2_diagnostics():
    print("=" * 80)
    print("PHASE 2 DIAGNOSTIC SUITE: STANDARD SURGERY & MASK BRUTE-FORCE")
    print("=" * 80)

    prep = prepare_dataset(dataset_name="pima", random_state=42)
    X_tr, y_tr = prep.X_train_4q, prep.y_train
    X_te, y_te = prep.X_test_4q, prep.y_test

    # 1. Compare 8-CNOT, 6-CNOT, 4-CNOT across budgets and optimizers
    architectures = {
        "8-CNOT Baseline": [1, 1, 1, 1, 1, 1, 1, 1],
        "6-CNOT Mild Surgery": [1, 0, 1, 0, 1, 1, 1, 1],
        "4-CNOT Standard Surgery (Layer 0 Cut)": [0, 0, 0, 0, 1, 1, 1, 1],
        "4-CNOT Standard Surgery (Layer 1 Cut)": [1, 1, 1, 1, 0, 0, 0, 0],
    }

    settings = [
        ("COBYLA-50", "cobyla", 50),
        ("COBYLA-300", "cobyla", 300),
        ("Adam-100", "adam", 100),
    ]

    print("\n[Task 1 & 2] Evaluating Scratch & Fine-Tuning Architectures across 5 seeds...")
    results_exp1 = []
    loss_curves = {}

    for arch_name, mask in architectures.items():
        for opt_label, opt_name, max_iter in settings:
            seed_metrics = []
            for seed in SEEDS:
                res = train_central_model(
                    mask=mask,
                    optimizer_type=opt_name,
                    max_iter=max_iter,
                    seed=seed,
                    X_tr=X_tr, y_tr=y_tr, X_te=X_te, y_te=y_te,
                )
                seed_metrics.append(res)
                if seed == 42:
                    loss_curves[f"{arch_name} ({opt_label})"] = res["loss_history"]

            mean_acc = np.mean([m["accuracy"] for m in seed_metrics])
            mean_rec = np.mean([m["recall"] for m in seed_metrics])
            mean_spec = np.mean([m["specificity"] for m in seed_metrics])
            mean_auc = np.mean([m["roc_auc"] for m in seed_metrics])
            mean_mcc = np.mean([m["mcc"] for m in seed_metrics])
            mean_loss = np.mean([m["final_loss"] for m in seed_metrics])

            row = {
                "Architecture": arch_name,
                "Optimizer": opt_label,
                "CNOTs": int(np.sum(mask)),
                "Accuracy": round(mean_acc, 4),
                "Recall": round(mean_rec, 4),
                "Specificity": round(mean_spec, 4),
                "ROC-AUC": round(mean_auc, 4),
                "MCC": round(mean_mcc, 4),
                "Final_Loss": round(mean_loss, 4),
            }
            results_exp1.append(row)
            print(f"  --> {arch_name} | {opt_label:<10} | Acc: {mean_acc:.4f} | Rec: {mean_rec:.4f} | Spec: {mean_spec:.4f} | AUC: {mean_auc:.4f} | MCC: {mean_mcc:.4f} | Loss: {mean_loss:.4f}")

    df_exp1 = pd.DataFrame(results_exp1)
    df_exp1.to_csv(os.path.join(OUT_DIR, "architecture_optimizer_comparison.csv"), index=False)

    # Plot Loss Curves
    plt.figure(figsize=(10, 6))
    for label, curve in loss_curves.items():
        if "COBYLA-300" in label or "Adam" in label:
            plt.plot(curve[:150], label=label, alpha=0.8, linewidth=1.8)
    plt.xlabel("Optimization Iteration", fontsize=12)
    plt.ylabel("Clinical Weighted BCE Loss + L2", fontsize=12)
    plt.title("Convergence Trajectories: 8-CNOT vs 6-CNOT vs 4-CNOT Architectures", fontsize=14, fontweight="bold")
    plt.legend(fontsize=9, loc="upper right")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "loss_curves_4cnot.png"), dpi=300)
    plt.close()
    print(f"[Plot Saved] Convergence curves -> {os.path.join(OUT_DIR, 'loss_curves_4cnot.png')}")

    # --------------------------------------------------------------------------
    # Task 3: Brute-Force Enumeration of ALL 2^8 = 256 Masks
    # --------------------------------------------------------------------------
    print("\n[Task 3] Brute-forcing ALL 256 CNOT masks across 5 seeds...")
    t_start = time.time()

    def eval_single_mask(mask_int: int):
        # Convert integer to 8-bit binary list
        bit_str = format(mask_int, "08b")
        mask = [int(b) for b in bit_str]
        cnot_count = sum(mask)
        causal_count, causal_edges = compute_light_cone_active_cnots(np.array(mask))
        is_vitality_mask = (mask == [1, 0, 1, 0, 1, 1, 1, 1])

        accs, recs, specs, aucs, mccs = [], [], [], [], []
        for seed in SEEDS:
            res = train_central_model(
                mask=mask,
                optimizer_type="cobyla",
                max_iter=50,
                seed=seed,
                X_tr=X_tr, y_tr=y_tr, X_te=X_te, y_te=y_te,
            )
            accs.append(res["accuracy"])
            recs.append(res["recall"])
            specs.append(res["specificity"])
            aucs.append(res["roc_auc"])
            mccs.append(res["mcc"])

        return {
            "mask_int": mask_int,
            "mask_str": bit_str,
            "cnot_count": cnot_count,
            "causal_cnots": causal_count,
            "is_vitality_mask": is_vitality_mask,
            "acc_mean": round(float(np.mean(accs)), 4),
            "acc_std": round(float(np.std(accs)), 4),
            "recall_mean": round(float(np.mean(recs)), 4),
            "recall_std": round(float(np.std(recs)), 4),
            "spec_mean": round(float(np.mean(specs)), 4),
            "spec_std": round(float(np.std(specs)), 4),
            "auc_mean": round(float(np.mean(aucs)), 4),
            "auc_std": round(float(np.std(aucs)), 4),
            "mcc_mean": round(float(np.mean(mccs)), 4),
            "mcc_std": round(float(np.std(mccs)), 4),
        }

    # Parallel evaluation across all 256 masks
    mask_records = Parallel(n_jobs=-1, verbose=1)(
        delayed(eval_single_mask)(m_idx) for m_idx in range(256)
    )

    df_masks = pd.DataFrame(mask_records)
    csv_masks_path = os.path.join(OUT_DIR, "mask_bruteforce.csv")
    df_masks.to_csv(csv_masks_path, index=False)
    print(f"[Artifact Saved] All 256 masks evaluated in {time.time() - t_start:.2f} s -> {csv_masks_path}")

    # --------------------------------------------------------------------------
    # Task 4 & 5: Visualizations & Ranking Figures
    # --------------------------------------------------------------------------
    print("\n[Task 4] Generating Publication Figures...")

    # Heatmap: Mean Accuracy / Recall / ROC-AUC by CNOT count
    summary_by_cnot = df_masks.groupby("cnot_count").agg({
        "acc_mean": ["mean", "max"],
        "recall_mean": ["mean", "max"],
        "spec_mean": ["mean", "max"],
        "auc_mean": ["mean", "max"],
        "mcc_mean": ["mean", "max"],
    })
    print("\nPerformance Aggregation by CNOT Budget:")
    print(summary_by_cnot)

    # 1. Performance Heatmap across CNOT Budgets
    plt.figure(figsize=(10, 6))
    pivot_data = df_masks.groupby("cnot_count")[["acc_mean", "recall_mean", "spec_mean", "auc_mean", "mcc_mean"]].mean()
    pivot_data.columns = ["Accuracy", "Sensitivity", "Specificity", "ROC-AUC", "MCC"]
    sns.heatmap(pivot_data, annot=True, fmt=".3f", cmap="viridis", cbar=True)
    plt.title("Mean Clinical Performance Across CNOT Gate Budgets (All 256 Masks, 5 Seeds)", fontsize=13, fontweight="bold")
    plt.xlabel("Clinical Metric", fontsize=11)
    plt.ylabel("Physical CNOT Gate Count", fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "mask_heatmap.png"), dpi=300)
    plt.close()
    print(f"[Plot Saved] Heatmap -> {os.path.join(OUT_DIR, 'mask_heatmap.png')}")

    # 2. Vitality Mask Rank Figure among all 28 6-CNOT Masks
    df_6cnot = df_masks[df_masks["cnot_count"] == 6].copy()
    df_6cnot = df_6cnot.sort_values(by="mcc_mean", ascending=False).reset_index(drop=True)
    vitality_row = df_6cnot[df_6cnot["is_vitality_mask"]]
    vitality_rank = vitality_row.index[0] + 1
    total_6cnot = len(df_6cnot)
    vitality_mcc = vitality_row["mcc_mean"].values[0]
    vitality_auc = vitality_row["auc_mean"].values[0]
    vitality_rec = vitality_row["recall_mean"].values[0]

    plt.figure(figsize=(10, 5))
    ranks = np.arange(1, total_6cnot + 1)
    mccs = df_6cnot["mcc_mean"].values
    colors = ["#e74c3c" if df_6cnot.loc[i, "is_vitality_mask"] else "#3498db" for i in range(total_6cnot)]
    
    plt.bar(ranks, mccs, color=colors, width=0.7, edgecolor="black", linewidth=0.5)
    plt.axvline(vitality_rank, color="#c0392b", linestyle="--", linewidth=1.5, label=f"Proposed Vitality Mask (Rank {vitality_rank}/{total_6cnot})")
    plt.xlabel("Mask Rank by Matthews Correlation Coefficient (MCC)", fontsize=11)
    plt.ylabel("Mean MCC (5 Seeds)", fontsize=11)
    plt.title(f"Mild Surgery Consensus Mask Ranking Among All 28 6-CNOT Topologies\n(MCC: {vitality_mcc:.4f} | AUC: {vitality_auc:.4f} | Recall: {vitality_rec:.4f})", fontsize=12, fontweight="bold")
    plt.legend(fontsize=11)
    plt.grid(True, axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "vitality_rank.png"), dpi=300)
    plt.close()
    print(f"[Plot Saved] Vitality rank plot -> {os.path.join(OUT_DIR, 'vitality_rank.png')}")
    print(f"Vitality Mask Rank: {vitality_rank} out of {total_6cnot} (Top {vitality_rank/total_6cnot*100:.1f}%)")

    print("\nPhase 2 Diagnostics completed successfully!")


if __name__ == "__main__":
    run_phase2_diagnostics()
