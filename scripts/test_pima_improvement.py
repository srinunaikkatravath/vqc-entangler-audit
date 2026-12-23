"""
Test script to optimize clinical loss, threshold calibration, and training budget on Pima Diabetes.
"""
import os
import sys
sys.path.insert(0, os.path.abspath("."))
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, balanced_accuracy_score

os.environ["MPLCONFIGDIR"] = os.path.abspath(".matplotlib")
os.makedirs(".matplotlib", exist_ok=True)

from src.data_preprocessing import prepare_dataset
from src.federated.non_iid import partition_dirichlet, inject_label_noise
from src.federated.circuit import FederatedVQC, sigmoid
from src.federated.client import HospitalClient
from src.federated.server import FederatedServer

def test_pima_run(alpha=0.5, noise=0.05, rounds=6, epochs=50, finetune=25, seed=42):
    prep = prepare_dataset("pima", random_state=seed)
    X_train_full = prep.X_train_4q
    y_train_full = prep.y_train
    X_test = prep.X_test_4q
    y_test = prep.y_test

    n_val = max(15, int(0.20 * len(y_train_full)))
    X_train = X_train_full[:-n_val]
    y_train = y_train_full[:-n_val]
    X_val = X_train_full[-n_val:]
    y_val = y_train_full[-n_val:]

    client_partitions = partition_dirichlet(X_train, y_train, K=5, alpha=alpha, random_state=seed)
    noisy_partitions = []
    for k, (X_k, y_k, idx_k) in enumerate(client_partitions):
        y_k_noisy = inject_label_noise(y_k, noise_rate=noise, random_state=seed + k)
        noisy_partitions.append((X_k, y_k_noisy, idx_k))

    print(f"Testing Pima (alpha={alpha}, noise={noise*100:.0f}%, rounds={rounds}, epochs={epochs})")
    
    # Run Baseline vs Mild Surgery vs Standard Surgery
    for mode in [None, "mild", "standard"]:
        server = FederatedServer(X_test, y_test, random_state=seed)
        clients = [
            HospitalClient(k, noisy_partitions[k][0], noisy_partitions[k][1], random_state=seed)
            for k in range(5)
        ]

        for r in range(rounds):
            current_surg = mode if (r == rounds - 1) else None
            payloads = []
            for k in range(5):
                clients[k].synchronize(
                    server.global_vqc.weights,
                    server.global_vqc.bias,
                    server.global_vqc.cnot_mask,
                    server.global_param_mask,
                )
                p = clients[k].train_local(
                    max_iter=epochs,
                    surgery_mode=current_surg,
                    finetune_epochs=finetune,
                )
                payloads.append(p)
            server.aggregate(payloads)

        # Calibrate threshold with Balanced Accuracy on validation set
        val_probs = server.global_vqc.predict_proba(X_val)[:, 1]
        best_score, best_th = -1.0, 0.5
        for th in np.linspace(0.30, 0.70, 41):
            preds = (val_probs >= th).astype(int)
            bacc = balanced_accuracy_score(y_val, preds)
            f1 = f1_score(y_val, preds, zero_division=0)
            rec = recall_score(y_val, preds, zero_division=0)
            # Require minimum recall of 0.60
            score = bacc + 0.5 * f1 if rec >= 0.55 else (bacc * 0.5)
            if score > best_score:
                best_score = score
                best_th = th
        server.global_vqc.threshold = float(best_th)

        test_probs = server.global_vqc.predict_proba(X_test)[:, 1]
        test_preds = (test_probs >= server.global_vqc.threshold).astype(int)

        acc = accuracy_score(y_test, test_preds)
        rec = recall_score(y_test, test_preds, zero_division=0)
        prec = precision_score(y_test, test_preds, zero_division=0)
        f1 = f1_score(y_test, test_preds, zero_division=0)
        auc = roc_auc_score(y_test, test_probs)

        name = "Baseline (8 CNOTs)" if mode is None else ("Mild Surgery (6 CNOTs)" if mode == "mild" else "Standard Surgery (4 CNOTs)")
        print(f"  {name:25s} | CNOTs: {server.global_vqc.active_cnot_count} | Acc: {acc:.4f} | Rec: {rec:.4f} | Prec: {prec:.4f} | F1: {f1:.4f} | AUC: {auc:.4f} | Th: {best_th:.2f}")

if __name__ == "__main__":
    test_pima_run()
