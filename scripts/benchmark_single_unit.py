"""
Benchmark Timing Test: Single Unit Timing Measurement.

Times 1 single unit (1 seed, 1 quantum model, converged COBYLA training)
to compute the total run-time estimate before launching full sweeps.
"""

import os
import sys
import time
sys.path.insert(0, os.path.abspath("."))
os.environ["MPLCONFIGDIR"] = ".mplcache"

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import roc_auc_score
from scipy.optimize import minimize
import pennylane as qml

from scripts.screen_datasets import load_dataset_clean


def time_single_unit(dataset_id="ionosphere", maxiter=150, n_qubits=4, n_layers=2):
    print("=" * 80)
    print(f"TIMING SINGLE BENCHMARK UNIT: {dataset_id.upper()}")
    print(f"Config: {n_qubits} Qubits, {n_layers} Layers, COBYLA maxiter={maxiter}")
    print("=" * 80)

    # 1. Load data
    t0_data = time.time()
    X, y, domain = load_dataset_clean(dataset_id)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # Select top 4 features via MI
    if X_train_s.shape[1] > n_qubits:
        mi = mutual_info_classif(X_train_s, y_train, random_state=42)
        top_idx = np.argsort(mi)[-n_qubits:]
        X_train_q = X_train_s[:, top_idx]
        X_test_q = X_test_s[:, top_idx]
    else:
        X_train_q = X_train_s
        X_test_q = X_test_s

    # Subsample training data to max 200 samples if large (e.g. phoneme) for feasible simulation
    if len(X_train_q) > 200:
        sub_idx = np.random.RandomState(42).choice(len(X_train_q), 200, replace=False)
        X_train_q = X_train_q[sub_idx]
        y_train = y_train[sub_idx]

    # Map to [0, pi]
    X_train_enc = np.clip(np.arctan(X_train_q) + (np.pi / 2.0), 0.0, np.pi)
    X_test_enc = np.clip(np.arctan(X_test_q) + (np.pi / 2.0), 0.0, np.pi)

    # 2. Build PennyLane Ring-CNOT Circuit
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev)
    def circuit(inputs, params):
        for q in range(n_qubits):
            qml.RY(inputs[q], wires=q)
        for l in range(n_layers):
            for q in range(n_qubits):
                qml.Rot(params[l, q, 0], params[l, q, 1], params[l, q, 2], wires=q)
            for q in range(n_qubits):
                qml.CNOT(wires=[q, (q + 1) % n_qubits])
        return qml.expval(qml.PauliZ(0))

    # Loss function
    def cost_fn(flat_params):
        params = flat_params.reshape(n_layers, n_qubits, 3)
        preds = []
        for x in X_train_enc:
            expz = circuit(x, params)
            prob = (1.0 - expz) / 2.0
            prob = np.clip(prob, 1e-7, 1.0 - 1e-7)
            preds.append(prob)
        preds = np.array(preds)
        loss = -np.mean(y_train * np.log(preds) + (1.0 - y_train) * np.log(1.0 - preds))
        return loss

    init_params = np.random.RandomState(42).uniform(0.0, 2.0 * np.pi, size=n_layers * n_qubits * 3)

    # Time COBYLA optimization
    t_start = time.time()
    res = minimize(cost_fn, init_params, method="COBYLA", options={"maxiter": maxiter})
    t_opt = time.time() - t_start

    # Evaluate on test set
    opt_params = res.x.reshape(n_layers, n_qubits, 3)
    test_preds = []
    for x in X_test_enc:
        expz = circuit(x, opt_params)
        prob = (1.0 - expz) / 2.0
        test_preds.append(prob)
    test_preds = np.array(test_preds)
    test_auc = roc_auc_score(y_test, test_preds)

    print(f"Optimization finished in {t_opt:.2f} seconds.")
    print(f"COBYLA iterations: {res.nfev}, Final loss: {res.fun:.4f}, Test AUC: {test_auc:.4f}")
    return t_opt


if __name__ == "__main__":
    t_unit = time_single_unit(dataset_id="ionosphere", maxiter=150)
    print(f"\nMeasured Unit Runtime: {t_unit:.2f} seconds.")
