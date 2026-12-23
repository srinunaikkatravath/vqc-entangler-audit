"""
Phase 2d Unit Timing & Feasibility Benchmark Script.
Times one unit of each sweep to provide an exact total runtime estimate before launching.
"""

import os
import sys
sys.path.insert(0, os.path.abspath("."))
os.environ["MPLCONFIGDIR"] = ".mplcache"

import time
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, recall_score, accuracy_score
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

import pennylane as qml
from src.seed import set_all_seeds
from src.data_preprocessing import prepare_dataset, DATASET_CATALOG
from src.federated.circuit import FederatedVQC, sigmoid

DATASETS = ["pima", "breast_cancer", "heart"]
SEEDS_5 = [42, 123, 999, 101, 777]


# ------------------------------------------------------------------------------
# 1. Quantum Architecture Builders
# ------------------------------------------------------------------------------
def create_quantum_evaluator(arch_type: str, n_qubits: int, n_layers: int, use_cnots: bool):
    """
    arch_type:
      - 'single_z0': Current ansatz, measure Z0
      - 'mean_all_z': Measure 1/N sum_i Z_i
      - 'reupload_mean_z': Data re-uploading in every layer + 1/N sum_i Z_i
    """
    dev = qml.device("default.qubit", wires=n_qubits)

    if arch_type == "single_z0":
        @qml.qnode(dev)
        def circuit(x, weights):
            qml.AngleEmbedding(x, wires=range(n_qubits), rotation="Y")
            for l in range(n_layers):
                for q in range(n_qubits):
                    qml.Rot(*weights[l, q], wires=q)
                if use_cnots:
                    stride = (l % max(1, n_qubits - 1)) + 1
                    for q in range(n_qubits):
                        qml.CNOT(wires=[q, (q + stride) % n_qubits])
            return qml.expval(qml.PauliZ(0))

    elif arch_type == "mean_all_z":
        @qml.qnode(dev)
        def circuit(x, weights):
            qml.AngleEmbedding(x, wires=range(n_qubits), rotation="Y")
            for l in range(n_layers):
                for q in range(n_qubits):
                    qml.Rot(*weights[l, q], wires=q)
                if use_cnots:
                    stride = (l % max(1, n_qubits - 1)) + 1
                    for q in range(n_qubits):
                        qml.CNOT(wires=[q, (q + stride) % n_qubits])
            return [qml.expval(qml.PauliZ(q)) for q in range(n_qubits)]

    elif arch_type == "reupload_mean_z":
        @qml.qnode(dev)
        def circuit(x, weights):
            for l in range(n_layers):
                # Data re-uploading before each rotational block
                qml.AngleEmbedding(x, wires=range(n_qubits), rotation="Y")
                for q in range(n_qubits):
                    qml.Rot(*weights[l, q], wires=q)
                if use_cnots:
                    stride = (l % max(1, n_qubits - 1)) + 1
                    for q in range(n_qubits):
                        qml.CNOT(wires=[q, (q + stride) % n_qubits])
            return [qml.expval(qml.PauliZ(q)) for q in range(n_qubits)]

    return circuit


# ------------------------------------------------------------------------------
# 2. Timing Single Units
# ------------------------------------------------------------------------------
def time_single_units():
    print("="*80)
    print("PHASE 2d: TIMING BENCHMARK FOR A SINGLE UNIT OF EACH SWEEP")
    print("="*80)

    # Prepare Pima dataset
    prep = prepare_dataset("pima", random_state=42)
    X_tr_4q, y_tr = prep.X_train_4q, prep.y_train
    X_te_4q, y_te = prep.X_test_4q, prep.y_test
    X_tr_8q, X_te_8q = prep.X_train_full, prep.X_test_full
    w_pos = float(np.clip(np.sqrt(np.sum(y_tr == 0) / np.sum(y_tr == 1)), 1.0, 1.8))

    timings = {}

    # Test Unit 1: Classical Baselines (LR, XGBoost)
    t0 = time.time()
    lr = LogisticRegression()
    lr.fit(X_tr_4q, y_tr)
    _ = lr.predict_proba(X_te_4q)
    xgb = XGBClassifier(n_estimators=50, max_depth=3, eval_metric="logloss")
    xgb.fit(X_tr_4q, y_tr)
    _ = xgb.predict_proba(X_te_4q)
    timings["Classical (LR + XGB)"] = time.time() - t0

    # Test Unit 2: (a) Single Z0 (4 qubits, 2 layers, 100 COBYLA iters)
    from scipy.optimize import minimize
    def train_vqc(circ, n_q, n_l, is_mean, X_train, y_train, max_iter=50):
        w_shape = (n_l, n_q, 3)
        init_p = np.random.RandomState(42).uniform(0, 2*np.pi, size=n_l * n_q * 3 + 1)
        def cost(p):
            w = p[:-1].reshape(w_shape)
            b = p[-1]
            raw_out = circ(X_train.T, w) if hasattr(circ, "vectorized") else np.array([circ(x, w) for x in X_train])
            if is_mean:
                raw_mean = np.mean(raw_out, axis=1) + b
            else:
                raw_mean = raw_out + b
            pr = np.clip(1.0 / (1.0 + np.exp(-raw_mean)), 1e-6, 1.0 - 1e-6)
            return float(-np.mean(w_pos * y_train * np.log(pr) + (1 - y_train) * np.log(1 - pr)) + 1e-4 * np.sum(w**2))
        res = minimize(cost, init_p, method="COBYLA", options={"maxiter": max_iter})
        return res

    t0 = time.time()
    c_a0 = create_quantum_evaluator("single_z0", 4, 2, False)
    train_vqc(c_a0, 4, 2, False, X_tr_4q, y_tr, max_iter=50)
    timings["Arch (a) Single Z0 (0-CNOT)"] = time.time() - t0

    t0 = time.time()
    c_a1 = create_quantum_evaluator("single_z0", 4, 2, True)
    train_vqc(c_a1, 4, 2, False, X_tr_4q, y_tr, max_iter=50)
    timings["Arch (a) Single Z0 (Ring-CNOT)"] = time.time() - t0

    t0 = time.time()
    c_b0 = create_quantum_evaluator("mean_all_z", 4, 2, False)
    train_vqc(c_b0, 4, 2, True, X_tr_4q, y_tr, max_iter=50)
    timings["Arch (b) Mean All-Z (0-CNOT)"] = time.time() - t0

    t0 = time.time()
    c_c0 = create_quantum_evaluator("reupload_mean_z", 4, 2, True)
    train_vqc(c_c0, 4, 2, True, X_tr_4q, y_tr, max_iter=50)
    timings["Arch (c) Re-uploading Mean-Z (Ring-CNOT)"] = time.time() - t0

    t0 = time.time()
    c_d0 = create_quantum_evaluator("single_z0", 8, 2, True)
    train_vqc(c_d0, 8, 2, False, X_tr_8q, y_tr, max_iter=50)
    timings["Arch (d) 8-qubit Raw (Ring-CNOT)"] = time.time() - t0

    print("\nTIMING PER SINGLE UNIT (1 seed, 1 architecture, 50 COBYLA iters):")
    for k, v in timings.items():
        print(f"  {k:<40}: {v:.2f} s")

    # Calculate Total Estimate
    # Sweeps:
    # 3 datasets x 5 seeds x 4 architectures x 2 variants (0-CNOT vs Ring) = 120 quantum model fits
    avg_quantum_fit = np.mean(list(timings.values())[1:])
    total_est_seconds = 120 * avg_quantum_fit
    print(f"\nAverage quantum model fit time: {avg_quantum_fit:.2f} s")
    print(f"Total serial estimate (120 units across 5 seeds): {total_est_seconds / 60:.2f} minutes")
    print(f"Total parallel estimate (4 cores): {(total_est_seconds / 4) / 60:.2f} minutes (~{total_est_seconds / 240:.1f} min)")


if __name__ == "__main__":
    time_single_units()
