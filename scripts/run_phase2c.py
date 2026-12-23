"""
Phase 2c Comprehensive Evidence Gathering Script
Executes all 9 tasks required for Phase 2c with strict reproducibility.
"""

import os
import sys
sys.path.insert(0, os.path.abspath("."))
import copy
import time
from typing import Dict, Any, List, Tuple
import numpy as np
import pandas as pd
from scipy import stats

os.environ["MPLCONFIGDIR"] = ".mplcache"

import pennylane as qml
from pennylane import numpy as pnp

from src.seed import set_all_seeds
from src.data_preprocessing import prepare_dataset
from src.federated.circuit import FederatedVQC, CNOT_PAIRS_4Q, LAYER_EDGE_MAP
from src.federated.pipeline import run_federated_training_loop
from src.config_loader import load_config

SEEDS = [42, 123, 999, 101, 777, 12, 34, 56, 78, 90]
OUT_DIR = "results"
os.makedirs(OUT_DIR, exist_ok=True)


def t_ci(data: List[float], confidence: float = 0.95) -> Tuple[float, float, float]:
    """Compute mean and t-based confidence interval half-width."""
    arr = np.array(data, dtype=float)
    n = len(arr)
    mean = float(np.mean(arr))
    if n <= 1:
        return mean, 0.0, 0.0
    sem = float(stats.sem(arr))
    h = sem * stats.t.ppf((1 + confidence) / 2, n - 1)
    return mean, h, sem


# ==============================================================================
# Task 1 & 5: Vitality Score Mechanics & Layer Selection (Centrally & Federated)
# ==============================================================================
def investigate_vitality():
    print("\n" + "="*80)
    print("TASK 1 & 5: VITALITY SCORE INVESTIGATION (CENTRAL VS FEDERATED)")
    print("="*80)

    # 1. At Initialization across 10 seeds
    init_results = []
    for s in SEEDS:
        vqc = FederatedVQC(random_state=s)
        vit = vqc.compute_layer_vitality_score()
        w0_mag = float(np.mean(np.abs(vqc.weights[0])))
        w1_mag = float(np.mean(np.abs(vqc.weights[1])))
        init_results.append({
            "seed": s,
            "L0_mag": w0_mag,
            "L1_mag": w1_mag,
            "L0_ent": vit[0]["entanglement"],
            "L1_ent": vit[1]["entanglement"],
            "L0_score": vit[0]["score"],
            "L1_score": vit[1]["score"],
            "picked_layer": 0 if vit[0]["score"] < vit[1]["score"] else 1
        })
    df_init = pd.DataFrame(init_results)
    print("Vitality at Random Initialization (Uncalibrated):")
    print(df_init.to_string(index=False))

    # 2. Check why dead parameters impact Layer 1 |theta|
    # Dead params in L1: Q0 (3), Q1 (3), Q2 omega (1), Q3 (3) = 10 dead params!
    # Active params in L1: Q2 phi, theta = 2 active params!
    print("\nLayer 1 Parameter Analysis:")
    # We will compute trained weights in Task 4 to see if L1 |theta| shrinks or stays flat.


# ==============================================================================
# Task 2: Functional Equivalence Classes & Parameter Light Cone
# ==============================================================================
def compute_functional_equivalence_and_params():
    print("\n" + "="*80)
    print("TASK 2: FUNCTIONAL EQUIVALENCE CLASSES & PARAMETER GRADIENTS")
    print("="*80)

    # A. Parameter Gradients (Analytical & Numerical)
    dev = qml.device("default.qubit", wires=4)

    @qml.qnode(dev, interface="autograd")
    def full_circuit(weights, x):
        qml.AngleEmbedding(x, wires=range(4), rotation="Y")
        # Layer 0
        for q in range(4):
            qml.Rot(weights[0, q, 0], weights[0, q, 1], weights[0, q, 2], wires=q)
        for c, t in [(0, 1), (1, 2), (2, 3), (3, 0)]:
            qml.CNOT(wires=[c, t])
        # Layer 1
        for q in range(4):
            qml.Rot(weights[1, q, 0], weights[1, q, 1], weights[1, q, 2], wires=q)
        for c, t in [(0, 2), (1, 3), (2, 0), (3, 1)]:
            qml.CNOT(wires=[c, t])
        return qml.expval(qml.PauliZ(0))

    grad_fn = qml.grad(full_circuit)
    rng = np.random.RandomState(42)
    max_grads = np.zeros((2, 4, 3))
    x_test = pnp.array([0.5, 1.2, 2.1, 0.8], requires_grad=False)

    for _ in range(10):
        w_raw = rng.uniform(0.1, 2 * np.pi - 0.1, size=(2, 4, 3))
        w = pnp.array(w_raw, requires_grad=True)
        g = np.array(grad_fn(w, x_test))
        max_grads = np.maximum(max_grads, np.abs(g))

    param_status = []
    param_names = ["phi", "theta", "omega"]
    for l in range(2):
        for q in range(4):
            for p in range(3):
                val = max_grads[l, q, p]
                is_active = (val > 1e-12)
                param_status.append({
                    "layer": l,
                    "qubit": q,
                    "param": param_names[p],
                    "max_abs_grad": val,
                    "status": "ACTIVE" if is_active else "DEAD (<1e-12)"
                })
    df_params = pd.DataFrame(param_status)
    print("\nParameter Gradient Audit (24 Rotation Angles):")
    print(df_params.to_string(index=False))

    n_active_params = int(df_params["status"].str.startswith("ACTIVE").sum())
    print(f"\nTotal Active Rotation Parameters: {n_active_params} / 24 (+ 1 bias = {n_active_params + 1} effective params)")

    # B. Functional Equivalence of all 256 Masks
    print("\nGrouping all 256 CNOT Masks into Functional Equivalence Classes...")
    # Evaluate across 15 distinct test points (x, weights)
    test_points = []
    for s in range(15):
        prng = np.random.RandomState(1000 + s)
        x_pt = prng.uniform(0, np.pi, size=4)
        w_pt = prng.uniform(0, 2 * np.pi, size=(2, 4, 3))
        test_points.append((x_pt, w_pt))

    @qml.qnode(dev)
    def masked_circuit(mask, weights, x):
        qml.AngleEmbedding(x, wires=range(4), rotation="Y")
        for q in range(4):
            qml.Rot(weights[0, q, 0], weights[0, q, 1], weights[0, q, 2], wires=q)
        for i, (c, t) in enumerate([(0, 1), (1, 2), (2, 3), (3, 0)]):
            if mask[i] == 1:
                qml.CNOT(wires=[c, t])
        for q in range(4):
            qml.Rot(weights[1, q, 0], weights[1, q, 1], weights[1, q, 2], wires=q)
        for i, (c, t) in enumerate([(0, 2), (1, 3), (2, 0), (3, 1)]):
            if mask[4 + i] == 1:
                qml.CNOT(wires=[c, t])
        return qml.expval(qml.PauliZ(0))

    mask_signatures = {}
    for m_int in range(256):
        bit_str = format(m_int, "08b")
        mask = [int(b) for b in bit_str]
        outputs = []
        for x_pt, w_pt in test_points:
            val = float(masked_circuit(mask, w_pt, x_pt))
            outputs.append(round(val, 8))
        sig = tuple(outputs)
        mask_signatures[m_int] = {
            "mask_int": m_int,
            "mask_str": bit_str,
            "mask": mask,
            "cnot_count": sum(mask),
            "signature": sig
        }

    # Group into equivalence classes
    classes = {}
    for m_int, info in mask_signatures.items():
        sig = info["signature"]
        if sig not in classes:
            classes[sig] = []
        classes[sig].append(info)

    print(f"Total Masks Evaluated: 256")
    print(f"Number of Distinct Functional Equivalence Classes: {len(classes)}")

    class_records = []
    for class_id, (sig, members) in enumerate(classes.items()):
        member_ints = [m["mask_int"] for m in members]
        member_strs = [m["mask_str"] for m in members]
        cnot_counts = [m["cnot_count"] for m in members]
        min_cnot = min(cnot_counts)
        rep = members[cnot_counts.index(min_cnot)]
        class_records.append({
            "class_id": class_id,
            "num_equivalent_masks": len(members),
            "min_cnot_representative": rep["mask_str"],
            "effective_cnot_count": min_cnot,
            "all_members_int": member_ints,
        })
    df_classes = pd.DataFrame(class_records)
    df_classes = df_classes.sort_values(by=["effective_cnot_count", "num_equivalent_masks"], ascending=[True, False]).reset_index(drop=True)
    df_classes["class_id"] = range(len(df_classes))
    df_classes.to_csv(os.path.join(OUT_DIR, "functional_equivalence_classes.csv"), index=False)
    print(f"\nSaved Equivalence Classes -> {os.path.join(OUT_DIR, 'functional_equivalence_classes.csv')}")
    print("\nSummary of Equivalence Classes by Effective CNOT Count:")
    summary_classes = df_classes.groupby("effective_cnot_count").agg(
        num_classes=("class_id", "count"),
        total_masks=("num_equivalent_masks", "sum")
    )
    print(summary_classes)

    return df_classes, classes, mask_signatures


if __name__ == "__main__":
    investigate_vitality()
    compute_functional_equivalence_and_params()
