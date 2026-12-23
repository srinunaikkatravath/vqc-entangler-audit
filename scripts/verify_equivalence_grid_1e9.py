"""
Direct Grid Verification of 30 Equivalence Classes at tolerance 1e-9.
Tests all 256 masks across a grid of random inputs and parameters against
the canonical representative of each equivalence class.
Uses exact CNOT_PAIRS_4Q and LAYER_EDGE_MAP from circuit.py.
"""

import os
import sys
sys.path.insert(0, os.path.abspath("."))
os.environ["MPLCONFIGDIR"] = ".mplcache"

import numpy as np
import pandas as pd
import pennylane as qml
from src.federated.circuit import CNOT_PAIRS_4Q, LAYER_EDGE_MAP

dev = qml.device("default.qubit", wires=4)

def make_circuit(mask):
    @qml.qnode(dev)
    def circ(x, weights):
        qml.AngleEmbedding(x, wires=range(4), rotation="Y")
        for l in range(2):
            for i in range(4):
                qml.Rot(weights[l, i, 0], weights[l, i, 1], weights[l, i, 2], wires=i)
            for edge_idx in LAYER_EDGE_MAP[l]:
                if mask[edge_idx] == 1:
                    ctrl, tgt = CNOT_PAIRS_4Q[edge_idx]
                    qml.CNOT(wires=[ctrl, tgt])
        return qml.expval(qml.PauliZ(0))
    return circ

def run_grid_verification():
    print("="*80)
    print("VERIFYING 30 EQUIVALENCE CLASSES ON RANDOM GRID (TOLERANCE 1e-9)")
    print("="*80)

    df_classes = pd.read_csv("results/functional_equivalence_classes.csv")
    
    np.random.seed(42)
    X_grid = np.random.uniform(0, np.pi, size=(30, 4))
    W_grid = np.random.uniform(0, 2*np.pi, size=(5, 2, 4, 3))

    max_diff_across_all = 0.0
    failures = []
    class_max_diffs = {}

    for _, row in df_classes.iterrows():
        c_id = int(row["class_id"])
        rep_int = int(row["min_cnot_representative"])
        rep_mask = [int(b) for b in format(rep_int, "08b")]
        rep_circ = make_circuit(rep_mask)

        # Precompute canonical representative outputs
        rep_outputs = [rep_circ(X_grid, w) for w in W_grid]

        c_max = 0.0
        members = eval(row["all_members_int"])
        for m_int in members:
            m_mask = [int(b) for b in format(m_int, "08b")]
            m_circ = make_circuit(m_mask)
            
            for p_idx, w in enumerate(W_grid):
                m_out = m_circ(X_grid, w)
                diff = float(np.max(np.abs(m_out - rep_outputs[p_idx])))
                if diff > c_max:
                    c_max = diff
                if diff > max_diff_across_all:
                    max_diff_across_all = diff
                if diff > 1e-9:
                    failures.append((c_id, m_int, diff))
        class_max_diffs[c_id] = c_max

    print(f"Total masks checked: 256 across {len(df_classes)} classes.")
    print(f"Maximum absolute difference to class representative across entire grid: {max_diff_across_all:.2e}")
    if len(failures) == 0:
        print("RESULT: ALL 256 MASKS STRICTLY SATISFY EQUIVALENCE (max diff < 1e-9)!")
    else:
        print(f"FAILURES: {len(failures)} masks exceeded tolerance: {failures[:10]}")

    df_diffs = pd.DataFrame([{"class_id": k, "max_diff_to_rep": v} for k, v in class_max_diffs.items()])
    df_diffs.to_csv("results/equivalence_classes_grid_diffs.csv", index=False)

if __name__ == "__main__":
    run_grid_verification()
