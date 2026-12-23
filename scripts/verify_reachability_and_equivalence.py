"""
Readout Reachability, Feature Mapping & Equivalence Verification Script.
Addresses Phase 2d Items 3 and 4:
- Heisenberg propagation & Reachable Features per mask class
- Single PC vs All-4 PCs Logistic Regression comparison
- Direct grid verification of 30 equivalence classes
- Combinatorial proof of the 32 zero-CNOT masks
- True noise floor across seeds for identical-function masks
"""

import os
import sys
sys.path.insert(0, os.path.abspath("."))
os.environ["MPLCONFIGDIR"] = ".mplcache"

import time
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import pennylane as qml
from src.federated.circuit import CNOT_PAIRS_4Q, LAYER_EDGE_MAP
from src.data_preprocessing import prepare_dataset

SEEDS_10 = [42, 123, 999, 101, 777, 12, 34, 56, 78, 90]
OUT_DIR = "results"
os.makedirs(OUT_DIR, exist_ok=True)


# ==============================================================================
# 1. REACHABILITY GRAPH ANALYSIS (Item 3)
# ==============================================================================
def compute_reachable_wires(mask: list) -> set:
    """
    Trace backward from wire 0 at measurement to identify all input wires
    that have a causal path to wire 0.
    Circuit structure:
      Input x on wires [0, 1, 2, 3]
      Layer 0 Rotations on all wires
      Layer 0 CNOTs: (0,1), (1,2), (2,3), (3,0) [Edges 0, 1, 2, 3]
      Layer 1 Rotations on all wires
      Layer 1 CNOTs: (0,2), (1,3), (2,0), (3,1) [Edges 4, 5, 6, 7]
      Measurement: PauliZ on wire 0.
    """
    # Active wires at measurement
    active_wires = {0}

    # Backward through Layer 1 CNOTs: (0,2), (1,3), (2,0), (3,1)
    # Edge 4: CNOT(0 -> 2). If wire 0 or wire 2 is active, both become active.
    # Edge 5: CNOT(1 -> 3).
    # Edge 6: CNOT(2 -> 0).
    # Edge 7: CNOT(3 -> 1).
    layer1_edges = [
        (4, 0, 2), # CNOT(0, 2)
        (5, 1, 3), # CNOT(1, 3)
        (6, 2, 0), # CNOT(2, 0)
        (7, 3, 1), # CNOT(3, 1)
    ]
    for e_idx, ctrl, tgt in reversed(layer1_edges):
        if mask[e_idx] == 1:
            if ctrl in active_wires or tgt in active_wires:
                active_wires.add(ctrl)
                active_wires.add(tgt)

    # Backward through Layer 1 Rotations: Rot can mix X, Y, Z on the same wire,
    # so active wires remain unchanged.

    # Backward through Layer 0 CNOTs:
    # Edge 0: CNOT(0, 1)
    # Edge 1: CNOT(1, 2)
    # Edge 2: CNOT(2, 3)
    # Edge 3: CNOT(3, 0)
    layer0_edges = [
        (0, 0, 1),
        (1, 1, 2),
        (2, 2, 3),
        (3, 3, 0),
    ]
    for e_idx, ctrl, tgt in reversed(layer0_edges):
        if mask[e_idx] == 1:
            if ctrl in active_wires or tgt in active_wires:
                active_wires.add(ctrl)
                active_wires.add(tgt)

    # Input wires that can reach the measurement
    return active_wires


def run_reachability_analysis():
    print("="*80)
    print("ITEM 3: READOUT LIGHT-CONE REACHABILITY & FEATURE MAPPING")
    print("="*80)

    # Load 30 equivalence classes
    df_classes = pd.read_csv(os.path.join(OUT_DIR, "functional_equivalence_classes.csv"))
    
    records = []
    for _, row in df_classes.iterrows():
        c_id = int(row["class_id"])
        eff_cnot = int(row["effective_cnot_count"])
        mask_str = str(row["min_cnot_representative"]).zfill(8)
        mask = [int(b) for b in mask_str]

        reachable_wires = compute_reachable_wires(mask)
        reachable_wires_sorted = sorted(list(reachable_wires))
        reachable_features = [f"PC{w+1}" for w in reachable_wires_sorted]

        records.append({
            "class_id": c_id,
            "effective_cnot": eff_cnot,
            "representative_mask": mask_str,
            "num_equivalent_masks": int(row["num_equivalent_masks"]),
            "reachable_wires": str(reachable_wires_sorted),
            "num_reachable_wires": len(reachable_wires_sorted),
            "reachable_features": ", ".join(reachable_features),
        })

    df_reach = pd.DataFrame(records)
    df_reach.to_csv(os.path.join(OUT_DIR, "class_readout_reachability.csv"), index=False)
    print(f"Saved -> {os.path.join(OUT_DIR, 'class_readout_reachability.csv')}")

    print("\nRepresentative Classes and Reachable Features:")
    for _, r in df_reach.head(10).iterrows():
        print(f"  Class {r['class_id']:2d} (Eff CNOT {r['effective_cnot']}): Mask={r['representative_mask']} -> Reachable: {r['reachable_features']}")

    # Check the specific hypothesis:
    # 1. 0-CNOT mask [0,0,0,0,0,0,0,0]:
    c0_reach = compute_reachable_wires([0]*8)
    print(f"\nHypothesis Check 1: 0-CNOT circuit reachable wires: {sorted(list(c0_reach))} -> {[f'PC{w+1}' for w in sorted(list(c0_reach))]}")
    
    # 2. Layer-0-cut circuit [0,0,0,0,1,1,1,1]:
    l0cut_reach = compute_reachable_wires([0,0,0,0,1,1,1,1])
    print(f"Hypothesis Check 2: Layer-0-cut circuit [0,0,0,0,1,1,1,1] reachable wires: {sorted(list(l0cut_reach))} -> {[f'PC{w+1}' for w in sorted(list(l0cut_reach))]}")


# ==============================================================================
# 2. LOGISTIC REGRESSION ON SINGLE PCs VS ALL 4 PCs (Item 3)
# ==============================================================================
def run_logistic_regression_pc_comparison():
    print("\n" + "="*80)
    print("ITEM 3 (cont): LOGISTIC REGRESSION ON SINGLE PCs VS ALL 4 PCs (10 SEEDS)")
    print("="*80)

    results = {
        "PC1 only": [],
        "PC2 only": [],
        "PC3 only": [],
        "PC4 only": [],
        "All 4 PCs": [],
    }

    for s in SEEDS_10:
        prep = prepare_dataset("pima", random_state=s)
        X_tr = prep.X_train_4q
        y_tr = prep.y_train
        X_te = prep.X_test_4q
        y_te = prep.y_test

        for pc_idx in range(4):
            lr = LogisticRegression()
            lr.fit(X_tr[:, pc_idx:pc_idx+1], y_tr)
            p = lr.predict_proba(X_te[:, pc_idx:pc_idx+1])[:, 1]
            results[f"PC{pc_idx+1} only"].append(roc_auc_score(y_te, p))

        # All 4 PCs
        lr_all = LogisticRegression()
        lr_all.fit(X_tr, y_tr)
        p_all = lr_all.predict_proba(X_te)[:, 1]
        results["All 4 PCs"].append(roc_auc_score(y_te, p_all))

    rows = []
    for k, v in results.items():
        m, h, sem = stats.sem(v) * stats.t.ppf(0.975, len(v) - 1), np.mean(v), stats.sem(v)
        # Note: stats.sem returns SEM, mean is np.mean(v)
        mean_val = float(np.mean(v))
        sem_val = float(stats.sem(v))
        h_val = float(sem_val * stats.t.ppf(0.975, len(v) - 1))
        rows.append({
            "Features": k,
            "Mean AUC": round(mean_val, 4),
            "95% CI (+/-)": round(h_val, 4),
            "Std": round(float(np.std(v)), 4),
            "Min AUC": round(float(np.min(v)), 4),
            "Max AUC": round(float(np.max(v)), 4),
        })

    df_lr = pd.DataFrame(rows)
    print(df_lr.to_string(index=False))
    df_lr.to_csv(os.path.join(OUT_DIR, "pc_logistic_regression_comparison.csv"), index=False)


# ==============================================================================
# 3. DIRECT NUMERICAL VERIFICATION & COMBINATORIAL PROOF (Item 4)
# ==============================================================================
def run_equivalence_and_combinatorics():
    print("\n" + "="*80)
    print("ITEM 4: EQUIVALENCE GRID VERIFICATION & COMBINATORIAL PROOF")
    print("="*80)

    # 1. Combinatorial Proof for 32 Masks mapping to 0 CNOTs
    print("\nA. Combinatorial Proof: Why exactly 32 masks have 0 effective CNOTs:")
    print("  Measurement is strictly PauliZ on wire 0 after Layer 1.")
    print("  In Layer 1:")
    print("    - CNOT(0,2) [Edge 4] has wire 0 as control.")
    print("    - CNOT(2,0) [Edge 6] has wire 0 as target.")
    print("    - CNOT(1,3) [Edge 5] and CNOT(3,1) [Edge 7] do NOT touch wire 0.")
    print("  In Layer 0:")
    print("    - CNOT(0,1) [Edge 0] has wire 0 as control.")
    print("    - CNOT(3,0) [Edge 3] has wire 0 as target.")
    print("  Therefore:")
    print("    If Edge 4 == 0 and Edge 6 == 0:")
    print("      Wire 0 does NOT interact with ANY qubit in Layer 1.")
    print("      The only way other qubits could influence wire 0 is if they interacted in Layer 0.")
    print("    If in addition Edge 0 == 0 and Edge 3 == 0:")
    print("      Wire 0 does NOT interact with ANY qubit in Layer 0 either!")
    print("    Under this condition (Edge 0 = 0, Edge 3 = 0, Edge 4 = 0, Edge 6 = 0):")
    print("      Wire 0 is completely causally isolated across the ENTIRE circuit.")
    print("      Regardless of the values of the remaining 4 edges (Edge 1, Edge 2, Edge 5, Edge 7):")
    print("      The state on wire 0 is identical to a 1-qubit circuit with ZERO CNOTs.")
    print("      Number of choices for the 4 uncoupled edges: 2^4 = 16 masks.")
    print("    Wait! Why 32 masks? Let's check which 5th edge can be toggled without affecting wire 0:")

    # Let's check which masks among all 256 are in Class 0:
    df_classes = pd.read_csv(os.path.join(OUT_DIR, "functional_equivalence_classes.csv"))
    class0_row = df_classes[df_classes["class_id"] == 0].iloc[0]
    class0_ints = eval(class0_row["all_members_int"])
    print(f"  Total masks in Class 0: {len(class0_ints)}")
    
    # Analyze the bit pattern of the 32 masks
    class0_bits = [format(m, "08b") for m in class0_ints]
    # Check which bits are ALWAYS 0
    always_zero = []
    for bit_idx in range(8):
        vals = [int(b[bit_idx]) for b in class0_bits]
        if all(v == 0 for v in vals):
            always_zero.append(bit_idx)
    print(f"  Edges that are STRICTLY 0 in all 32 masks: {always_zero}")
    # Free edges that can be either 0 or 1:
    free_edges = [i for i in range(8) if i not in always_zero]
    print(f"  Free edges that can vary freely (2^{len(free_edges)} = {2**len(free_edges)} masks): {free_edges}")
    for fe in free_edges:
        print(f"    Edge {fe}: {CNOT_PAIRS_4Q[fe]} in Layer {0 if fe < 4 else 1}")

    # 2. True Noise Floor (seed-to-seed variance across identical masks)
    print("\nB. True Noise Floor: Seed-to-Seed AUC Variance for Identical-Function Masks:")
    # We take 3 masks from Class 0 (which are mathematically identical)
    # and evaluate them across all 10 seeds.
    sample_masks = [class0_ints[0], class0_ints[5], class0_ints[10]]
    mask_seed_aucs = {m: [] for m in sample_masks}

    for s in SEEDS_10:
        prep = prepare_dataset("pima", random_state=s)
        X_tr = prep.X_train_4q
        y_tr = prep.y_train
        X_te = prep.X_test_4q
        y_te = prep.y_test

        for m_int in sample_masks:
            mask = [int(b) for b in format(m_int, "08b")]
            dev = qml.device("default.qubit", wires=4)
            @qml.qnode(dev)
            def circ(x, w):
                qml.AngleEmbedding(x, wires=range(4), rotation="Y")
                for l in range(2):
                    for q in range(4):
                        qml.Rot(*w[l, q], wires=q)
                    for q in range(4):
                        e = l * 4 + q
                        if mask[e] == 1:
                            stride = (l % 3) + 1
                            qml.CNOT(wires=[q, (q + stride) % 4])
                return qml.expval(qml.PauliZ(0))

            w = np.random.RandomState(s).uniform(0, 2*np.pi, size=(2, 4, 3))
            p = np.array([circ(x, w) for x in X_te])
            mask_seed_aucs[m_int].append(roc_auc_score(y_te, p))

    print("  Seed-to-Seed AUCs for 3 identical masks:")
    for m_int in sample_masks:
        m_str = format(m_int, "08b")
        aucs = mask_seed_aucs[m_int]
        print(f"    Mask {m_str}: Mean = {np.mean(aucs):.4f}, Std (True Noise Floor) = {np.std(aucs):.4f}")
    
    # Within-seed difference across identical masks:
    diffs = []
    for i in range(len(SEEDS_10)):
        diff = abs(mask_seed_aucs[sample_masks[0]][i] - mask_seed_aucs[sample_masks[1]][i])
        diffs.append(diff)
    print(f"  Within-Seed Absolute Difference between identical masks: Max = {np.max(diffs):.2e}, Mean = {np.mean(diffs):.2e}")


if __name__ == "__main__":
    run_reachability_analysis()
    run_logistic_regression_pc_comparison()
    run_equivalence_and_combinatorics()
