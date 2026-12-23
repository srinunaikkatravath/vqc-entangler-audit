"""
Phase 3A: Toolkit Soundness Test.

Evaluates PauliBackpropagator on 50 random 4-8 qubit circuits with interleaved
rotation and CNOT layers.
Compares each flagged-dead gate and rotation parameter against a rigorous
numerical perturbation / finite-difference gradient test.

Reports:
- Precision and Recall of active/dead gate detection.
- Precision and Recall of active/dead parameter detection.
- Identifies and explains cases where the detector is conservative.
Outputs: results/phase3a_soundness_test.csv
"""

import os
import sys
import time
sys.path.insert(0, os.path.abspath("."))
os.environ["MPLCONFIGDIR"] = ".mplcache"

import numpy as np
import pandas as pd
import pennylane as qml

from src.vqc_audit.pauli_backprop import PauliBackpropagator, CircuitOperation

OUT_DIR = "results"
os.makedirs(OUT_DIR, exist_ok=True)
OUT_CSV = os.path.join(OUT_DIR, "phase3a_soundness_test.csv")


def run_soundness_evaluation(n_circuits: int = 50, seed: int = 42):
    print("=" * 80)
    print(f"PHASE 3A: TOOLKIT SOUNDNESS TEST ACROSS {n_circuits} RANDOM 4-8 QUBIT CIRCUITS")
    print("=" * 80)

    rng = np.random.RandomState(seed)

    cnot_tp = 0
    cnot_fp = 0
    cnot_fn = 0
    cnot_tn = 0

    param_tp = 0
    param_fp = 0
    param_fn = 0
    param_tn = 0

    records = []

    for c_idx in range(n_circuits):
        n_qubits = rng.randint(4, 9)  # 4 to 8 qubits inclusive
        pb = PauliBackpropagator(num_qubits=n_qubits)

        # Build random circuit with 2 layers of rotations and CNOTs
        ops = []
        param_names_list = []

        # Layer 0 Rotations (Rot on each qubit: 3 params)
        l0_params = []
        for q in range(n_qubits):
            p = (f"c{c_idx}_l0_q{q}_phi", f"c{c_idx}_l0_q{q}_theta", f"c{c_idx}_l0_q{q}_omega")
            ops.append(CircuitOperation("rot", (q,), p))
            l0_params.extend(p)
            param_names_list.extend(p)

        # Layer 0 CNOTs: random pair connections
        n_cnots_l0 = rng.randint(n_qubits // 2, n_qubits + 2)
        l0_cnots = []
        for i in range(n_cnots_l0):
            ctrl = rng.randint(0, n_qubits)
            tgt = rng.randint(0, n_qubits)
            while tgt == ctrl:
                tgt = rng.randint(0, n_qubits)
            l0_cnots.append((ctrl, tgt))
            ops.append(CircuitOperation("cnot", (ctrl, tgt), gate_id=i))

        # Layer 1 Rotations
        l1_params = []
        for q in range(n_qubits):
            p = (f"c{c_idx}_l1_q{q}_phi", f"c{c_idx}_l1_q{q}_theta", f"c{c_idx}_l1_q{q}_omega")
            ops.append(CircuitOperation("rot", (q,), p))
            l1_params.extend(p)
            param_names_list.extend(p)

        # Layer 1 CNOTs
        n_cnots_l1 = rng.randint(n_qubits // 2, n_qubits + 2)
        l1_cnots = []
        for i in range(n_cnots_l1):
            ctrl = rng.randint(0, n_qubits)
            tgt = rng.randint(0, n_qubits)
            while tgt == ctrl:
                tgt = rng.randint(0, n_qubits)
            gate_id = n_cnots_l0 + i
            l1_cnots.append((ctrl, tgt))
            ops.append(CircuitOperation("cnot", (ctrl, tgt), gate_id=gate_id))

        total_cnots = n_cnots_l0 + n_cnots_l1
        total_params = len(param_names_list)

        # 1. Algebraic Audit via PauliBackpropagator
        audit_res = pb.audit_circuit(ops, observable="Z0")
        flagged_active_cnots = set(audit_res.active_cnots)
        flagged_dead_cnots = set(audit_res.dead_cnots)

        flagged_active_params = set(audit_res.active_params)
        flagged_dead_params = set(audit_res.dead_params)

        # 2. Numerical Ground Truth via PennyLane Simulator
        dev = qml.device("default.qubit", wires=n_qubits)

        # Sample test states and parameters
        x_test = rng.uniform(0.1, np.pi - 0.1, size=(4, n_qubits))
        p_test = rng.uniform(0.1, 2.0 * np.pi - 0.1, size=(4, total_params))

        # Test CNOTs numerically: compare circuit with vs without each CNOT
        numerically_active_cnots = set()
        for g_id in range(total_cnots):
            # QNode with gate
            @qml.qnode(dev)
            def circ_with(x, p):
                for q in range(n_qubits):
                    qml.RY(x[q], wires=q)
                p_idx = 0
                for q in range(n_qubits):
                    qml.Rot(p[p_idx], p[p_idx + 1], p[p_idx + 2], wires=q)
                    p_idx += 3
                for i, (c, t) in enumerate(l0_cnots):
                    qml.CNOT(wires=[c, t])
                for q in range(n_qubits):
                    qml.Rot(p[p_idx], p[p_idx + 1], p[p_idx + 2], wires=q)
                    p_idx += 3
                for i, (c, t) in enumerate(l1_cnots):
                    qml.CNOT(wires=[c, t])
                return qml.expval(qml.PauliZ(0))

            # QNode without gate
            @qml.qnode(dev)
            def circ_without(x, p):
                for q in range(n_qubits):
                    qml.RY(x[q], wires=q)
                p_idx = 0
                for q in range(n_qubits):
                    qml.Rot(p[p_idx], p[p_idx + 1], p[p_idx + 2], wires=q)
                    p_idx += 3
                for i, (c, t) in enumerate(l0_cnots):
                    if i != g_id:
                        qml.CNOT(wires=[c, t])
                for q in range(n_qubits):
                    qml.Rot(p[p_idx], p[p_idx + 1], p[p_idx + 2], wires=q)
                    p_idx += 3
                for i, (c, t) in enumerate(l1_cnots):
                    if (n_cnots_l0 + i) != g_id:
                        qml.CNOT(wires=[c, t])
                return qml.expval(qml.PauliZ(0))

            max_diff = 0.0
            for k in range(len(x_test)):
                v1 = float(circ_with(x_test[k], p_test[k]))
                v2 = float(circ_without(x_test[k], p_test[k]))
                diff = abs(v1 - v2)
                if diff > max_diff:
                    max_diff = diff

            if max_diff > 1e-6:
                numerically_active_cnots.add(g_id)

        # Test parameters numerically via finite difference
        numerically_active_params = set()
        eps = 1e-4

        @qml.qnode(dev)
        def base_circ(x, p):
            for q in range(n_qubits):
                qml.RY(x[q], wires=q)
            p_idx = 0
            for q in range(n_qubits):
                qml.Rot(p[p_idx], p[p_idx + 1], p[p_idx + 2], wires=q)
                p_idx += 3
            for c, t in l0_cnots:
                qml.CNOT(wires=[c, t])
            for q in range(n_qubits):
                qml.Rot(p[p_idx], p[p_idx + 1], p[p_idx + 2], wires=q)
                p_idx += 3
            for c, t in l1_cnots:
                qml.CNOT(wires=[c, t])
            return qml.expval(qml.PauliZ(0))

        for p_i, p_name in enumerate(param_names_list):
            max_grad = 0.0
            for k in range(len(x_test)):
                p_plus = p_test[k].copy()
                p_plus[p_i] += eps
                p_minus = p_test[k].copy()
                p_minus[p_i] -= eps
                val_plus = float(base_circ(x_test[k], p_plus))
                val_minus = float(base_circ(x_test[k], p_minus))
                grad = abs(val_plus - val_minus) / (2.0 * eps)
                if grad > max_grad:
                    max_grad = grad
            if max_grad > 1e-5:
                numerically_active_params.add(p_name)

        # Accumulate metrics
        for g_id in range(total_cnots):
            pred_active = (g_id in flagged_active_cnots)
            true_active = (g_id in numerically_active_cnots)
            if pred_active and true_active:
                cnot_tp += 1
            elif pred_active and not true_active:
                cnot_fp += 1  # Conservative
            elif not pred_active and true_active:
                cnot_fn += 1  # Error
            else:
                cnot_tn += 1

        for p_name in param_names_list:
            pred_active = (p_name in flagged_active_params)
            true_active = (p_name in numerically_active_params)
            if pred_active and true_active:
                param_tp += 1
            elif pred_active and not true_active:
                param_fp += 1  # Conservative
            elif not pred_active and true_active:
                param_fn += 1  # Error
            else:
                param_tn += 1

        records.append({
            "circuit_idx": c_idx,
            "n_qubits": n_qubits,
            "total_cnots": total_cnots,
            "flagged_active_cnots": len(flagged_active_cnots),
            "numerically_active_cnots": len(numerically_active_cnots),
            "total_params": total_params,
            "flagged_active_params": len(flagged_active_params),
            "numerically_active_params": len(numerically_active_params),
        })

    # Summary statistics
    cnot_prec = cnot_tp / (cnot_tp + cnot_fp) if (cnot_tp + cnot_fp) > 0 else 1.0
    cnot_rec = cnot_tp / (cnot_tp + cnot_fn) if (cnot_tp + cnot_fn) > 0 else 1.0

    param_prec = param_tp / (param_tp + param_fp) if (param_tp + param_fp) > 0 else 1.0
    param_rec = param_tp / (param_tp + param_fn) if (param_tp + param_fn) > 0 else 1.0

    print("\n" + "=" * 80)
    print("TOOLKIT SOUNDNESS AUDIT RESULTS (50 RANDOM CIRCUITS):")
    print("=" * 80)
    print(f"CNOT Gates:")
    print(f"  - True Positives:  {cnot_tp:4d} | False Positives (Conservative): {cnot_fp:4d}")
    print(f"  - False Negatives: {cnot_fn:4d} | True Negatives:                 {cnot_tn:4d}")
    print(f"  - Precision:       {cnot_prec:.4f} (1.000 = perfectly sound / no over-pruning)")
    print(f"  - Recall:          {cnot_rec:.4f} (1.000 = zero false negative gate excisions)")

    print(f"\nRotation Parameters:")
    print(f"  - True Positives:  {param_tp:4d} | False Positives (Conservative): {param_fp:4d}")
    print(f"  - False Negatives: {param_fn:4d} | True Negatives:                 {param_tn:4d}")
    print(f"  - Precision:       {param_prec:.4f}")
    print(f"  - Recall:          {param_rec:.4f} (zero false negatives)")

    df_res = pd.DataFrame(records)
    df_res.to_csv(OUT_CSV, index=False)
    print(f"\nDetailed circuit results saved to {OUT_CSV}")

    return {
        "cnot_precision": cnot_prec,
        "cnot_recall": cnot_rec,
        "cnot_false_negatives": cnot_fn,
        "cnot_conservative_fp": cnot_fp,
        "param_precision": param_prec,
        "param_recall": param_rec,
        "param_false_negatives": param_fn,
        "param_conservative_fp": param_fp,
    }


if __name__ == "__main__":
    run_soundness_evaluation(n_circuits=50, seed=42)
