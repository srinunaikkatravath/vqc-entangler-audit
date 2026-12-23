"""
Soundness Benchmark: Pauli-Level vs. DAG-Level Pruning Detectors.
Evaluates both detectors against numerical ground truth (finite-difference perturbation)
across 50 random circuits (4 to 8 qubits, 2 layers of Rotations and CNOTs).
Outputs: results/detector_soundness_comparison.csv
"""

import os
import sys
import numpy as np
import pandas as pd
import pennylane as qml

sys.path.insert(0, os.path.abspath("."))
os.environ["MPLCONFIGDIR"] = ".mplcache"

from src.vqc_audit.pauli_backprop import PauliBackpropagator, CircuitOperation

OUT_CSV = "results/detector_soundness_comparison.csv"


def dag_backward_pruning(n_qubits, ops, measured_qubit=0):
    """
    DAG ancestral reachability backward from measurement on measured_qubit.
    Traverses operations in reverse order, tracking active wires.
    """
    active_wires = {measured_qubit}
    dag_active_cnots = set()
    dag_active_params = set()

    for op in reversed(ops):
        if op.gate_type == "cnot":
            ctrl, tgt = op.wires
            if ctrl in active_wires or tgt in active_wires:
                dag_active_cnots.add(op.gate_id)
                active_wires.add(ctrl)
                active_wires.add(tgt)
        elif op.gate_type == "rot":
            q = op.wires[0]
            if q in active_wires:
                for p in op.param_names:
                    dag_active_params.add(p)

    return dag_active_cnots, dag_active_params


def run_detector_benchmark(n_circuits=50, seed=42):
    print("=" * 80)
    print(f"BENCHMARKING PAULI-LEVEL VS DAG-LEVEL DETECTORS ACROSS {n_circuits} CIRCUITS")
    print("=" * 80)

    rng = np.random.RandomState(seed)

    # Metrics accumulators
    # Positive = Active (causal), Negative = Dead (non-causal)
    pauli_tp = 0; pauli_fp = 0; pauli_fn = 0; pauli_tn = 0
    dag_tp = 0; dag_fp = 0; dag_fn = 0; dag_tn = 0

    pauli_p_tp = 0; pauli_p_fp = 0; pauli_p_fn = 0; pauli_p_tn = 0
    dag_p_tp = 0; dag_p_fp = 0; dag_p_fn = 0; dag_p_tn = 0

    records = []

    for c_idx in range(n_circuits):
        n_qubits = rng.randint(4, 9)
        pb = PauliBackpropagator(num_qubits=n_qubits)

        ops = []
        param_names = []

        # Layer 0 Rotations
        for q in range(n_qubits):
            p = (f"c{c_idx}_l0_q{q}_phi", f"c{c_idx}_l0_q{q}_theta", f"c{c_idx}_l0_q{q}_omega")
            ops.append(CircuitOperation("rot", (q,), p))
            param_names.extend(p)

        # Layer 0 CNOTs
        n_cnot0 = rng.randint(n_qubits // 2, n_qubits + 2)
        for i in range(n_cnot0):
            ctrl = rng.randint(0, n_qubits)
            tgt = rng.randint(0, n_qubits)
            while tgt == ctrl:
                tgt = rng.randint(0, n_qubits)
            ops.append(CircuitOperation("cnot", (ctrl, tgt), gate_id=i))

        # Layer 1 Rotations
        for q in range(n_qubits):
            p = (f"c{c_idx}_l1_q{q}_phi", f"c{c_idx}_l1_q{q}_theta", f"c{c_idx}_l1_q{q}_omega")
            ops.append(CircuitOperation("rot", (q,), p))
            param_names.extend(p)

        # Layer 1 CNOTs
        n_cnot1 = rng.randint(n_qubits // 2, n_qubits + 2)
        for i in range(n_cnot1):
            ctrl = rng.randint(0, n_qubits)
            tgt = rng.randint(0, n_qubits)
            while tgt == ctrl:
                tgt = rng.randint(0, n_qubits)
            ops.append(CircuitOperation("cnot", (ctrl, tgt), gate_id=n_cnot0 + i))

        total_cnots = n_cnot0 + n_cnot1
        total_params = len(param_names)

        # 1. Pauli-Level Detector
        pauli_res = pb.audit_circuit(ops, observable="Z0")
        pauli_active_cnots = set(pauli_res.active_cnots)
        pauli_active_params = set(pauli_res.active_params)

        # 2. DAG-Level Detector
        dag_active_cnots, dag_active_params = dag_backward_pruning(n_qubits, ops, measured_qubit=0)

        # 3. Numerical Ground Truth via PennyLane Simulator
        dev = qml.device("default.qubit", wires=n_qubits)
        x_samples = rng.uniform(0.1, np.pi - 0.1, size=(2, n_qubits))
        p_samples = rng.uniform(0.1, 2.0 * np.pi - 0.1, size=(2, total_params))

        # Test each CNOT numerically
        numerical_active_cnots = set()
        for gid in range(total_cnots):
            def make_circuit(omit_gid=None):
                @qml.qnode(dev)
                def qn(x_in, p_in):
                    for q in range(n_qubits):
                        qml.RY(x_in[q], wires=q)
                    p_offset = 0
                    for op in ops:
                        if op.gate_type == "rot":
                            q = op.wires[0]
                            qml.Rot(p_in[p_offset], p_in[p_offset+1], p_in[p_offset+2], wires=q)
                            p_offset += 3
                        elif op.gate_type == "cnot":
                            if op.gate_id != omit_gid:
                                qml.CNOT(wires=op.wires)
                    return qml.expval(qml.PauliZ(0))
                return qn

            qn_full = make_circuit(omit_gid=None)
            qn_omit = make_circuit(omit_gid=gid)

            is_active = False
            for s in range(2):
                val_full = float(qn_full(x_samples[s], p_samples[s]))
                val_omit = float(qn_omit(x_samples[s], p_samples[s]))
                if abs(val_full - val_omit) > 1e-5:
                    is_active = True
                    break
            if is_active:
                numerical_active_cnots.add(gid)

        # Accumulate CNOT metrics
        for gid in range(total_cnots):
            actual = (gid in numerical_active_cnots)
            pred_pauli = (gid in pauli_active_cnots)
            pred_dag = (gid in dag_active_cnots)

            if actual and pred_pauli: pauli_tp += 1
            elif not actual and pred_pauli: pauli_fp += 1
            elif actual and not pred_pauli: pauli_fn += 1
            else: pauli_tn += 1

            if actual and pred_dag: dag_tp += 1
            elif not actual and pred_dag: dag_fp += 1
            elif actual and not pred_dag: dag_fn += 1
            else: dag_tn += 1

        records.append({
            "circuit_idx": c_idx,
            "n_qubits": n_qubits,
            "total_cnots": total_cnots,
            "numerical_active": len(numerical_active_cnots),
            "pauli_active": len(pauli_active_cnots),
            "dag_active": len(dag_active_cnots),
        })

    df = pd.DataFrame(records)
    df.to_csv(OUT_CSV, index=False)

    # Compute Summary Stats
    def calc_metrics(tp, fp, fn, tn):
        prec = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 1.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 1.0
        acc = (tp + tn) / (tp + fp + fn + tn)
        return prec, rec, spec, acc

    p_prec, p_rec, p_spec, p_acc = calc_metrics(pauli_tp, pauli_fp, pauli_fn, pauli_tn)
    d_prec, d_rec, d_spec, d_acc = calc_metrics(dag_tp, dag_fp, dag_fn, dag_tn)

    print("\n" + "=" * 80)
    print("RESULTS SUMMARY (50 CIRCUITS, CNOT GATE CAUSALITY DETECTION)")
    print("=" * 80)
    print(f"Pauli-Level Detector:")
    print(f"  TP: {pauli_tp}, FP: {pauli_fp}, FN: {pauli_fn}, TN: {pauli_tn}")
    print(f"  Precision:   {p_prec:.4f}")
    print(f"  Recall:      {p_rec:.4f}")
    print(f"  Specificity: {p_spec:.4f}")
    print(f"  Accuracy:    {p_acc:.4f}")
    print(f"\nDAG-Level Detector:")
    print(f"  TP: {dag_tp}, FP: {dag_fp}, FN: {dag_fn}, TN: {dag_tn}")
    print(f"  Precision:   {d_prec:.4f}")
    print(f"  Recall:      {d_rec:.4f}")
    print(f"  Specificity: {d_spec:.4f}")
    print(f"  Accuracy:    {d_acc:.4f}")

    return {
        "pauli": {"precision": p_prec, "recall": p_rec, "specificity": p_spec, "accuracy": p_acc, "fp": pauli_fp, "fn": pauli_fn},
        "dag": {"precision": d_prec, "recall": d_rec, "specificity": d_spec, "accuracy": d_acc, "fp": dag_fp, "fn": dag_fn},
    }

if __name__ == "__main__":
    run_detector_benchmark(n_circuits=50, seed=42)
