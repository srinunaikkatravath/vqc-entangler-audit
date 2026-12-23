"""
Phase 2f Item 4: Pauli-Level vs Graph-Level Light Cone Comparison.
Compares:
1. Exact Pauli-string backward propagation (Heisenberg picture).
2. DAG ancestral pruning (graph-level connectivity backward from measure node).
3. Qiskit transpile(qc, optimization_level=3).
Evaluates on:
- Canonical 4-qubit, 2-layer 8-CNOT circuit
- 20 random 4-8 qubit circuits with circular/stride entangling layers
Reports average CNOTs removed by each method.
"""

import os
import sys
sys.path.insert(0, os.path.abspath("."))
os.environ["MPLCONFIGDIR"] = ".mplcache"

import numpy as np
import pandas as pd
from qiskit import QuantumCircuit, transpile
from qiskit.converters import circuit_to_dag

OUT_DIR = "results"
os.makedirs(OUT_DIR, exist_ok=True)

# Pauli propagation lookup for CNOT(control, target)
# Returns (new_P_ctrl, new_P_tgt)
CNOT_PAULI_BACKWARD = {
    ("I", "I"): ("I", "I"),
    ("I", "X"): ("I", "X"),
    ("I", "Y"): ("Z", "Y"),
    ("I", "Z"): ("Z", "Z"),
    ("X", "I"): ("X", "X"),
    ("X", "X"): ("X", "I"),
    ("X", "Y"): ("Y", "Z"),
    ("X", "Z"): ("Y", "Y"),
    ("Y", "I"): ("Y", "X"),
    ("Y", "X"): ("Y", "I"),
    ("Y", "Y"): ("X", "Z"),
    ("Y", "Z"): ("X", "Y"),
    ("Z", "I"): ("Z", "I"),
    ("Z", "X"): ("Z", "X"),
    ("Z", "Y"): ("I", "Y"),
    ("Z", "Z"): ("I", "Z"),  # Annihilation of control Z!
}


def pauli_backward_cnot_pruning(n_qubits, cnot_list, measured_qubit=0):
    """
    Simulate backward propagation of Pauli string from Z on measured_qubit.
    cnot_list is a list of (control, target) tuples in forward time execution order.
    Returns: list of active CNOT indices, number of pruned CNOTs.
    """
    # Backward time means reverse of cnot_list
    # Initial Pauli string at measurement:
    pauli_state = ["I"] * n_qubits
    pauli_state[measured_qubit] = "Z"

    active_cnots = []
    # Reverse execution order
    for idx in reversed(range(len(cnot_list))):
        ctrl, tgt = cnot_list[idx]
        pc = pauli_state[ctrl]
        pt = pauli_state[tgt]

        # Check if CNOT acts non-trivially on the Pauli string
        if pc == "I" and pt == "I":
            # Dead gate: operates on identity
            continue
        else:
            # Active gate: transforms observable
            new_pc, new_pt = CNOT_PAULI_BACKWARD[(pc, pt)]
            pauli_state[ctrl] = new_pc
            pauli_state[tgt] = new_pt
            active_cnots.append(idx)

    active_cnots = sorted(active_cnots)
    pruned_count = len(cnot_list) - len(active_cnots)
    return active_cnots, pruned_count


def dag_ancestral_pruning(n_qubits, cnot_list, measured_qubit=0):
    """
    Graph-level backward reachability from measure(measured_qubit).
    """
    qc = QuantumCircuit(n_qubits, 1)
    for q in range(n_qubits):
        qc.ry(0.5, q)
    for ctrl, tgt in cnot_list:
        qc.cx(ctrl, tgt)
    qc.measure(measured_qubit, 0)

    dag = circuit_to_dag(qc)
    measure_nodes = [node for node in dag.op_nodes() if node.op.name == "measure"]
    ancestors = set()
    for m in measure_nodes:
        ancestors.update(dag.ancestors(m))

    ancestor_cx = [node for node in ancestors if hasattr(node, "op") and node.op.name == "cx"]
    active_cx_count = len(ancestor_cx)
    pruned_count = len(cnot_list) - active_cx_count
    return active_cx_count, pruned_count


def qiskit_transpile_pruning(n_qubits, cnot_list, measured_qubit=0):
    """
    Standard Qiskit transpile(qc, optimization_level=3).
    """
    qc = QuantumCircuit(n_qubits, 1)
    for q in range(n_qubits):
        qc.ry(0.5, q)
    for ctrl, tgt in cnot_list:
        qc.cx(ctrl, tgt)
    qc.measure(measured_qubit, 0)

    qc_opt = transpile(qc, optimization_level=3)
    ops = qc_opt.count_ops()
    remaining_cx = ops.get("cx", 0)
    pruned_count = len(cnot_list) - remaining_cx
    return remaining_cx, pruned_count


def run_light_cone_comparison():
    print("=" * 80)
    print("PHASE 2f - ITEM 4: PAULI-LEVEL VS GRAPH-LEVEL LIGHT CONE COMPARISON")
    print("=" * 80)

    # 1. Canonical 4-Qubit, 2-Layer Circuit (8 CNOTs)
    canonical_cnots = [
        (0, 1), (1, 2), (2, 3), (3, 0),  # Layer 0
        (0, 2), (1, 3), (2, 0), (3, 1),  # Layer 1
    ]

    active_pauli, pruned_pauli = pauli_backward_cnot_pruning(4, canonical_cnots, measured_qubit=0)
    active_dag, pruned_dag = dag_ancestral_pruning(4, canonical_cnots, measured_qubit=0)
    rem_qiskit, pruned_qiskit = qiskit_transpile_pruning(4, canonical_cnots, measured_qubit=0)

    print("\n--- Canonical 4-Qubit 8-CNOT Circuit ---")
    print(f"  Total CNOTs: 8")
    print(f"  Pauli-Level Pruned CNOTs: {pruned_pauli} (Remaining: {len(active_pauli)}, Active: {active_pauli})")
    print(f"  DAG Ancestral Pruned CNOTs: {pruned_dag} (Remaining: {active_dag})")
    print(f"  Qiskit Level 3 Pruned CNOTs: {pruned_qiskit} (Remaining: {rem_qiskit})")

    # 2. Benchmark Suite of 20 Random 4-8 Qubit Stride Circuits
    print("\n--- Benchmark Suite: 20 Random 4-8 Qubit Stride/Ring Circuits ---")
    rng = np.random.RandomState(42)
    bench_records = []

    for trial in range(20):
        nq = rng.randint(4, 9)  # 4 to 8 qubits
        n_layers = rng.randint(2, 4)
        cnot_list = []
        for l in range(n_layers):
            stride = rng.randint(1, nq)
            for q in range(nq):
                cnot_list.append((q, (q + stride) % nq))

        n_cnots = len(cnot_list)
        m_q = 0  # measure wire 0

        _, p_pauli = pauli_backward_cnot_pruning(nq, cnot_list, measured_qubit=m_q)
        _, p_dag = dag_ancestral_pruning(nq, cnot_list, measured_qubit=m_q)
        _, p_qiskit = qiskit_transpile_pruning(nq, cnot_list, measured_qubit=m_q)

        bench_records.append({
            "circuit_id": trial,
            "n_qubits": nq,
            "n_layers": n_layers,
            "initial_cnots": n_cnots,
            "cnot_pruned_pauli": p_pauli,
            "cnot_pruned_dag": p_dag,
            "cnot_pruned_qiskit_opt3": p_qiskit,
            "pct_pruned_pauli": (p_pauli / n_cnots) * 100.0,
            "pct_pruned_dag": (p_dag / n_cnots) * 100.0,
            "pct_pruned_qiskit_opt3": (p_qiskit / n_cnots) * 100.0,
        })

    df = pd.DataFrame(bench_records)
    csv_path = os.path.join(OUT_DIR, "phase2f_light_cone_comparison.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nSaved benchmark results to {csv_path}")

    print("\n--- Summary Across 20 Random 4-8 Qubit Circuits ---")
    print(f"  Average Initial CNOTs:                {df['initial_cnots'].mean():.2f}")
    print(f"  Average CNOTs Pruned by Pauli-Level:  {df['cnot_pruned_pauli'].mean():.2f} ({df['pct_pruned_pauli'].mean():.1f}%)")
    print(f"  Average CNOTs Pruned by DAG Pruning:  {df['cnot_pruned_dag'].mean():.2f} ({df['pct_pruned_dag'].mean():.1f}%)")
    print(f"  Average CNOTs Pruned by Qiskit Opt 3: {df['cnot_pruned_qiskit_opt3'].mean():.2f} ({df['pct_pruned_qiskit_opt3'].mean():.1f}%)")


if __name__ == "__main__":
    run_light_cone_comparison()
