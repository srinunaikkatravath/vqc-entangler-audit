"""
Verification script for rotation-free 20-circuit benchmark family (Phase 2F).
Evaluates exactness of Pauli-string backward propagation on the Clifford family.
"""

import os
import sys
sys.path.insert(0, os.path.abspath("."))

import numpy as np
import pandas as pd
from scripts.run_phase2f_light_cone_comparison import pauli_backward_cnot_pruning
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator

def get_obs(nq, c_list):
    qc = QuantumCircuit(nq)
    for c, t in c_list:
        qc.cx(c, t)
    U = Operator(qc).data
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    I = np.eye(2, dtype=complex)
    obs = 1
    for q in reversed(range(nq)):
        obs = np.kron(obs, Z if q == 0 else I)
    return U.conj().T @ obs @ U

def run_clifford_check():
    rng = np.random.RandomState(42)
    circuits = []
    for trial in range(20):
        nq = int(rng.randint(4, 9))
        n_layers = int(rng.randint(2, 4))
        cnot_list = []
        for l in range(n_layers):
            stride = int(rng.randint(1, nq))
            for q in range(nq):
                cnot_list.append((q, (q + stride) % nq))
        circuits.append((nq, n_layers, cnot_list))

    records = []
    all_pruned_sound = True

    for trial, (nq, n_layers, cnot_list) in enumerate(circuits):
        active_pauli, pruned_count = pauli_backward_cnot_pruning(nq, cnot_list, 0)
        full_obs = get_obs(nq, cnot_list)
        active_cnots = [cnot_list[i] for i in active_pauli]
        active_obs = get_obs(nq, active_cnots)
        diff_all_pruned = float(np.max(np.abs(full_obs - active_obs)))
        
        # Check individual pruned gates: is ANY pruned gate active when removed alone?
        pruned_indices = [i for i in range(len(cnot_list)) if i not in active_pauli]
        false_negatives = 0
        for p_idx in pruned_indices:
            sub = [c for j, c in enumerate(cnot_list) if j != p_idx]
            sub_obs = get_obs(nq, sub)
            diff_single = float(np.max(np.abs(full_obs - sub_obs)))
            if diff_single > 1e-10:
                false_negatives += 1

        if diff_all_pruned > 1e-10 or false_negatives > 0:
            all_pruned_sound = False

        records.append({
            'circuit_id': trial,
            'nq': nq,
            'n_layers': n_layers,
            'initial_cnots': len(cnot_list),
            'active_pauli_count': len(active_pauli),
            'pruned_pauli_count': pruned_count,
            'diff_pruned_set': diff_all_pruned,
            'false_negatives': false_negatives,
            'is_sound': (diff_all_pruned < 1e-10 and false_negatives == 0)
        })

    df = pd.DataFrame(records)
    out_csv = "results/phase2f_rotation_free_clifford_check.csv"
    df.to_csv(out_csv, index=False)
    print(df.to_string())
    print("\nAll 20 circuits sound (0 False Negatives on Clifford family):", all_pruned_sound)
    return df

if __name__ == "__main__":
    run_clifford_check()
