"""
Calculates functional equivalence classes for all 256 CNOT masks of the Ring ansatz
under both All-Z and Single-Z0 readouts.
"""

import os, sys
sys.path.insert(0, os.path.abspath("."))
os.environ["MPLCONFIGDIR"] = ".mplcache"

import numpy as np
import pandas as pd
import pennylane as qml

num_qubits = 4
n_layers = 2
n_samples = 8
n_param_sets = 4

rng = np.random.RandomState(42)
test_inputs = rng.uniform(0.0, np.pi, size=(n_samples, num_qubits))
test_params = rng.uniform(0.0, 2.0 * np.pi, size=(n_param_sets, n_layers, num_qubits, 3))

dev = qml.device("default.qubit", wires=num_qubits)

l0_cnots = [(0, 1), (1, 2), (2, 3), (3, 0)]
l1_cnots = [(0, 1), (1, 2), (2, 3), (3, 0)]

@qml.qnode(dev)
def qnode_circuit(inputs, params, mask, readout):
    for q in range(num_qubits):
        qml.RY(inputs[q], wires=q)
    # Layer 0
    for q in range(num_qubits):
        qml.Rot(params[0, q, 0], params[0, q, 1], params[0, q, 2], wires=q)
    for i, (ctrl, tgt) in enumerate(l0_cnots):
        if mask[i] == 1:
            qml.CNOT(wires=[ctrl, tgt])
    # Layer 1
    for q in range(num_qubits):
        qml.Rot(params[1, q, 0], params[1, q, 1], params[1, q, 2], wires=q)
    for i, (ctrl, tgt) in enumerate(l1_cnots):
        if mask[4 + i] == 1:
            qml.CNOT(wires=[ctrl, tgt])
            
    if readout == "single_z0":
        return qml.expval(qml.PauliZ(0))
    else:
        return [qml.expval(qml.PauliZ(i)) for i in range(num_qubits)]


def compute_signatures(readout):
    signatures = []
    masks = []
    for b in range(256):
        m = [(b >> (7 - i)) & 1 for i in range(8)]
        masks.append(m)
        sig = []
        for x in test_inputs:
            for p in test_params:
                res = qnode_circuit(x, p, m, readout)
                if readout == "single_z0":
                    val = float(res)
                else:
                    val = float(np.mean(res))
                sig.append(val)
        signatures.append(sig)
    return masks, np.array(signatures)


for ro in ["all_z", "single_z0"]:
    masks, sigs = compute_signatures(ro)
    classes = []
    reps = []
    for idx in range(256):
        sig = sigs[idx]
        matched = False
        for c_id, rep in enumerate(reps):
            if np.max(np.abs(sig - rep)) < 1e-6:
                classes[c_id].append(idx)
                matched = True
                break
        if not matched:
            reps.append(sig)
            classes.append([idx])
            
    class_details = []
    for c_id, mems in enumerate(classes):
        m_masks = [masks[i] for i in mems]
        c_counts = [sum(m) for m in m_masks]
        min_idx = int(np.argmin(c_counts))
        can_mask = m_masks[min_idx]
        class_details.append({
            "class_id": c_id,
            "readout": ro,
            "size": len(mems),
            "effective_cnot_count": c_counts[min_idx],
            "canonical_mask": "".join(map(str, can_mask)),
            "member_mask_ints": mems
        })
    df_cls = pd.DataFrame(class_details)
    df_cls.to_csv(f"results/phase4a_equivalence_classes_{ro}.csv", index=False)
    print(f"Readout {ro}: {len(df_cls)} distinct functional classes out of 256 masks.")
    print(df_cls.groupby("effective_cnot_count")["class_id"].count())
