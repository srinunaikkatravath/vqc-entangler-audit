import sys, os
sys.path.insert(0, os.path.abspath("."))
from scripts.test_both_detectors import run_detector_benchmark

# Let's inspect where pauli_fn occurs
import numpy as np
import pennylane as qml
from src.vqc_audit.pauli_backprop import PauliBackpropagator, CircuitOperation

rng = np.random.RandomState(42)
for c_idx in range(50):
    n_qubits = rng.randint(4, 9)
    pb = PauliBackpropagator(n_qubits)
    ops = []
    param_names = []

    for q in range(n_qubits):
        p = (f"c{c_idx}_l0_q{q}_phi", f"c{c_idx}_l0_q{q}_theta", f"c{c_idx}_l0_q{q}_omega")
        ops.append(CircuitOperation("rot", (q,), p))
        param_names.extend(p)

    n_cnot0 = rng.randint(n_qubits // 2, n_qubits + 2)
    for i in range(n_cnot0):
        ctrl = rng.randint(0, n_qubits)
        tgt = rng.randint(0, n_qubits)
        while tgt == ctrl:
            tgt = rng.randint(0, n_qubits)
        ops.append(CircuitOperation("cnot", (ctrl, tgt), gate_id=i))

    for q in range(n_qubits):
        p = (f"c{c_idx}_l1_q{q}_phi", f"c{c_idx}_l1_q{q}_theta", f"c{c_idx}_l1_q{q}_omega")
        ops.append(CircuitOperation("rot", (q,), p))
        param_names.extend(p)

    n_cnot1 = rng.randint(n_qubits // 2, n_qubits + 2)
    for i in range(n_cnot1):
        ctrl = rng.randint(0, n_qubits)
        tgt = rng.randint(0, n_qubits)
        while tgt == ctrl:
            tgt = rng.randint(0, n_qubits)
        ops.append(CircuitOperation("cnot", (ctrl, tgt), gate_id=n_cnot0 + i))

    total_cnots = n_cnot0 + n_cnot1

    pauli_res = pb.audit_circuit(ops, observable="Z0")
    pauli_active_cnots = set(pauli_res.active_cnots)

    dev = qml.device("default.qubit", wires=n_qubits)
    x_samples = [rng.uniform(0, np.pi, size=n_qubits) for _ in range(2)]
    p_samples = [rng.uniform(0, 2*np.pi, size=len(param_names)) for _ in range(2)]

    numerical_active_cnots = set()
    cnot_ops = [op for op in ops if op.gate_type == "cnot"]
    for c_op in cnot_ops:
        gid = c_op.gate_id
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

        for s in range(2):
            val_full = float(qn_full(x_samples[s], p_samples[s]))
            val_omit = float(qn_omit(x_samples[s], p_samples[s]))
            if abs(val_full - val_omit) > 1e-5:
                numerical_active_cnots.add(gid)
                break

    for gid in range(total_cnots):
        actual = (gid in numerical_active_cnots)
        pred_pauli = (gid in pauli_active_cnots)
        if actual and not pred_pauli:
            c_op = [op for op in cnot_ops if op.gate_id == gid][0]
            val_full = float(qn_full(x_samples[0], p_samples[0]))
            val_omit = float(make_circuit(omit_gid=gid)(x_samples[0], p_samples[0]))
            delta = abs(val_full - val_omit)
            print(f"FOUND FALSE NEGATIVE at Circuit {c_idx}:")
            print(f"Gate {gid}: wires={c_op.wires}, delta={delta:.6f}")
