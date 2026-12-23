import sys, os
sys.path.insert(0, os.path.abspath("."))
import numpy as np
from src.vqc_audit.pauli_backprop import PauliBackpropagator, CircuitOperation

rng = np.random.RandomState(42)
for c_idx in range(50):
    n_qubits = rng.randint(4, 9)
    ops = []
    param_names = []
    for q in range(n_qubits):
        p = (f"c{c_idx}_l0_q{q}_phi", f"c{c_idx}_l0_q{q}_theta", f"c{c_idx}_l0_q{q}_omega")
        ops.append(CircuitOperation("rot", (q,), p))
        param_names.extend(p)
    n_cnot0 = rng.randint(n_qubits // 2, n_qubits + 2)
    for i in range(n_cnot0):
        c = rng.randint(0, n_qubits); t = rng.randint(0, n_qubits)
        while t == c: t = rng.randint(0, n_qubits)
        ops.append(CircuitOperation("cnot", (c, t), gate_id=i))
    for q in range(n_qubits):
        p = (f"c{c_idx}_l1_q{q}_phi", f"c{c_idx}_l1_q{q}_theta", f"c{c_idx}_l1_q{q}_omega")
        ops.append(CircuitOperation("rot", (q,), p))
        param_names.extend(p)
    n_cnot1 = rng.randint(n_qubits // 2, n_qubits + 2)
    for i in range(n_cnot1):
        c = rng.randint(0, n_qubits); t = rng.randint(0, n_qubits)
        while t == c: t = rng.randint(0, n_qubits)
        ops.append(CircuitOperation("cnot", (c, t), gate_id=n_cnot0 + i))
    if c_idx == 26:
        print(f"=== TRUE BENCHMARK CIRCUIT 26 (n={n_qubits} qubits, {len(ops)} ops, {n_cnot0 + n_cnot1} CNOTs) ===")
        pb = PauliBackpropagator(n_qubits)
        current_state = ["I"] * n_qubits
        current_state[0] = "Z"
        print(f"Start Observable Z0: {''.join(current_state)}")
        for idx in reversed(range(len(ops))):
            op = ops[idx]
            before_state = list(current_state)
            new_state, active, act_p, dead_p = pb.backpropagate_pauli(current_state, op)
            current_state = new_state
            b_str = "".join(before_state)
            a_str = "".join(new_state)
            if op.gate_type == "cnot":
                print(f"  Op [{idx:2d}] CNOT {op.gate_id:2d} wires {op.wires}: active={active} | {b_str} -> {a_str}")
            elif op.gate_type == "rot" and active:
                print(f"  Op [{idx:2d}] Rot on wire {op.wires[0]}: active={active} | {b_str} -> {a_str}")
        break
    x = rng.uniform(0.1, np.pi - 0.1, size=(2, n_qubits))
    p = rng.uniform(0.1, 2.0 * np.pi - 0.1, size=(2, len(param_names)))
