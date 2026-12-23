import sys, os
sys.path.insert(0, os.path.abspath("."))
import numpy as np
from src.vqc_audit.pauli_backprop import PauliBackpropagator, CircuitOperation

rng = np.random.RandomState(42)
target_circuit = None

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

    if c_idx == 26:
        target_circuit = (n_qubits, ops)
        break

n_qubits, ops = target_circuit
print(f"=== CIRCUIT 26 TRACE (n={n_qubits} qubits, {len(ops)} operations) ===")
pb = PauliBackpropagator(n_qubits)
current_state = ["I"] * n_qubits
current_state[0] = "Z"

print(f"Start from observable Z0: {''.join(current_state)}")
for idx in reversed(range(len(ops))):
    op = ops[idx]
    before_state = list(current_state)
    new_state, active, act_p, dead_p = pb.backpropagate_pauli(current_state, op)
    current_state = new_state
    if op.gate_type == "cnot":
        print(f"  Op [{idx:2d}] CNOT {op.gate_id:2d} wires {op.wires}: active={active} | {''.join(before_state)} -> {''.join(new_state)}")
    elif op.gate_type == "rot":
        print(f"  Op [{idx:2d}] Rot on wire {op.wires[0]}: active={active} | {''.join(before_state)} -> {''.join(new_state)}")
