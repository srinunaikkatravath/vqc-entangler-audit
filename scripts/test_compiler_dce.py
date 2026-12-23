"""
Compiler Pass and Dead Gate Elimination Analysis (Task 8).
Tests whether standard compiler passes in PennyLane or Qiskit-style DAG passes
eliminate dead CNOTs (Edges 3, 5, 7) and dead rotation parameters.
"""

import os
os.environ["MPLCONFIGDIR"] = ".mplcache"
import pennylane as qml
import numpy as np

dev = qml.device("default.qubit", wires=4)

def circuit_fn(weights, x):
    qml.AngleEmbedding(x, wires=range(4), rotation="Y")
    # Layer 0
    for q in range(4):
        qml.Rot(*weights[0, q], wires=q)
    for c, t in [(0, 1), (1, 2), (2, 3), (3, 0)]:
        qml.CNOT(wires=[c, t])
    # Layer 1
    for q in range(4):
        qml.Rot(*weights[1, q], wires=q)
    for c, t in [(0, 2), (1, 3), (2, 0), (3, 1)]:
        qml.CNOT(wires=[c, t])
    return qml.expval(qml.PauliZ(0))

qnode = qml.QNode(circuit_fn, dev)
x = np.array([0.5, 1.2, 2.1, 0.8])
w = np.random.RandomState(42).uniform(0, 2 * np.pi, size=(2, 4, 3))

# 1. Inspect uncompiled tape
tape_raw = qml.workflow.construct_tape(qnode)(w, x)
print("=== 1. UNCOMPILED RAW CIRCUIT TAPE ===")
print(f"Total operations: {len(tape_raw.operations)}")
cnot_raw = [op for op in tape_raw.operations if op.name == "CNOT"]
print(f"Total CNOT count: {len(cnot_raw)}")
for i, op in enumerate(cnot_raw):
    print(f"  CNOT {i}: wires={op.wires.tolist()}")

# 2. Inspect PennyLane standard qml.compile
compiled_qnode = qml.compile(qnode)
tape_compiled = qml.workflow.construct_tape(compiled_qnode)(w, x)
print("\n=== 2. PENNYLANE qml.compile TAPE ===")
print(f"Total operations: {len(tape_compiled.operations)}")
cnot_compiled = [op for op in tape_compiled.operations if op.name == "CNOT"]
print(f"Total CNOT count after qml.compile: {len(cnot_compiled)}")
for i, op in enumerate(cnot_compiled):
    print(f"  CNOT {i}: wires={op.wires.tolist()}")

# 3. Causal DAG / Measurement-Aware Backward Pass (Dead Code Elimination)
print("\n=== 3. CAUSAL PAST (LIGHT-CONE) COMPILER PASS ===")
# Backwards from measured wires
measured_wires = set()
for m in tape_raw.measurements:
    measured_wires.update(m.wires.tolist())

print(f"Measured wires: {measured_wires}")

# Backwards reachability analysis
causal_wires = set(measured_wires)
retained_ops = []
for op in reversed(tape_raw.operations):
    op_wires = set(op.wires.tolist())
    # If operation affects causal wires
    if not op_wires.isdisjoint(causal_wires):
        retained_ops.append(op)
        causal_wires.update(op_wires)
    else:
        # Dead operation!
        pass

retained_ops.reverse()
cnot_retained = [op for op in retained_ops if op.name == "CNOT"]
print(f"Operations retained by Causal DCE Pass: {len(retained_ops)} (out of {len(tape_raw.operations)})")
print(f"CNOTs retained by Causal DCE Pass: {len(cnot_retained)} (out of {len(cnot_raw)})")
for i, op in enumerate(cnot_retained):
    print(f"  Retained CNOT {i}: wires={op.wires.tolist()}")
