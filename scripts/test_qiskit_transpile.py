"""
Test Qiskit transpile optimization_level=3 on 4-qubit 2-layer circuit measuring qubit 0 only.
"""

from qiskit import QuantumCircuit, transpile
import numpy as np

qc = QuantumCircuit(4, 1)

# Feature encoding (AngleEmbedding Ry)
for q in range(4):
    qc.ry(0.5, q)

# Layer 0 rotations
for q in range(4):
    qc.rz(0.1, q)
    qc.ry(0.2, q)
    qc.rz(0.3, q)

# Layer 0 CNOTs: (0,1), (1,2), (2,3), (3,0)
qc.cx(0, 1)
qc.cx(1, 2)
qc.cx(2, 3)
qc.cx(3, 0)

# Layer 1 rotations
for q in range(4):
    qc.rz(0.4, q)
    qc.ry(0.5, q)
    qc.rz(0.6, q)

# Layer 1 CNOTs: (0,2), (1,3), (2,0), (3,1)
qc.cx(0, 2)
qc.cx(1, 3)
qc.cx(2, 0)
qc.cx(3, 1)

# Measurement on qubit 0 only
qc.measure(0, 0)

print("=== RAW QISKIT CIRCUIT ===")
print(f"Total operations: {len(qc.data)}")
print(f"CNOT count before transpile: {qc.count_ops().get('cx', 0)}")

# Run Qiskit transpile with optimization_level=3
qc_opt = transpile(qc, optimization_level=3)

print("\n=== TRANSPILED QISKIT CIRCUIT (optimization_level=3) ===")
print(f"Total operations: {len(qc_opt.data)}")
ops = qc_opt.count_ops()
print(f"Operations breakdown: {dict(ops)}")
print(f"CNOT (cx) count after transpile level 3: {ops.get('cx', 0)}")
print("\nActive gates in transpiled circuit:")
for instruction in qc_opt.data:
    q_indices = [qc_opt.find_bit(q).index for q in instruction.qubits]
    print(f"  {instruction.operation.name}({q_indices})")
