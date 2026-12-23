import sys, os
sys.path.insert(0, os.path.abspath("."))
from scripts.test_both_detectors import generate_random_circuit_spec, evaluate_circuit_soundness

spec = generate_random_circuit_spec(seed=126, n_qubits=6)
res = evaluate_circuit_soundness(spec)
fn_gates = res['fn_gates']
print("Circuit 26 Details:")
print("N qubits:", spec['n_qubits'])
print("CNOT operations:", spec['cnot_ops'])
print("False Negative gates:", fn_gates)
for fn in fn_gates:
    print(f"Gate index: {fn['gate_idx']}, Wires: {fn['wires']}, Delta: {fn['delta']:.6f}")
