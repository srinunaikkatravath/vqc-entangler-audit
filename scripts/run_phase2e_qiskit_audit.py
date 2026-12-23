"""
Phase 2e Item 5: Qiskit Transpiler Evaluation & Status Update.
Evaluates Qiskit 2.6.2 transpile(qc, optimization_level=0, 1, 2, 3) on the
4-qubit, 2-layer circuit when measuring qubit 0 only.
Tests:
1. Standard transpile across optimization levels 0, 1, 2, 3.
2. Causal cone analysis / DAG dead-code elimination.
3. Documents exact CNOT count and whether standard Qiskit transpile removes dead gates.
"""

import os
import sys
sys.path.insert(0, os.path.abspath("."))
os.environ["MPLCONFIGDIR"] = ".mplcache"

import pandas as pd
from qiskit import QuantumCircuit, transpile
from qiskit.converters import circuit_to_dag, dag_to_circuit

OUT_DIR = "results"
os.makedirs(OUT_DIR, exist_ok=True)


def build_test_circuit():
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

    # Measure qubit 0 only
    qc.measure(0, 0)
    return qc


def run_qiskit_audit():
    print("=" * 80)
    print("PHASE 2e - ITEM 5: QISKIT TRANSPILER LEVEL 0-3 AUDIT (QISKIT 2.6.2)")
    print("=" * 80)

    qc = build_test_circuit()
    raw_ops = qc.count_ops()
    print(f"Raw circuit: {len(qc.data)} operations | CNOT count: {raw_ops.get('cx', 0)}")

    results = []

    # Test optimization levels 0, 1, 2, 3
    for opt in [0, 1, 2, 3]:
        qc_opt = transpile(qc, optimization_level=opt)
        ops = qc_opt.count_ops()
        cnot_cnt = ops.get("cx", 0)
        total_ops = len(qc_opt.data)
        results.append({
            "pass_type": f"transpile_level_{opt}",
            "optimization_level": opt,
            "total_gates": total_ops,
            "cnot_count": cnot_cnt,
            "ops_breakdown": str(dict(ops)),
            "prunes_dead_cnots": cnot_cnt < 8
        })
        print(f"  Level {opt}: Total gates = {total_ops:2d} | CNOT (cx) = {cnot_cnt} | Breakdown = {dict(ops)}")

    # Test causal backward tracing from measurement on wire 0
    dag = circuit_to_dag(qc)
    measure_nodes = [node for node in dag.op_nodes() if node.op.name == "measure"]
    ancestors = set()
    for m_node in measure_nodes:
        ancestors.update(dag.ancestors(m_node))

    ancestor_ops = [node for node in ancestors if hasattr(node, "op")]
    causal_cnots = sum(1 for node in ancestor_ops if node.op.name == "cx")
    print(f"\nDAG Ancestral Causal Cone from wire 0 measurement:")
    print(f"  Total ancestral operations: {len(ancestor_ops)}")
    print(f"  Causal CNOTs reachable from wire 0 measurement: {causal_cnots}")

    results.append({
        "pass_type": "dag_ancestral_causal_cone",
        "optimization_level": "N/A",
        "total_gates": len(ancestor_ops),
        "cnot_count": causal_cnots,
        "ops_breakdown": f"ancestral ops: {len(ancestor_ops)}",
        "prunes_dead_cnots": causal_cnots < 8
    })

    df = pd.DataFrame(results)
    csv_path = os.path.join(OUT_DIR, "phase2e_qiskit_transpiler_audit.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nSaved Qiskit transpiler audit results to {csv_path}")


if __name__ == "__main__":
    run_qiskit_audit()
