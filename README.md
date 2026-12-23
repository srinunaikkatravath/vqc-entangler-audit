# vqc-entangler-audit

Reproducible audit toolkit, simulation scripts, unit tests, and frozen benchmark artifacts for studying **entangler pruning, backward causal light cones, optimizer budgets, and entanglement utility in Variational Quantum Classifiers (VQCs)**.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://python.org/)
[![PennyLane](https://img.shields.io/badge/PennyLane-0.45%2B-blueviolet?logo=pennylane)](https://pennylane.ai/)
[![Simulation Only](https://img.shields.io/badge/Evaluation-Simulation%20Only-lightgrey)](#methodological-disclosure)

---

## Key Capabilities

- **Backward Light-Cone & Pauli Audit (`src/vqc_audit/pauli_backprop.py`):** Exact Heisenberg-picture backward Pauli propagation and sound DAG reachability analysis for 4–10 qubit hardware-efficient ansatzes.
- **Fast Exact Statevector Simulator (`src/vqc_audit/fast_simulator.py`):** Vectorized 64-bit NumPy simulator matching PennyLane `default.qubit` to machine precision, with fixed ROC-AUC orientation `p(y=1|x) = (1 - <Z>)/2` (no test-label flipping).
- **Functional Equivalence Detection (`src/vqc_audit/equivalence.py`):** Groups binary CNOT masks into functionally equivalent classes across randomized inputs and parameters.
- **Statistical Validation (`src/vqc_audit/statistics.py`):** Paired Student's *t*-tests, Wilcoxon signed-rank tests, Holm-Bonferroni step-down correction, and TOST equivalence testing.
- **Compiler & Transpiler Benchmarks (`scripts/`):** Compares Qiskit transpilation (levels 0–3) against DAG reachability and single-branch Pauli back-propagation.
- **Traceable Frozen Artifacts (`results/` & `CLAIMS_LEDGER.md`):** Deterministic CSV outputs paired with automated verification tests (`tests/`).

---

## Repository Structure

```text
vqc-entangler-audit/
├── src/
│   ├── vqc_audit/        # Fast simulator, Pauli back-prop, equivalence, positive controls, statistics
│   └── federated/        # Exploratory 5-client federated pilot modules
├── scripts/              # Experiment, Qiskit transpiler audit, and verification scripts
├── tests/                # Unit, leakage, macro, and audit regression tests
├── data/                 # Public tabular benchmark datasets
├── configs/              # Experiment configurations
├── results/              # Frozen deterministic CSV benchmark outputs
├── CLAIMS_LEDGER.md      # Claim-to-artifact traceability ledger
├── AUDIT.md
├── REPORT.md
├── RESULTS_SUMMARY.md
├── Makefile
├── pyproject.toml
└── requirements.txt
```

---

## Topology & Evaluation Notes

- **Fixed ROC-AUC orientation:** `src/vqc_audit/fast_simulator.py::predict_auc()`, `scripts/run_phase3b_benchmark.py`, `scripts/check_convergence_robustness.py`, `scripts/run_phase2f_feature_routing.py`, and `scripts/time_phase4a_unit.py` use fixed probability orientation `p(y=1|x) = (1 - <Z>)/2` (or training-set-only sign fitting) without test-label flipping.
- **Explicit Layer-1 CNOT topologies:**
  - `src/vqc_audit/fast_simulator.py` (`L1_CNOT_PAIRS`) uses **Ring** Layer-1 edges: `[(0,1), (1,2), (2,3), (3,0)]`.
  - `src/vqc_audit/pauli_backprop.py`, `equivalence.py`, and `federated/circuit.py` (`L1_STRIDE2_CNOT_PAIRS`) use **Stride-2** Layer-1 edges: `[(0,2), (1,3), (2,0), (3,1)]`.
- Both contracts and fixed-orientation guarantees are enforced by `tests/test_audit_fixes.py`.

---

## Quickstart

```bash
# 1. Create virtual environment and install dependencies
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\python.exe -m pip install -r requirements.txt
# Linux/macOS:
# source .venv/bin/activate && pip install -r requirements.txt

# 2. Run the automated test suite
.venv/Scripts/python.exe -m pytest -q

# 3. Inspect Qiskit transpiler & Clifford audits
.venv/Scripts/python.exe scripts/run_phase2e_qiskit_audit.py
.venv/Scripts/python.exe scripts/verify_clifford_20circuits.py
```

---

## Methodological Disclosure

This repository contains **simulation-only** benchmarks (exact 64-bit statevector arithmetic via PennyLane `default.qubit` and NumPy). No physical quantum hardware results are included; `scripts/ibm_quantum_hardware.py` is provided solely as a future-work connection check.

---

## Authors

- **Katravath Srinu Naik** (`srinaka3@gmail.com`)
- **G. Murali** (`murali.cse@jntua.ac.in`)  
Department of Computer Science and Engineering, JNTUA College of Engineering Pulivendula
