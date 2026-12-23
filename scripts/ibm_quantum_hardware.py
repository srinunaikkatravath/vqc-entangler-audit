"""
IBM Quantum Hardware / Transmon Backend Interface (Demonstration / Future Work Hook).
NOTICE: All experimental findings reported in this research study are derived from
calibrated mixed-state depolarizing noise-model simulations (PennyLane default.mixed).
No real quantum hardware execution results are claimed or included in this manuscript.
This module is provided strictly as a reference interface for future on-device transmon deployment.
"""

import os
import sys

def check_ibm_quantum_access():
    print("=" * 70)
    print(" IBM Quantum Hardware Interface (Simulation-Only Status: Active)")
    print(" NOTE: All manuscript results are from noise simulations, not real QPUs.")
    print("=" * 70)

    token = os.environ.get("IBM_QUANTUM_TOKEN") or os.environ.get("IBMQ_API_KEY")

    try:
        import qiskit
        print(f"[Qiskit] Detected version: {qiskit.__version__}")
    except ImportError:
        print("[Notice] Qiskit is not installed in the local environment.")
        print("         To enable IBM Quantum hardware execution, install:")
        print("         pip install qiskit qiskit-ibm-runtime")
        print("         Continuing without blocking quantum research pipeline.")
        return

    if not token:
        print("[Notice] No IBM Quantum API token found in environment variables.")
        print("         (Checked: IBM_QUANTUM_TOKEN, IBMQ_API_KEY)")
        print("         To submit to IBM Quantum real quantum processors:")
        print("         1. Obtain an API token from https://quantum.ibm.com")
        print("         2. Set the environment variable: export IBM_QUANTUM_TOKEN='<your_token>'")
        print("         Non-blocking execution preserved.")
        return

    try:
        from qiskit_ibm_runtime import QiskitRuntimeService
        service = QiskitRuntimeService(channel="ibm_quantum", token=token)
        backends = service.backends()
        print(f"[IBM Quantum] Successfully authenticated! Available backends: {[b.name for b in backends]}")
    except Exception as e:
        print(f"[Notice] IBM Quantum connection attempted but returned: {e}")
        print("         Proceeding with NISQ noise simulations without blocking.")

if __name__ == "__main__":
    check_ibm_quantum_access()
