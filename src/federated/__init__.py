"""
Federated Layer-Wise Circuit Surgery for Resource-Aware Variational Quantum Classifiers.
Enables cross-silo collaborative learning across heterogeneous multi-hospital nodes
with non-IID Dirichlet partitions, clinical label noise, and surgery-aware aggregation.
"""

from src.seed import set_all_seeds
from src.federated.circuit import FederatedVQC, CNOT_PAIRS_4Q
from src.federated.non_iid import (
    partition_dirichlet,
    inject_label_noise,
    compute_demographic_parity_gap,
)
from src.federated.client import HospitalClient
from src.federated.server import FederatedServer
from src.federated.calibration import CalibratedVQC
from src.federated.dual_surrogate import FederatedDualSurrogate
from src.federated.pipeline import run_federated_benchmark

__all__ = [
    "set_all_seeds",
    "FederatedVQC",
    "CNOT_PAIRS_4Q",
    "partition_dirichlet",
    "inject_label_noise",
    "compute_demographic_parity_gap",
    "HospitalClient",
    "FederatedServer",
    "CalibratedVQC",
    "FederatedDualSurrogate",
    "run_federated_benchmark",
]
