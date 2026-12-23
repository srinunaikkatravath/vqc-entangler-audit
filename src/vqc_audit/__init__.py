"""
VQC Audit Toolkit.

A rigorous verification, diagnostic, and statistical evaluation package for
variational quantum circuits and quantum machine learning models.
"""

from src.vqc_audit.pauli_backprop import (
    PauliBackpropagator,
    CircuitOperation,
    LightConeAuditResult,
    build_canonical_4q_vqc,
)
from src.vqc_audit.equivalence import (
    FunctionalEquivalenceDetector,
    detect_functional_equivalence_classes,
)
from src.vqc_audit.positive_controls import (
    generate_xor_data,
    generate_k_parity_data,
    generate_feature_interaction_data,
    get_positive_control_suite,
)
from src.vqc_audit.statistics import (
    tost_equivalence,
    paired_statistical_test,
    holm_bonferroni,
)

__all__ = [
    "PauliBackpropagator",
    "CircuitOperation",
    "LightConeAuditResult",
    "build_canonical_4q_vqc",
    "FunctionalEquivalenceDetector",
    "detect_functional_equivalence_classes",
    "generate_xor_data",
    "generate_k_parity_data",
    "generate_feature_interaction_data",
    "get_positive_control_suite",
    "tost_equivalence",
    "paired_statistical_test",
    "holm_bonferroni",
]
