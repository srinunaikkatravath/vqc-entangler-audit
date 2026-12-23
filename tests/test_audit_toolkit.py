"""
Unit tests for the VQC Audit Toolkit (src/vqc_audit).
"""

import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.abspath("."))
os.environ["MPLCONFIGDIR"] = ".mplcache"

from src.vqc_audit.pauli_backprop import (
    PauliBackpropagator,
    CircuitOperation,
    build_canonical_4q_vqc,
)
from src.vqc_audit.equivalence import (
    FunctionalEquivalenceDetector,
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


class TestPauliBackprop:
    def test_canonical_4q_z0_pruning(self):
        """Verify that on the canonical 8-CNOT circuit, Z0 readout prunes Edges 3, 5, 7."""
        pb = PauliBackpropagator(num_qubits=4)
        ops = build_canonical_4q_vqc()
        result = pb.audit_circuit(ops, observable="Z0")

        assert result.total_cnots == 8
        assert set(result.dead_cnots) == {3, 5, 7}
        assert set(result.active_cnots) == {0, 1, 2, 4, 6}
        assert result.cnot_pruning_ratio == 0.375
        assert not result.removes_nothing

    def test_all_z_readout_removes_nothing(self):
        """Verify that under All-Z symmetric readout, light-cone pruning removes no CNOTs."""
        pb = PauliBackpropagator(num_qubits=4)
        ops = build_canonical_4q_vqc()
        result = pb.audit_circuit(ops, observable="all_z")

        assert result.removes_no_cnots
        assert len(result.dead_cnots) == 0
        assert len(result.active_cnots) == 8
        assert result.cnot_pruning_ratio == 0.0

    def test_qubit_range_4_to_10(self):
        """Verify that PauliBackpropagator supports 4 to 10 qubits."""
        for nq in [4, 6, 8, 10]:
            pb = PauliBackpropagator(num_qubits=nq)
            # Create a simple chain of CNOTs
            ops = [CircuitOperation("cnot", (i, (i + 1) % nq), gate_id=i) for i in range(nq)]
            result = pb.audit_circuit(ops, observable="Z0")
            assert result.num_qubits == nq

        with pytest.raises(ValueError):
            PauliBackpropagator(num_qubits=3)
        with pytest.raises(ValueError):
            PauliBackpropagator(num_qubits=11)

    def test_rotation_parameter_pruning(self):
        """Verify that single-qubit rotations on identity wires have zero active parameters."""
        pb = PauliBackpropagator(num_qubits=4)
        # Place rotations on wire 1, but observable is strictly Z0
        ops = [
            CircuitOperation("rz", (1,), ("rz_1",)),
            CircuitOperation("ry", (1,), ("ry_1",)),
        ]
        result = pb.audit_circuit(ops, observable="Z0")
        assert "rz_1" in result.dead_params
        assert "ry_1" in result.dead_params


class TestFunctionalEquivalence:
    def test_equivalence_detection_small_suite(self):
        """Test equivalence detector on known dead gates."""
        detector = FunctionalEquivalenceDetector(num_qubits=4, n_samples=3, n_param_sets=2, seed=42)

        # Full circuit [1,1,1,1,1,1,1,1] vs pruning dead edge 7 [1,1,1,1,1,1,1,0]
        # and dead edge 5 [1,1,1,1,1,0,1,1]
        mask_full = [1, 1, 1, 1, 1, 1, 1, 1]
        mask_no7 = [1, 1, 1, 1, 1, 1, 1, 0]
        mask_no5 = [1, 1, 1, 1, 1, 0, 1, 1]
        # Active cut: cutting edge 1 (causal)
        mask_no1 = [1, 0, 1, 1, 1, 1, 1, 1]

        res = detector.detect_classes([mask_full, mask_no7, mask_no5, mask_no1])
        # mask_full, mask_no7, mask_no5 are functionally equivalent (Edge 5 and 7 are dead)
        # mask_no1 is functionally distinct (Edge 1 is causal)
        assert res["num_masks_evaluated"] == 4
        assert res["num_distinct_classes"] == 2


class TestPositiveControls:
    def test_xor_generation(self):
        X, y = generate_xor_data(n_samples=200, n_features=4, seed=42)
        assert X.shape == (200, 4)
        assert y.shape == (200,)
        assert np.all(X >= 0.0) and np.all(X <= np.pi)
        assert set(np.unique(y)).issubset({0, 1})
        # Check roughly balanced
        assert 0.35 < np.mean(y) < 0.65

    def test_k_parity_generation(self):
        X2, y2 = generate_k_parity_data(n_samples=200, k=2, n_features=4, seed=42)
        assert X2.shape == (200, 4)
        assert len(y2) == 200

        X3, y3 = generate_k_parity_data(n_samples=200, k=3, n_features=4, seed=42)
        assert X3.shape == (200, 4)
        assert len(y3) == 200

    def test_feature_interaction_generation(self):
        X, y = generate_feature_interaction_data(n_samples=200, n_features=4, seed=42)
        assert X.shape == (200, 4)
        assert len(y) == 200

    def test_suite_bundle(self):
        suite = get_positive_control_suite(n_samples=100, seed=42)
        assert "xor" in suite
        assert "parity_2" in suite
        assert "parity_3" in suite
        assert "feature_interaction" in suite


class TestStatistics:
    def test_tost_equivalent(self):
        # Differences tightly clustered around 0
        diffs = np.array([0.001, -0.002, 0.000, 0.003, -0.001, 0.002, -0.003, 0.001, 0.000, -0.001])
        res = tost_equivalence(diffs, margin=0.02)
        assert res["is_equivalent"] is True
        assert res["p_tost"] < 0.05

    def test_tost_not_equivalent(self):
        # Differences large (~ 0.08)
        diffs = np.array([0.08, 0.07, 0.09, 0.085, 0.075, 0.082, 0.078, 0.081, 0.083, 0.079])
        res = tost_equivalence(diffs, margin=0.02)
        assert res["is_equivalent"] is False
        assert res["p_tost"] > 0.05

    def test_paired_tests(self):
        a = np.array([0.80, 0.82, 0.81, 0.83, 0.85])
        b = np.array([0.75, 0.76, 0.77, 0.78, 0.79])
        res = paired_statistical_test(a, b)
        assert res["mean_diff"] > 0.0
        assert res["p_ttest"] < 0.05

    def test_holm_bonferroni(self):
        raw_p = [0.001, 0.04, 0.03, 0.50]
        adj_p = holm_bonferroni(raw_p)
        assert len(adj_p) == len(raw_p)
        # Should be strictly bounded in [0, 1]
        assert np.all(adj_p >= 0.0) and np.all(adj_p <= 1.0)
        # Adjusted p should be >= raw p
        assert np.all(adj_p >= np.array(raw_p))
