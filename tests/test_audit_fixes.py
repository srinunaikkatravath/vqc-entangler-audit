"""Regression tests for AUC fixed orientation, static no-flip guards, and L1 topology contracts."""

import pathlib
import numpy as np
from sklearn.metrics import roc_auc_score
from src.vqc_audit.fast_simulator import (
    L1_CNOT_PAIRS,
    L1_STRIDE2_CNOT_PAIRS,
    Z_0_DIAG,
    Z_ALL_DIAG,
    _get_cnot_perm,
    evaluate_circuit,
    predict_auc,
    prepare_initial_state,
)


def _l1_diag(mask_l1, l1_pairs, base_diag):
    perms = [_get_cnot_perm(c, t) for c, t in l1_pairs]
    diag = base_diag.copy()
    for i in reversed(range(4)):
        if mask_l1[i]:
            diag = diag[perms[i]]
    return diag


def test_predict_auc_fixed_orientation_no_flip():
    """Reversed binary ranking must return AUC 0.0 (never flipped to 1.0)."""
    X = np.array([
        [0.0, 0.0, 0.0, 0.0],
        [0.1, 0.0, 0.0, 0.0],
        [np.pi - 0.1, 0.0, 0.0, 0.0],
        [np.pi, 0.0, 0.0, 0.0],
    ])
    psi = prepare_initial_state(X)
    zero_params = np.zeros(24)
    mask = [0] * 8

    assert predict_auc(psi, np.array([0, 0, 1, 1]), zero_params, mask, readout="single_z0") == 1.0
    assert predict_auc(psi, np.array([1, 1, 0, 0]), zero_params, mask, readout="single_z0") == 0.0


def test_predict_auc_matches_sklearn_fixed_orientation():
    rng = np.random.RandomState(42)
    X = rng.uniform(0.0, np.pi, size=(40, 4))
    y = rng.randint(0, 2, size=40)
    psi = prepare_initial_state(X)
    params = rng.uniform(0.0, 2.0 * np.pi, size=24)
    mask = [1] * 8

    for readout in ("all_z", "single_z0"):
        expz = evaluate_circuit(psi, params, mask, readout=readout)
        expected = float(roc_auc_score(y, (1.0 - expz) / 2.0))
        assert predict_auc(psi, y, params, mask, readout=readout) == expected


def test_no_test_label_auc_flip_in_fixed_scripts():
    targets = [
        "src/vqc_audit/fast_simulator.py",
        "scripts/run_phase3b_benchmark.py",
        "scripts/check_convergence_robustness.py",
        "scripts/time_phase4a_unit.py",
    ]
    for rel in targets:
        text = pathlib.Path(rel).read_text(encoding="utf-8")
        assert "max(auc, 1.0 - auc)" not in text, f"Found max(auc, 1.0 - auc) in {rel}"
        assert "if auc < 0.5:" not in text, f"Found 'if auc < 0.5:' in {rel}"

    p2f = pathlib.Path("scripts/run_phase2f_feature_routing.py").read_text(encoding="utf-8")
    assert "max(auc_0, 1.0 - auc_0)" not in p2f


def test_topology_contracts_ring_vs_stride2():
    """Verify exact operator differences between Ring L1 and Stride-2 L1."""
    # Ring L1 under all_z: every single L1 CNOT is active
    o_ring_all = _l1_diag([1, 1, 1, 1], L1_CNOT_PAIRS, Z_ALL_DIAG)
    for i in range(4):
        m = [1, 1, 1, 1]
        m[i] = 0
        assert np.max(np.abs(o_ring_all - _l1_diag(m, L1_CNOT_PAIRS, Z_ALL_DIAG))) >= 0.5

    # Stride-2 L1 under single_z0: e5 and e7 are inactive
    o_s2_z0 = _l1_diag([1, 1, 1, 1], L1_STRIDE2_CNOT_PAIRS, Z_0_DIAG)
    assert np.allclose(o_s2_z0, _l1_diag([1, 0, 1, 1], L1_STRIDE2_CNOT_PAIRS, Z_0_DIAG), atol=1e-15)
    assert np.allclose(o_s2_z0, _l1_diag([1, 1, 1, 0], L1_STRIDE2_CNOT_PAIRS, Z_0_DIAG), atol=1e-15)

    # Stride-2 L1 under all_z: e4 and e5 are conditionally redundant when e6 and e7 are active
    o_s2_all = _l1_diag([1, 1, 1, 1], L1_STRIDE2_CNOT_PAIRS, Z_ALL_DIAG)
    assert np.allclose(o_s2_all, _l1_diag([0, 0, 1, 1], L1_STRIDE2_CNOT_PAIRS, Z_ALL_DIAG), atol=1e-15)
    assert np.max(np.abs(_l1_diag([1, 1, 0, 1], L1_STRIDE2_CNOT_PAIRS, Z_ALL_DIAG) - _l1_diag([0, 1, 0, 1], L1_STRIDE2_CNOT_PAIRS, Z_ALL_DIAG))) == 0.5
