import numpy as np
import pytest
from src.vqc_audit.fast_simulator import (
    prepare_initial_state,
    evaluate_circuit,
    fit_model,
    predict_auc,
    compute_logo_scores,
    compute_fisher_scores,
    compute_vitality_scores,
)
from scripts.test_sim_verify import qml_circuit

def test_fast_simulator_against_pennylane():
    rng = np.random.RandomState(42)
    X = rng.uniform(0, np.pi, size=(12, 4))
    params = rng.uniform(0, 2 * np.pi, size=(2, 4, 3))
    params_flat = params.flatten()
    mask = [1, 0, 1, 1, 0, 1, 1, 0]
    
    psi_init = prepare_initial_state(X)
    
    # 1. Compare All-Z
    ez_fast = evaluate_circuit(psi_init, params_flat, mask, readout="all_z")
    qml_res = qml_circuit(X, params, mask)
    ez_qml = np.mean(qml_res, axis=0)
    assert np.allclose(ez_fast, ez_qml, atol=1e-12)
    
    # 2. Compare Single-Z0
    ez_fast_0 = evaluate_circuit(psi_init, params_flat, mask, readout="single_z0")
    ez_qml_0 = qml_res[0]
    assert np.allclose(ez_fast_0, ez_qml_0, atol=1e-12)

def test_fast_simulator_scoring():
    rng = np.random.RandomState(123)
    X = rng.uniform(0, np.pi, size=(30, 4))
    y = rng.randint(0, 2, size=30)
    psi = prepare_initial_state(X)
    
    init_p = rng.uniform(0, 2 * np.pi, 24)
    mask = [1] * 8
    
    opt_p, nfev = fit_model(psi, y, mask, init_p, maxiter=20)
    assert len(opt_p) == 24
    assert nfev > 0
    
    auc = predict_auc(psi, y, opt_p, mask)
    assert 0.0 <= auc <= 1.0
    
    logo = compute_logo_scores(psi, y, opt_p, mask)
    assert len(logo) == 8
    
    fisher = compute_fisher_scores(psi, y, opt_p, mask)
    assert len(fisher) == 8
    
    vitality = compute_vitality_scores(init_p, opt_p, mask)
    assert len(vitality) == 8
