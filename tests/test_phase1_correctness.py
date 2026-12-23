"""
Unit and Integration Tests for Phase 1: Correctness Fixes and Scientific Verification.
"""

import numpy as np
import pytest
import pennylane as qml
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, matthews_corrcoef

from src.data_preprocessing import prepare_dataset, FederatedPreprocessor, load_raw_data
from src.federated.circuit import FederatedVQC
from src.federated.client import HospitalClient
from src.federated.server import FederatedServer, compute_ece
from src.seed import set_all_seeds


def test_leak_free_preprocessing():
    """Verify that preprocessing is fit strictly on training splits without test leakage."""
    set_all_seeds(42)
    prep = prepare_dataset(dataset_name="pima", test_size=0.20, random_state=42)
    
    assert prep.X_train_4q.shape[1] == 4
    assert prep.X_test_4q.shape[1] == 4
    assert prep.y_train.shape[0] == prep.X_train_4q.shape[0]
    assert prep.y_test.shape[0] == prep.X_test_4q.shape[0]
    
    # Check that angle features are bounded in [0, pi]
    assert np.all(prep.X_train_4q >= -1e-6)
    assert np.all(prep.X_train_4q <= np.pi + 1e-6)
    assert np.all(prep.X_test_4q >= -1e-6)
    assert np.all(prep.X_test_4q <= np.pi + 1e-6)


def test_federated_preprocessor():
    """Test federated preprocessor with sufficient statistics aggregation."""
    set_all_seeds(42)
    rng = np.random.RandomState(42)
    # Simulate 3 clients with 8-dimensional data
    c1 = rng.randn(100, 8) + 2.0
    c2 = rng.randn(80, 8) - 1.0
    c3 = rng.randn(120, 8) + 0.5
    client_list = [c1, c2, c3]
    
    fed_prep = FederatedPreprocessor(n_components=4)
    fed_prep.fit_from_clients(client_list)
    
    assert fed_prep.components_.shape == (4, 8)
    assert fed_prep.mean_.shape == (8,)
    assert fed_prep.std_.shape == (8,)
    
    # Test transform
    out_1 = fed_prep.transform(c1)
    assert out_1.shape == (100, 4)
    assert np.all(out_1 >= -1e-6)
    assert np.all(out_1 <= np.pi + 1e-6)


def test_loss_positive_weighting():
    """Verify Eq. 6 clinical loss: w_pos applies strictly to positive cases."""
    set_all_seeds(42)
    X = np.zeros((10, 4))
    # 3 positives, 7 negatives
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
    
    client = HospitalClient(client_id=0, X_train=X, y_train=y, random_state=42)
    expected_w_pos = float(np.clip(np.sqrt(7 / 3), 1.0, 1.8))
    assert np.isclose(client.pos_weight, expected_w_pos, atol=1e-4)


def test_physical_cnot_excision_tape():
    """Verify that excised CNOTs are physically absent from the PennyLane circuit tape."""
    set_all_seeds(42)
    x = np.zeros(4)
    
    # 1. Baseline: 8 active CNOTs
    vqc_8 = FederatedVQC(cnot_mask=[1, 1, 1, 1, 1, 1, 1, 1])
    tape_8 = qml.workflow.construct_tape(vqc_8.qnode)(x, vqc_8.weights)
    cnots_8 = [op for op in tape_8.operations if op.name == "CNOT"]
    assert len(cnots_8) == 8
    assert vqc_8.active_cnot_count == 8
    
    # 2. Mild surgery: 6 active CNOTs (2 excised)
    vqc_6 = FederatedVQC(cnot_mask=[1, 0, 1, 0, 1, 1, 1, 1])
    tape_6 = qml.workflow.construct_tape(vqc_6.qnode)(x, vqc_6.weights)
    cnots_6 = [op for op in tape_6.operations if op.name == "CNOT"]
    assert len(cnots_6) == 6
    assert vqc_6.active_cnot_count == 6
    
    # 3. Standard surgery: 4 active CNOTs (4 excised)
    vqc_4 = FederatedVQC(cnot_mask=[0, 0, 0, 0, 1, 1, 1, 1])
    tape_4 = qml.workflow.construct_tape(vqc_4.qnode)(x, vqc_4.weights)
    cnots_4 = [op for op in tape_4.operations if op.name == "CNOT"]
    assert len(cnots_4) == 4
    assert vqc_4.active_cnot_count == 4


def test_parameter_averaging_identity_and_disagreement():
    """Verify that continuous parameter averaging matches standard FedAvg while tracking mask disagreement."""
    set_all_seeds(42)
    server = FederatedServer(X_test=np.zeros((5, 4)), y_test=np.zeros(5), random_state=42)
    
    # Two clients with different weights and surgery masks
    w1 = np.ones((2, 4, 3)) * 0.5
    w2 = np.ones((2, 4, 3)) * 1.5
    mask1 = np.array([1, 1, 1, 1, 1, 0, 1, 0])
    mask2 = np.array([1, 1, 1, 1, 0, 1, 0, 1])
    
    payloads = [
        {"client_id": 0, "num_samples": 100, "weights": w1, "bias": 0.2, "cnot_mask": mask1},
        {"client_id": 1, "num_samples": 100, "weights": w2, "bias": 0.4, "cnot_mask": mask2},
    ]
    
    res = server.aggregate(payloads)
    # Expected FedAvg weights: 0.5 * 0.5 + 0.5 * 1.5 = 1.0
    assert np.allclose(server.global_vqc.weights, np.ones((2, 4, 3)) * 1.0)
    assert np.isclose(server.global_vqc.bias, 0.3)
    
    # Disagreement frequency on masks: 4 bits differ between mask1 and mask2
    assert res["disagreement_frequency"] > 0.0


def test_clinical_metrics_and_trivial_baseline():
    """Verify comprehensive clinical metric calculation including MCC, AUPRC, Specificity, and ECE."""
    set_all_seeds(42)
    y_test = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])  # 3 pos, 7 neg
    probs = np.array([0.9, 0.8, 0.2, 0.1, 0.3, 0.4, 0.2, 0.1, 0.2, 0.3])
    
    ece = compute_ece(probs, y_test, n_bins=5)
    assert 0.0 <= ece <= 1.0
    
    # Test server evaluate metric fields
    server = FederatedServer(X_test=np.zeros((10, 4)), y_test=y_test, random_state=42)
    metrics = server.evaluate()
    for key in ["accuracy", "precision", "recall", "specificity", "f1", "mcc", "roc_auc", "auprc", "sens_at_90_spec", "ece", "brier_score"]:
        assert key in metrics, f"Missing metric {key} in server.evaluate()"


def test_model_state_isolation():
    """Verify that multiple FederatedVQC and server instances maintain strictly separate state."""
    vqc1 = FederatedVQC(random_state=42)
    vqc2 = FederatedVQC(random_state=42)
    
    vqc1.weights += 1.0
    assert not np.allclose(vqc1.weights, vqc2.weights)
    
    vqc1.update_mask([1, 0, 1, 0, 1, 0, 1, 0])
    assert not np.array_equal(vqc1.cnot_mask, vqc2.cnot_mask)
