"""
Fast, analytically exact 4-qubit vectorized quantum simulator for Ring and Linear topologies.
Matches PennyLane default.qubit to machine precision (< 1e-14).
"""

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score

# Precompute CNOT permutations (16x16)
def _get_cnot_perm(ctrl, tgt):
    perm = np.zeros(16, dtype=int)
    for i in range(16):
        b = [(i >> (3 - q)) & 1 for q in range(4)]
        if b[ctrl] == 1:
            b[tgt] ^= 1
        perm[i] = sum(b[q] << (3 - q) for q in range(4))
    return perm

# Layer-0 CNOT edges (shared across topologies)
L0_CNOT_PAIRS = [(0, 1), (1, 2), (2, 3), (3, 0)]
# NOTE: fast_simulator.py uses Ring Layer-1 edges for Phase 4 benchmarking.
# For Stride-2 Layer-1 edges used in pauli_backprop.py, equivalence.py, and
# federated/circuit.py, see L1_STRIDE2_CNOT_PAIRS below.
L1_CNOT_PAIRS = [(0, 1), (1, 2), (2, 3), (3, 0)]
L1_STRIDE2_CNOT_PAIRS = [(0, 2), (1, 3), (2, 0), (3, 1)]

PERM_L0 = [_get_cnot_perm(c, t) for c, t in L0_CNOT_PAIRS]
PERM_L1 = [_get_cnot_perm(c, t) for c, t in L1_CNOT_PAIRS]

# Precompute Pauli-Z diagonals for 16-dim statevector
Z_DIAG = np.zeros((4, 16))
for q in range(4):
    for i in range(16):
        b = (i >> (3 - q)) & 1
        Z_DIAG[q, i] = 1.0 if b == 0 else -1.0

Z_ALL_DIAG = np.mean(Z_DIAG, axis=0) # (16,)
Z_0_DIAG = Z_DIAG[0]                # (16,)


def int_to_mask(mask_int):
    """Converts integer in [0, 255] to an 8-bit binary mask list."""
    return [(mask_int >> (7 - i)) & 1 for i in range(8)]


def mask_to_int(mask):
    """Converts 8-bit binary mask list to an integer in [0, 255]."""
    return sum(int(mask[i]) << (7 - i) for i in range(8))


def rot_matrix(p, t, w):
    """PennyLane Rot(phi, theta, omega) = RZ(omega) @ RY(theta) @ RZ(phi)."""
    c_t = np.cos(t / 2.0)
    s_t = np.sin(t / 2.0)
    return np.array([
        [c_t * np.exp(-0.5j * (p + w)), -s_t * np.exp(-0.5j * (w - p))],
        [s_t * np.exp(0.5j * (w - p)),   c_t * np.exp(0.5j * (p + w))]
    ], dtype=np.complex128)


def prepare_initial_state(X_enc):
    """Precompute input-encoded product states for N samples: (N, 16)."""
    c = np.cos(X_enc / 2.0)
    s = np.sin(X_enc / 2.0)
    q0 = np.stack([c[:, 0], s[:, 0]], axis=1)
    q1 = np.stack([c[:, 1], s[:, 1]], axis=1)
    q2 = np.stack([c[:, 2], s[:, 2]], axis=1)
    q3 = np.stack([c[:, 3], s[:, 3]], axis=1)
    psi_init = np.einsum('na,nb,nc,nd->nabcd', q0, q1, q2, q3).reshape(-1, 16)
    return psi_init.astype(np.complex128)


def evaluate_circuit(psi_init, params_flat, mask, readout="all_z"):
    """
    Simulate the 4-qubit circuit on a batch of initial states.
    psi_init: (N, 16)
    params_flat: (24,)
    mask: iterable of length 8 (binary)
    readout: 'all_z' or 'single_z0'
    Returns: expectation values of shape (N,)
    """
    p = params_flat.reshape(2, 4, 3)
    
    # Layer 0 Rotations
    u0 = [rot_matrix(*p[0, q]) for q in range(4)]
    U_rot0 = np.kron(np.kron(np.kron(u0[0], u0[1]), u0[2]), u0[3])
    psi = psi_init @ U_rot0.T
    
    # Layer 0 CNOTs
    for i in range(4):
        if mask[i]:
            psi = psi[:, PERM_L0[i]]
            
    # Layer 1 Rotations
    u1 = [rot_matrix(*p[1, q]) for q in range(4)]
    U_rot1 = np.kron(np.kron(np.kron(u1[0], u1[1]), u1[2]), u1[3])
    psi = psi @ U_rot1.T
    
    # Layer 1 CNOTs
    for i in range(4):
        if mask[4 + i]:
            psi = psi[:, PERM_L1[i]]
            
    probs = np.real(psi * np.conj(psi))
    diag = Z_ALL_DIAG if readout == "all_z" else Z_0_DIAG
    expz = probs @ diag
    return expz


def compute_loss(expz, y):
    """Binary cross entropy loss from Z expectation values."""
    p_pred = np.clip((1.0 - expz) / 2.0, 1e-7, 1.0 - 1e-7)
    return -np.mean(y * np.log(p_pred) + (1.0 - y) * np.log(1.0 - p_pred))


def fit_model(psi_train, y_train, mask, init_params, maxiter=250, readout="all_z"):
    """Fit quantum circuit using COBYLA optimizer."""
    def obj_fn(flat_p):
        expz = evaluate_circuit(psi_train, flat_p, mask, readout=readout)
        return compute_loss(expz, y_train)

    res = minimize(obj_fn, init_params, method="COBYLA", options={"maxiter": maxiter})
    return res.x, res.nfev


def predict_auc(psi_eval, y_eval, opt_params, mask, readout="all_z"):
    """Evaluate ROC-AUC on an evaluation set with fixed orientation p(y=1|x) = (1 - <Z>) / 2."""
    expz = evaluate_circuit(psi_eval, opt_params, mask, readout=readout)
    probs = (1.0 - expz) / 2.0
    return float(roc_auc_score(y_eval, probs))


def compute_logo_scores(psi_val, y_val, opt_params, active_mask, readout="all_z"):
    """
    Compute Leave-One-Gate-Out (LOGO) loss increase for each active gate.
    Returns: dict mapping edge_index -> delta_loss
    """
    baseline_expz = evaluate_circuit(psi_val, opt_params, active_mask, readout=readout)
    baseline_loss = compute_loss(baseline_expz, y_val)
    
    scores = {}
    for e in range(8):
        if active_mask[e] == 1:
            masked = list(active_mask)
            masked[e] = 0
            e_expz = evaluate_circuit(psi_val, opt_params, masked, readout=readout)
            e_loss = compute_loss(e_expz, y_val)
            scores[e] = float(e_loss - baseline_loss)
    return scores


def compute_fisher_scores(psi_val, y_val, opt_params, active_mask, readout="all_z", eps=1e-4):
    """
    Compute empirical Fisher information sensitivity for each active CNOT.
    Sum of squared per-sample loss gradients for rotation parameters adjacent to the CNOT.
    """
    N = len(y_val)
    expz_base = evaluate_circuit(psi_val, opt_params, active_mask, readout=readout)
    p_base = np.clip((1.0 - expz_base) / 2.0, 1e-7, 1.0 - 1e-7)
    
    # Edge incident parameter indices:
    # Layer 0: CNOT (c, t) is adjacent to L0 wire c rot (c*3 .. c*3+2) and wire t rot (t*3 .. t*3+2)
    # Layer 1: CNOT (c, t) is adjacent to L1 wire c rot (12+c*3 .. 12+c*3+2) and wire t rot (12+t*3 .. 12+t*3+2)
    def get_incident_params(edge_idx):
        layer = 0 if edge_idx < 4 else 1
        pos = edge_idx % 4
        c, t = L0_CNOT_PAIRS[pos]
        offset = layer * 12
        p_c = [offset + c * 3 + k for k in range(3)]
        p_t = [offset + t * 3 + k for k in range(3)]
        return p_c + p_t

    # Compute numerical gradients for all 24 parameters on validation samples
    grad_samples = np.zeros((N, 24))
    for j in range(24):
        p_plus = opt_params.copy()
        p_minus = opt_params.copy()
        p_plus[j] += eps
        p_minus[j] -= eps
        
        ez_p = evaluate_circuit(psi_val, p_plus, active_mask, readout=readout)
        ez_m = evaluate_circuit(psi_val, p_minus, active_mask, readout=readout)
        
        prob_p = np.clip((1.0 - ez_p) / 2.0, 1e-7, 1.0 - 1e-7)
        prob_m = np.clip((1.0 - ez_m) / 2.0, 1e-7, 1.0 - 1e-7)
        
        loss_p = -(y_val * np.log(prob_p) + (1.0 - y_val) * np.log(1.0 - prob_p))
        loss_m = -(y_val * np.log(prob_m) + (1.0 - y_val) * np.log(1.0 - prob_m))
        
        grad_samples[:, j] = (loss_p - loss_m) / (2.0 * eps)
        
    fisher_diag = np.mean(grad_samples ** 2, axis=0) # (24,)
    
    scores = {}
    for e in range(8):
        if active_mask[e] == 1:
            inc = get_incident_params(e)
            scores[e] = float(np.sum(fisher_diag[inc]))
    return scores


def compute_vitality_scores(init_params, opt_params, active_mask):
    """
    Compute magnitude-based vitality score: ||theta^*_incident - theta^0_incident||_2.
    """
    def get_incident_params(edge_idx):
        layer = 0 if edge_idx < 4 else 1
        pos = edge_idx % 4
        c, t = L0_CNOT_PAIRS[pos]
        offset = layer * 12
        p_c = [offset + c * 3 + k for k in range(3)]
        p_t = [offset + t * 3 + k for k in range(3)]
        return p_c + p_t

    scores = {}
    for e in range(8):
        if active_mask[e] == 1:
            inc = get_incident_params(e)
            diff = opt_params[inc] - init_params[inc]
            scores[e] = float(np.linalg.norm(diff))
    return scores
