"""
Fast Vectorized Quantum Circuit Simulator for 6 and 8 Qubits.
Supports:
- Angle embedding Ry(arctan(x) + pi/2)
- Layer 0 and Layer 1 single-qubit rotations Rot(phi, theta, omega)
- Arbitrary CNOT permutations from candidate pools
- All-Z mean Pauli expectation readout
- Fast 5-fold CV and full-fit routines with COBYLA
"""

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

# -------------------------------------------------------------------------
# Permutations and Constants
# -------------------------------------------------------------------------
def get_cnot_perm(nq, ctrl, tgt):
    dim = 2**nq
    perm = np.zeros(dim, dtype=int)
    for i in range(dim):
        b = [(i >> (nq - 1 - q)) & 1 for q in range(nq)]
        if b[ctrl] == 1:
            b[tgt] ^= 1
        perm[i] = sum(b[q] << (nq - 1 - q) for q in range(nq))
    return perm


def compute_z_all_diag(nq):
    dim = 2**nq
    z_diag = np.zeros((nq, dim))
    for q in range(nq):
        for i in range(dim):
            b = (i >> (nq - 1 - q)) & 1
            z_diag[q, i] = 1.0 if b == 0 else -1.0
    return np.mean(z_diag, axis=0)


def rot_matrix(p, t, w):
    c_t = np.cos(t / 2.0)
    s_t = np.sin(t / 2.0)
    return np.array([
        [c_t * np.exp(-0.5j * (p + w)), -s_t * np.exp(-0.5j * (w - p))],
        [s_t * np.exp(0.5j * (w - p)),   c_t * np.exp(0.5j * (p + w))]
    ], dtype=np.complex128)


def prepare_initial_state(X_enc, nq):
    N = len(X_enc)
    dim = 2**nq
    c = np.cos(X_enc / 2.0)
    s = np.sin(X_enc / 2.0)
    qs = [np.stack([c[:, q], s[:, q]], axis=1) for q in range(nq)]
    
    psi = qs[0]
    for q in range(1, nq):
        psi = np.einsum('na,nb->nab', psi, qs[q]).reshape(N, -1)
    return psi.astype(np.complex128)


# -------------------------------------------------------------------------
# Circuit Simulator Engine
# -------------------------------------------------------------------------
class ScaledCircuitSimulator:
    def __init__(self, nq):
        self.nq = nq
        self.dim = 2**nq
        self.z_diag = compute_z_all_diag(nq)

        if nq == 6:
            # All pairs: 15 edges
            self.edge_pool = []
            for i in range(6):
                for j in range(i+1, 6):
                    self.edge_pool.append((i, j))
            self.ring_edges = [(0,1), (1,2), (2,3), (3,4), (4,5), (0,5)]
            self.linear_edges = [(0,1), (1,2), (2,3), (3,4), (4,5)]
            self.generating_pairs = [(0,1), (2,3), (4,5)]
        elif nq == 8:
            # Ring (8) + Stride-2 (8): 16 edges
            ring = [(i, (i+1)%8) for i in range(8)]
            stride2 = [(i, (i+2)%8) for i in range(8)]
            self.edge_pool = ring + stride2
            self.ring_edges = ring
            self.linear_edges = [(i, i+1) for i in range(7)]
            self.generating_pairs = [(0,1), (2,3), (4,5), (6,7)]
        else:
            raise ValueError(f"Unsupported nq={nq}")

        self.perms = [get_cnot_perm(nq, c, t) for c, t in self.edge_pool]
        self.n_params = 2 * nq * 3

    def get_edge_index(self, edge):
        c, t = edge
        if (c, t) in self.edge_pool:
            return self.edge_pool.index((c, t))
        elif (t, c) in self.edge_pool:
            return self.edge_pool.index((t, c))
        return None

    def evaluate(self, psi_init, params_flat, active_indices):
        nq = self.nq
        p = params_flat.reshape(2, nq, 3)

        # Layer 0 rotations
        u0 = [rot_matrix(*p[0, q]) for q in range(nq)]
        U0 = u0[0]
        for q in range(1, nq):
            U0 = np.kron(U0, u0[q])
        psi = psi_init @ U0.T

        # CNOT gates
        for idx in active_indices:
            psi = psi[:, self.perms[idx]]

        # Layer 1 rotations
        u1 = [rot_matrix(*p[1, q]) for q in range(nq)]
        U1 = u1[0]
        for q in range(1, nq):
            U1 = np.kron(U1, u1[q])
        psi = psi @ U1.T

        probs = np.real(psi * np.conj(psi))
        return probs @ self.z_diag

    def fit(self, psi_train, y_train, active_indices, p0=None, maxiter=250):
        if p0 is None:
            p0 = np.random.uniform(0.0, 2*np.pi, size=self.n_params)

        def loss_fn(p):
            ez = self.evaluate(psi_train, p, active_indices)
            return float(np.mean((ez - (2*y_train - 1))**2))

        res = minimize(loss_fn, p0, method="COBYLA", options={"maxiter": maxiter})
        return res.x, res.nfev

    def score(self, psi_test, y_test, params, active_indices):
        ez = self.evaluate(psi_test, params, active_indices)
        if len(np.unique(y_test)) < 2:
            return 0.5
        # AUC relative to class 1: ez is close to +1 for class 1
        return float(roc_auc_score(y_test, ez))

    def evaluate_cv(self, X_train_enc, y_train, active_indices, n_splits=5, maxiter_cv=50, seed=42):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        fold_aucs = []
        for tr_idx, val_idx in skf.split(X_train_enc, y_train):
            X_tr, y_tr = X_train_enc[tr_idx], y_train[tr_idx]
            X_val, y_val = X_train_enc[val_idx], y_train[val_idx]
            psi_tr = prepare_initial_state(X_tr, self.nq)
            psi_val = prepare_initial_state(X_val, self.nq)
            
            rng = np.random.RandomState(seed)
            p0 = rng.uniform(0.0, 2*np.pi, size=self.n_params)
            opt_p, _ = self.fit(psi_tr, y_tr, active_indices, p0=p0, maxiter=maxiter_cv)
            auc = self.score(psi_val, y_val, opt_p, active_indices)
            fold_aucs.append(auc)
        return float(np.mean(fold_aucs))
