"""
Phase 5A Timing and Feasibility Benchmark.
Times one 6-qubit and one 8-qubit unit:
- State preparation (N=200)
- Single circuit evaluation
- COBYLA fit @ 50 evals
- COBYLA fit @ 250 evals
Computes total estimated runtime across 10 paired seeds.
"""

import time
import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score

def get_cnot_perm(nq, ctrl, tgt):
    dim = 2**nq
    perm = np.zeros(dim, dtype=int)
    for i in range(dim):
        b = [(i >> (nq - 1 - q)) & 1 for q in range(nq)]
        if b[ctrl] == 1:
            b[tgt] ^= 1
        perm[i] = sum(b[q] << (nq - 1 - q) for q in range(nq))
    return perm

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
    
    # Outer product across qubits for each sample
    psi = qs[0]
    for q in range(1, nq):
        psi = np.einsum('na,nb->nab', psi, qs[q]).reshape(N, -1)
    return psi.astype(np.complex128)

def compute_z_all_diag(nq):
    dim = 2**nq
    z_diag = np.zeros((nq, dim))
    for q in range(nq):
        for i in range(dim):
            b = (i >> (nq - 1 - q)) & 1
            z_diag[q, i] = 1.0 if b == 0 else -1.0
    return np.mean(z_diag, axis=0)

def benchmark_scaleup(nq):
    dim = 2**nq
    N = 200
    rng = np.random.RandomState(42)
    X = rng.uniform(0.0, np.pi, size=(N, nq))
    y = rng.choice([0, 1], size=N)
    
    # Define edge pool
    if nq == 6:
        # All pairs: 15
        edges = []
        for i in range(6):
            for j in range(i+1, 6):
                edges.append((i, j))
    elif nq == 8:
        # Ring (8) + Stride-2 (8): 16
        ring = [(i, (i+1)%8) for i in range(8)]
        stride2 = [(i, (i+2)%8) for i in range(8)]
        edges = ring + stride2
    else:
        raise ValueError()

    n_edges = len(edges)
    perms = [get_cnot_perm(nq, c, t) for c, t in edges]
    z_diag = compute_z_all_diag(nq)

    # 1. State Prep Timing
    t0 = time.time()
    for _ in range(10):
        psi_init = prepare_initial_state(X, nq)
    t_prep = (time.time() - t0) / 10.0

    # Fast layer unitary computation
    n_params = 2 * nq * 3
    p0 = rng.uniform(0.0, 2*np.pi, size=n_params)

    def evaluate_circuit(psi_init, p_flat, active_edge_indices):
        p = p_flat.reshape(2, nq, 3)
        # Layer 0 unitaries
        u0 = [rot_matrix(*p[0, q]) for q in range(nq)]
        U0 = u0[0]
        for q in range(1, nq):
            U0 = np.kron(U0, u0[q])
        psi = psi_init @ U0.T

        # CNOTs
        for idx in active_edge_indices:
            psi = psi[:, perms[idx]]

        # Layer 1 unitaries
        u1 = [rot_matrix(*p[1, q]) for q in range(nq)]
        U1 = u1[0]
        for q in range(1, nq):
            U1 = np.kron(U1, u1[q])
        psi = psi @ U1.T

        probs = np.real(psi * np.conj(psi))
        return probs @ z_diag

    # Test single eval
    t0 = time.time()
    for _ in range(50):
        expz = evaluate_circuit(psi_init, p0, range(min(4, n_edges)))
    t_eval = (time.time() - t0) / 50.0

    # Fit @ 50 evals
    def loss_fn(p):
        ez = evaluate_circuit(psi_init, p, range(min(4, n_edges)))
        return np.mean((ez - (2*y - 1))**2)

    t0 = time.time()
    res50 = minimize(loss_fn, p0, method="COBYLA", options={"maxiter": 50})
    t_fit50 = time.time() - t0

    t0 = time.time()
    res250 = minimize(loss_fn, p0, method="COBYLA", options={"maxiter": 250})
    t_fit250 = time.time() - t0

    print(f"=== {nq}-QUBIT BENCHMARK (State Dim = {dim}, N={N}, Edges Pool={n_edges}) ===")
    print(f"  State Preparation: {t_prep*1000:.2f} ms")
    print(f"  Single Circuit Eval: {t_eval*1000:.2f} ms")
    print(f"  Fit @ 50 evals: {t_fit50:.3f} s (nfev={res50.nfev})")
    print(f"  Fit @ 250 evals: {t_fit250:.3f} s (nfev={res250.nfev})")
    return {
        "nq": nq,
        "dim": dim,
        "t_prep": t_prep,
        "t_eval": t_eval,
        "t_fit50": t_fit50,
        "t_fit250": t_fit250,
    }

if __name__ == "__main__":
    b6 = benchmark_scaleup(6)
    b8 = benchmark_scaleup(8)
