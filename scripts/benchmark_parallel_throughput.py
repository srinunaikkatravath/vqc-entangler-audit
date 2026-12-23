import time, os, sys
import multiprocessing as mp
import numpy as np

sys.path.insert(0, os.path.abspath("."))
from src.vqc_audit.fast_simulator import prepare_initial_state, fit_model

def run_single_job(seed):
    rng = np.random.RandomState(seed)
    X = rng.uniform(0, np.pi, size=(50, 4))
    y = rng.randint(0, 2, size=50).astype(float)
    psi = prepare_initial_state(X)
    init_p = rng.uniform(0, 2*np.pi, size=24)
    mask = (1, 1, 1, 1, 1, 1, 1, 1)
    opt_p, nfev = fit_model(psi, y, mask, init_p, maxiter=250)
    return nfev

if __name__ == '__main__':
    t0 = time.time()
    n_workers = min(4, mp.cpu_count())
    with mp.Pool(n_workers) as pool:
        results = pool.map(run_single_job, range(20))
    elapsed = time.time() - t0
    print(f"20 jobs (250 evals each) completed across {n_workers} workers in {elapsed:.2f} s")
    print(f"Empirical throughput: {20/elapsed:.2f} jobs/s ({elapsed/20:.3f} s/job on {n_workers} cores)")
