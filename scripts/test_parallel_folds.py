import os, sys, time
sys.path.insert(0, os.path.abspath("."))
from multiprocessing import Pool
from scripts.run_phase4a_pruning_study import prepare_data_split
from src.vqc_audit.fast_simulator import fit_model, predict_auc, int_to_mask
import numpy as np

# Top-level worker function
def eval_fold_mask(args):
    ds_name, seed, mask_int, fold_idx, psi_tr, y_tr, psi_val, y_val = args
    mask = int_to_mask(mask_int)
    rng = np.random.RandomState(seed + mask_int + fold_idx)
    init_p = rng.uniform(0, 2 * np.pi, 24)
    opt_p, nfev = fit_model(psi_tr, y_tr, mask, init_p, maxiter=250)
    v_auc = predict_auc(psi_val, y_val, opt_p, mask)
    return mask_int, fold_idx, v_auc, nfev

if __name__ == "__main__":
    bundle = prepare_data_split("ionosphere", 42)
    # Prepare tasks for 4 masks across 5 folds = 20 tasks
    tasks = []
    for m in range(4):
        for f_idx, fold in enumerate(bundle["cv_folds"]):
            tasks.append((
                "ionosphere", 42, m, f_idx,
                fold["psi_tr"], fold["y_tr"],
                fold["psi_val"], fold["y_val"]
            ))
            
    t0 = time.time()
    with Pool(processes=4) as pool:
        results = list(pool.imap_unordered(eval_fold_mask, tasks))
    dt = time.time() - t0
    print(f"Evaluated {len(results)} fold tasks across 4 processes in {dt:.2f}s ({dt/len(results):.3f}s per fold)")
