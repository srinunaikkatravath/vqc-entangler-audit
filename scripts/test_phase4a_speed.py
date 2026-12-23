import os, sys, time
sys.path.insert(0, os.path.abspath("."))
from scripts.run_phase4a_pruning_study import prepare_data_split, run_exhaustive_mask_job

bundle = prepare_data_split('ionosphere', 42)
t0 = time.time()
for m in range(5):
    t_start = time.time()
    res = run_exhaustive_mask_job('ionosphere', 42, m, bundle)
    print(f"Mask {m}: val_auc={res['cv_val_auc']:.4f}, test_auc={res['test_auc']:.4f}, time={time.time()-t_start:.2f}s")
print(f"Total for 5 masks: {time.time()-t0:.2f}s")
