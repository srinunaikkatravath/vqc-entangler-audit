"""
Phase 4B Complete Runner: Steps 3 → 4 → 5

Runs in sequence:
  Step 3: Fair-compute baselines (500 evals)
  Step 4: Greedy forward growth & CRX
  Step 5: Master consolidation, hypothesis evaluation, REPORT.md update

Requires:
  - results/phase4b_pruning_suite.csv (from step 2)
  - results/phase4a_job_cache.csv (fully populated by step 2)
  - results/phase4b_exhaustive_sweep.csv (from step 1)
  - results/phase4b_validation_test_correlation.csv (from step 1)

Outputs:
  - results/phase4b_fair_compute.csv
  - results/phase4b_greedy_crx.csv
  - results/phase4b_master_consolidated.csv
  - results/phase4b_regret_analysis.csv
  - Appends Tables 15.1, 15.2, 15.3 to REPORT.md
"""

import os
import sys
import subprocess

def run_step(script_name, description):
    print(f"\n{'=' * 70}")
    print(f"RUNNING: {description}")
    print(f"{'=' * 70}")
    result = subprocess.run(
        [sys.executable, f"scripts/{script_name}"],
        capture_output=True, text=True
    )
    if result.stdout:
        print(result.stdout[-3000:])  # last 3000 chars
    if result.stderr:
        print("STDERR:", result.stderr[-1000:])
    if result.returncode != 0:
        print(f"ERROR: {script_name} returned code {result.returncode}")
        return False
    return True

if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    os.environ["MPLCONFIGDIR"] = ".mplcache"

    steps = [
        ("run_phase4b_step3_fair_compute.py", "Phase 4B Step 3: Fair-Compute Baselines"),
        ("run_phase4b_step4_greedy_crx.py", "Phase 4B Step 4: Greedy Forward & CRX"),
        ("run_phase4b_step5_consolidate.py", "Phase 4B Step 5: Master Consolidation"),
    ]

    for script, desc in steps:
        ok = run_step(script, desc)
        if not ok:
            print(f"\n[ABORT] {script} failed. Stopping pipeline.")
            sys.exit(1)

    print("\n" + "=" * 70)
    print("PHASE 4B COMPLETE: All steps finished successfully.")
    print("=" * 70)
