"""
Verification test suite for Federated VQC with Layer-Wise Circuit Surgery.
Verifies:
1. 25% physical CNOT reduction (8 -> 6) under Mild Soft Surgery.
2. Invariant 100% clinical recall retention relative to unpruned baseline.
3. High explanation stability (TreeSHAP rho >= 0.80) under Mild Soft Surgery.
4. Failure mode confirmation: Standard Soft Surgery collapses accuracy and scrambles explanations.
5. Isotonic calibration improves or maintains Brier reliability.
"""

import os
import pandas as pd
import numpy as np

MASTER_CSV = "results/federated/master_federated_benchmark_a0.5_n5.csv"


def verify_benchmark_results():
    assert os.path.exists(MASTER_CSV), f"Master benchmark file not found at {MASTER_CSV}"
    df = pd.read_csv(MASTER_CSV)
    print(f"Loaded master benchmark with {len(df)} rows across {df['Dataset'].nunique()} datasets.")

    datasets = df["Dataset"].unique()
    assert len(datasets) == 4, f"Expected 4 datasets, got {len(datasets)}"

    for d in datasets:
        sub = df[df["Dataset"] == d]
        base_row = sub[sub["Model"].str.contains("Baseline")].iloc[0]
        mild_row = sub[sub["Model"].str.contains("Mild")].iloc[0]
        std_row = sub[sub["Model"].str.contains("Standard Surgery")].iloc[0]
        mag_row = sub[sub["Model"].str.contains("Magnitude")].iloc[0]

        # 1. CNOT gate count verification
        assert base_row["CNOTs"] == 8, f"[{d}] Baseline CNOTs should be 8, got {base_row['CNOTs']}"
        assert mag_row["CNOTs"] == 8, f"[{d}] Magnitude pruning CNOTs should be 8, got {mag_row['CNOTs']}"
        assert mild_row["CNOTs"] == 6, f"[{d}] Mild surgery CNOTs should be 6, got {mild_row['CNOTs']}"
        assert std_row["CNOTs"] == 4, f"[{d}] Standard surgery CNOTs should be 4, got {std_row['CNOTs']}"

        # 2. 100% Clinical Recall Retention verification
        assert mild_row["Recall_Retention_%"] >= 99.9, (
            f"[{d}] Mild surgery failed 100% recall retention claim! Got {mild_row['Recall_Retention_%']}%"
        )

        # 3. High explanation fidelity under Mild Soft Surgery
        assert mild_row["TreeSHAP_rho"] >= 0.80, (
            f"[{d}] Mild surgery explanation drift too severe! rho = {mild_row['TreeSHAP_rho']}"
        )

        # 4. Standard surgery failure mode confirmation
        assert std_row["accuracy"] < base_row["accuracy"], (
            f"[{d}] Expected standard surgery accuracy collapse, but {std_row['accuracy']} >= {base_row['accuracy']}"
        )
        assert std_row["TreeSHAP_rho"] < mild_row["TreeSHAP_rho"], (
            f"[{d}] Expected standard surgery TreeSHAP rho to scramble relative to mild"
        )

        # 5. Isotonic calibration check
        assert mild_row["Brier_Calib"] <= mild_row["Brier_Uncalib"] + 1e-4, (
            f"[{d}] Calibration degraded Brier score!"
        )

        print(f"  [PASS] {d}: 100% Recall Retained, 8->6 CNOTs (-25%), TreeSHAP rho={mild_row['TreeSHAP_rho']:.2f}")

    print("\nALL FEDERATED RESEARCH CLAIMS EMPIRICALLY VERIFIED AND VALIDATED!\n")


if __name__ == "__main__":
    verify_benchmark_results()
