"""
Statistical Significance and Multi-Seed Evaluation Module.
Conducts multi-seed experiments across 5 random seeds (including canonical seed 42)
for Baseline VQC, 20% Magnitude Pruned VQC, Mild Soft Surgery VQC, and Classical XGBoost.
Computes Mean +- Standard Deviation across comprehensive metrics and performs
paired statistical hypothesis tests (Wilcoxon signed-rank and paired t-test).
"""

import os
import time
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
import pandas as pd
from scipy import stats
from xgboost import XGBClassifier

from src.quantum_model import VariationalQuantumClassifier
from src.circuit_compression import compress_and_finetune, LayerWiseAdaptiveCircuitSurgery
from src.data_preprocessing import prepare_dataset
from src.utils import set_seed, compute_metrics


def run_statistical_significance_study(
    data_path: str = "data/diabetes.csv",
    seeds: List[int] = [42, 10, 101, 777, 999, 123, 256, 512, 888, 1234],
    max_iter_vqc: int = 60,
    finetune_iter: int = 45,
    output_dir: str = "results",
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Execute multi-seed evaluation across 5 random seeds and perform paired statistical significance testing.
    
    Args:
        data_path: Path to dataset CSV.
        seeds: List of random seeds (minimum 5, including seed 42).
        max_iter_vqc: Optimization steps for base VQC.
        finetune_iter: Fine-tuning steps for compressed models.
        output_dir: Output directory for saving tables.
        
    Returns:
        df_summary: DataFrame of Mean +- Std for each model.
        df_per_seed: Detailed results across each seed.
        paired_tests: Statistical hypothesis testing results between Mild Soft Surgery and Baseline VQC.
    """
    print("\n=======================================================")
    print(f"  Statistical Significance Study Across {len(seeds)} Random Seeds  ")
    print(f"  Seeds: {seeds}")
    print("=======================================================")

    per_seed_records = []

    for seed in seeds:
        print(f"\n--- Running Seed: {seed} ---")
        set_seed(seed)
        dataset = prepare_dataset(data_path=data_path, test_size=0.20, random_state=seed)

        # 1. Classical XGBoost (Full 8 Features)
        xgb = XGBClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=seed,
        )
        xgb.fit(dataset.X_train_full, dataset.y_train)
        xgb_probs = xgb.predict_proba(dataset.X_test_full)[:, 1]
        xgb_preds = xgb.predict(dataset.X_test_full)
        xgb_metrics = compute_metrics(dataset.y_test, xgb_preds, y_prob=xgb_probs, model_name="Best Classical (XGBoost full)")
        xgb_metrics["Seed"] = seed
        xgb_metrics["Parameters"] = "~100 trees"
        per_seed_records.append(xgb_metrics)

        # 2. Baseline VQC (4q, L=2)
        vqc = VariationalQuantumClassifier(
            n_qubits=4,
            n_layers=2,
            ansatz_type="strongly_entangling",
            optimizer="COBYLA",
            max_iter=max_iter_vqc,
            batch_size=64,
            random_state=seed,
        )
        vqc.fit(dataset.X_train_4q, dataset.y_train)
        vqc_probs = vqc.predict_proba(dataset.X_test_4q)[:, 1]
        vqc_preds = vqc.predict(dataset.X_test_4q)
        vqc_metrics = compute_metrics(dataset.y_test, vqc_preds, y_prob=vqc_probs, model_name="Baseline VQC")
        vqc_metrics["Seed"] = seed
        vqc_metrics["Parameters"] = vqc.num_parameters
        per_seed_records.append(vqc_metrics)

        # 3. 20% Magnitude Pruned VQC
        _, prune_res = compress_and_finetune(
            base_model=vqc,
            X_train=dataset.X_train_4q,
            y_train=dataset.y_train,
            X_test=dataset.X_test_4q,
            y_test=dataset.y_test,
            pruning_ratio=0.20,
            finetune_iter=finetune_iter,
            random_state=seed,
            save_dir=None,
        )
        prune_entry = {
            "Model": "20% Magnitude Pruning",
            "Seed": seed,
            "Parameters": prune_res["Active Params"],
            "Accuracy": prune_res["Fine-Tuned Accuracy"],
            "Balanced Accuracy": prune_res["Fine-Tuned Balanced Accuracy"],
            "Precision": prune_res["Fine-Tuned Precision"],
            "Recall": prune_res["Fine-Tuned Recall"],
            "Sensitivity": prune_res["Fine-Tuned Sensitivity"],
            "Specificity": prune_res["Fine-Tuned Specificity"],
            "F1-Score": prune_res["Fine-Tuned F1-Score"],
            "ROC-AUC": prune_res["Fine-Tuned ROC-AUC"],
            "Brier-Score": prune_res["Fine-Tuned Brier-Score"],
            "ECE": prune_res["Fine-Tuned ECE"],
        }
        per_seed_records.append(prune_entry)

        # 4. Mild Soft Surgery VQC (Composite Product Score - Ours)
        surgeon = LayerWiseAdaptiveCircuitSurgery(random_state=seed)
        _, surg_summary = surgeon.perform_surgery(
            base_model=vqc,
            X_train=dataset.X_train_4q,
            y_train=dataset.y_train,
            X_test=dataset.X_test_4q,
            y_test=dataset.y_test,
            strength="mild",
            scoring_method="product",
            finetune_iter=finetune_iter,
            save_dir=None,
        )
        surg_entry = {
            "Model": "Mild Soft Surgery (Composite Product - Ours)",
            "Seed": seed,
            "Parameters": surg_summary["Active Params"],
            "Active CNOTs": surg_summary["Active CNOTs"],
            "Accuracy": surg_summary["Fine-Tuned Accuracy"],
            "Balanced Accuracy": surg_summary["Fine-Tuned Balanced Accuracy"],
            "Precision": surg_summary["Fine-Tuned Precision"],
            "Recall": surg_summary["Fine-Tuned Recall"],
            "Sensitivity": surg_summary["Fine-Tuned Sensitivity"],
            "Specificity": surg_summary["Fine-Tuned Specificity"],
            "F1-Score": surg_summary["Fine-Tuned F1-Score"],
            "ROC-AUC": surg_summary["Fine-Tuned ROC-AUC"],
            "Brier-Score": surg_summary["Fine-Tuned Brier-Score"],
            "ECE": surg_summary["Fine-Tuned ECE"],
        }
        per_seed_records.append(surg_entry)

        # 5. Alternative Baseline a: Mild Surgery (Magnitude-Only Score)
        _, mag_surg_summary = surgeon.perform_surgery(
            base_model=vqc,
            X_train=dataset.X_train_4q,
            y_train=dataset.y_train,
            X_test=dataset.X_test_4q,
            y_test=dataset.y_test,
            strength="mild",
            scoring_method="magnitude",
            finetune_iter=finetune_iter,
            save_dir=None,
        )
        mag_surg_entry = {
            "Model": "Mild Surgery (Magnitude-Only Score)",
            "Seed": seed,
            "Parameters": mag_surg_summary["Active Params"],
            "Active CNOTs": mag_surg_summary["Active CNOTs"],
            "Accuracy": mag_surg_summary["Fine-Tuned Accuracy"],
            "Balanced Accuracy": mag_surg_summary["Fine-Tuned Balanced Accuracy"],
            "Precision": mag_surg_summary["Fine-Tuned Precision"],
            "Recall": mag_surg_summary["Fine-Tuned Recall"],
            "Sensitivity": mag_surg_summary["Fine-Tuned Sensitivity"],
            "Specificity": mag_surg_summary["Fine-Tuned Specificity"],
            "F1-Score": mag_surg_summary["Fine-Tuned F1-Score"],
            "ROC-AUC": mag_surg_summary["Fine-Tuned ROC-AUC"],
            "Brier-Score": mag_surg_summary["Fine-Tuned Brier-Score"],
            "ECE": mag_surg_summary["Fine-Tuned ECE"],
        }
        per_seed_records.append(mag_surg_entry)

        # 6. Alternative Baseline b: Mild Surgery (Random Weakest-Layer Selection)
        _, rand_surg_summary = surgeon.perform_surgery(
            base_model=vqc,
            X_train=dataset.X_train_4q,
            y_train=dataset.y_train,
            X_test=dataset.X_test_4q,
            y_test=dataset.y_test,
            strength="mild",
            scoring_method="random",
            finetune_iter=finetune_iter,
            save_dir=None,
        )
        rand_surg_entry = {
            "Model": "Mild Surgery (Random Layer Selection)",
            "Seed": seed,
            "Parameters": rand_surg_summary["Active Params"],
            "Active CNOTs": rand_surg_summary["Active CNOTs"],
            "Accuracy": rand_surg_summary["Fine-Tuned Accuracy"],
            "Balanced Accuracy": rand_surg_summary["Fine-Tuned Balanced Accuracy"],
            "Precision": rand_surg_summary["Fine-Tuned Precision"],
            "Recall": rand_surg_summary["Fine-Tuned Recall"],
            "Sensitivity": rand_surg_summary["Fine-Tuned Sensitivity"],
            "Specificity": rand_surg_summary["Fine-Tuned Specificity"],
            "F1-Score": rand_surg_summary["Fine-Tuned F1-Score"],
            "ROC-AUC": rand_surg_summary["Fine-Tuned ROC-AUC"],
            "Brier-Score": rand_surg_summary["Fine-Tuned Brier-Score"],
            "ECE": rand_surg_summary["Fine-Tuned ECE"],
        }
        per_seed_records.append(rand_surg_entry)

        print(f"  [Seed {seed}] Baseline Acc: {vqc_metrics['Accuracy']:.4f} | Mild Surg (Ours): {surg_entry['Accuracy']:.4f} | Mag-Only: {mag_surg_entry['Accuracy']:.4f} | Rand-Layer: {rand_surg_entry['Accuracy']:.4f} | 20% Prune: {prune_entry['Accuracy']:.4f} | XGB: {xgb_metrics['Accuracy']:.4f}")

    df_per_seed = pd.DataFrame(per_seed_records)

    # Compute Mean +- Std and 95% Confidence Intervals summary
    metrics_to_agg = ["Accuracy", "Balanced Accuracy", "Sensitivity", "Specificity", "F1-Score", "ROC-AUC", "Brier-Score", "ECE"]
    summary_rows = []
    
    order = [
        "Best Classical (XGBoost full)",
        "Baseline VQC",
        "20% Magnitude Pruning",
        "Mild Surgery (Random Layer Selection)",
        "Mild Surgery (Magnitude-Only Score)",
        "Mild Soft Surgery (Composite Product - Ours)"
    ]
    for m in order:
        sub = df_per_seed[df_per_seed["Model"] == m]
        if sub.empty:
            continue
        row = {"Model": m, "Parameters": sub["Parameters"].iloc[0]}
        for met in metrics_to_agg:
            vals = sub[met].dropna()
            N = len(vals)
            mean_val = float(np.mean(vals))
            std_val = float(np.std(vals, ddof=1)) if N > 1 else 0.0
            
            # 95% Confidence Interval using Student's t distribution
            df_deg = N - 1
            t_crit = float(stats.t.ppf(0.975, df=df_deg)) if df_deg > 0 else 1.96
            margin = t_crit * (std_val / np.sqrt(N)) if N > 0 else 0.0
            ci_lower = mean_val - margin
            ci_upper = mean_val + margin
            
            row[f"{met} (Mean)"] = round(mean_val, 4)
            row[f"{met} (Std)"] = round(std_val, 4)
            row[f"{met} (95% CI Lower)"] = round(ci_lower, 4)
            row[f"{met} (95% CI Upper)"] = round(ci_upper, 4)
            row[f"{met}"] = f"{mean_val:.4f} +- {std_val:.4f} [{ci_lower:.4f}, {ci_upper:.4f}]"
        summary_rows.append(row)

    df_summary = pd.DataFrame(summary_rows)

    # Paired statistical tests: Mild Soft Surgery vs Baseline VQC & alternative baselines
    surg_sub = df_per_seed[df_per_seed["Model"] == "Mild Soft Surgery (Composite Product - Ours)"]
    base_sub = df_per_seed[df_per_seed["Model"] == "Baseline VQC"]
    mag_sub = df_per_seed[df_per_seed["Model"] == "Mild Surgery (Magnitude-Only Score)"]
    rand_sub = df_per_seed[df_per_seed["Model"] == "Mild Surgery (Random Layer Selection)"]

    paired_tests = {}
    comparisons = [
        ("Ours_vs_Baseline", surg_sub, base_sub, "Mild Soft Surgery (Ours) vs Baseline VQC"),
        ("Ours_vs_Random", surg_sub, rand_sub, "Mild Soft Surgery (Ours) vs Random Layer Selection"),
        ("Ours_vs_MagnitudeOnly", surg_sub, mag_sub, "Mild Soft Surgery (Ours) vs Magnitude-Only Score"),
    ]

    for comp_key, sub_a, sub_b, comp_label in comparisons:
        paired_tests[comp_key] = {"Comparison": comp_label, "Metrics": {}}
        for met in ["Accuracy", "F1-Score", "Balanced Accuracy", "ROC-AUC"]:
            vals_a = sub_a[met].values
            vals_b = sub_b[met].values
            diff = vals_a - vals_b
            N_diff = len(diff)
            mean_diff = float(np.mean(diff))
            std_diff = float(np.std(diff, ddof=1)) if N_diff > 1 else 0.0

            df_diff = N_diff - 1
            t_crit_diff = float(stats.t.ppf(0.975, df=df_diff)) if df_diff > 0 else 1.96
            margin_diff = t_crit_diff * (std_diff / np.sqrt(N_diff)) if N_diff > 0 else 0.0
            ci_diff_lower = mean_diff - margin_diff
            ci_diff_upper = mean_diff + margin_diff

            if np.allclose(diff, 0.0):
                t_stat, t_pval = 0.0, 1.0
                w_stat, w_pval = 0.0, 1.0
            else:
                t_res = stats.ttest_rel(vals_a, vals_b)
                t_stat, t_pval = float(t_res.statistic), float(t_res.pvalue)
                try:
                    w_res = stats.wilcoxon(vals_a, vals_b, zero_method="wilcox")
                    w_stat, w_pval = float(w_res.statistic), float(w_res.pvalue)
                except Exception:
                    w_stat, w_pval = np.nan, 1.0

            # Honest scientific interpretation
            if t_pval >= 0.05:
                if mean_diff >= 0:
                    conclusion = f"Difference not statistically significant (mean diff: +{mean_diff:.4f}, p={t_pval:.4f} >= 0.05). Preserved performance."
                else:
                    conclusion = f"Difference not statistically significant (mean diff: {mean_diff:.4f}, p={t_pval:.4f} >= 0.05). Note: does not prove strict mathematical equivalence due to statistical power limits at N={N_diff}."
            else:
                if mean_diff < 0:
                    conclusion = f"Statistically significant underperformance (mean diff: {mean_diff:.4f}, p={t_pval:.4f} < 0.05)."
                else:
                    conclusion = f"Statistically significant improvement (mean diff: +{mean_diff:.4f}, p={t_pval:.4f} < 0.05)."

            paired_tests[comp_key]["Metrics"][met] = {
                "Mean Difference (A - B)": round(mean_diff, 4),
                "Std Difference": round(std_diff, 4),
                "95% CI Difference": [round(ci_diff_lower, 4), round(ci_diff_upper, 4)],
                "Paired t-test statistic": round(t_stat, 4),
                "Paired t-test p-value": round(t_pval, 4),
                "Wilcoxon statistic": round(w_stat, 4) if not np.isnan(w_stat) else "N/A",
                "Wilcoxon p-value": round(w_pval, 4),
                "Conclusion": conclusion,
            }

    # Systematic evaluation of Magnitude-Only vs. Proposed Composite Score
    acc_surg = surg_sub["Accuracy"].values
    acc_mag = mag_sub["Accuracy"].values
    underperform_mask = acc_mag < acc_surg
    equal_mask = np.isclose(acc_mag, acc_surg, atol=1e-5)
    superior_mask = acc_mag > acc_surg

    underperform_rate = float(np.mean(underperform_mask))
    equal_rate = float(np.mean(equal_mask))
    superior_rate = float(np.mean(superior_mask))
    margin = acc_surg - acc_mag
    mean_margin = float(np.mean(margin))
    std_margin = float(np.std(margin, ddof=1)) if len(margin) > 1 else 0.0

    # Catastrophic drop events (e.g. accuracy drop >= 0.10 relative to baseline)
    base_acc_vals = base_sub["Accuracy"].values
    catastrophic_mag_drops = int(np.sum((base_acc_vals - acc_mag) >= 0.10))
    catastrophic_surg_drops = int(np.sum((base_acc_vals - acc_surg) >= 0.10))

    systematic_mag_eval = {
        "Num_Seeds": len(seeds),
        "Seeds": seeds,
        "Proposed_Mean_Accuracy": round(float(np.mean(acc_surg)), 4),
        "Proposed_Std_Accuracy": round(float(np.std(acc_surg, ddof=1)), 4),
        "Proposed_Variance": round(float(np.var(acc_surg, ddof=1)), 6),
        "MagnitudeOnly_Mean_Accuracy": round(float(np.mean(acc_mag)), 4),
        "MagnitudeOnly_Std_Accuracy": round(float(np.std(acc_mag, ddof=1)), 4),
        "MagnitudeOnly_Variance": round(float(np.var(acc_mag, ddof=1)), 6),
        "Frequency_MagnitudeOnly_Underperforms_Proposed (%)": round(underperform_rate * 100, 2),
        "Frequency_Equal (%)": round(equal_rate * 100, 2),
        "Frequency_MagnitudeOnly_Outperforms_Proposed (%)": round(superior_rate * 100, 2),
        "Mean_Advantage_Margin_Proposed_Minus_Mag": round(mean_margin, 4),
        "Std_Advantage_Margin": round(std_margin, 4),
        "Catastrophic_Drops_MagnitudeOnly (>=10% drop from baseline)": catastrophic_mag_drops,
        "Catastrophic_Drops_Proposed (>=10% drop from baseline)": catastrophic_surg_drops,
        "Scientific_Interpretation": (
            f"Across {len(seeds)} random seeds, Magnitude-Only scoring underperformed Proposed Composite scoring in "
            f"{underperform_rate*100:.1f}% of seeds, was equal in {equal_rate*100:.1f}%, and outperformed in {superior_rate*100:.1f}%. "
            f"Average accuracy margin of Proposed vs Magnitude-Only is {mean_margin:+.4f} (std: {std_margin:.4f}). "
            f"Catastrophic performance collapses (>=10% accuracy drop relative to baseline) occurred {catastrophic_mag_drops} times with Magnitude-Only vs {catastrophic_surg_drops} with Proposed."
        )
    }

    # Save to results/tables/
    table_dir = os.path.join(output_dir, "tables")
    os.makedirs(table_dir, exist_ok=True)
    df_per_seed.to_csv(os.path.join(table_dir, "statistical_significance_per_seed.csv"), index=False)
    df_summary.to_csv(os.path.join(table_dir, "statistical_significance_summary.csv"), index=False)

    # Save paired tests JSON and magnitude evaluation JSON
    import json
    with open(os.path.join(table_dir, "statistical_paired_tests.json"), "w", encoding="utf-8") as f:
        json.dump(paired_tests, f, indent=2)
    with open(os.path.join(table_dir, "magnitude_only_systematic_evaluation.json"), "w", encoding="utf-8") as f:
        json.dump(systematic_mag_eval, f, indent=2)

    print("\n--- Statistical Significance Summary (Mean +- Std [95% CI]) ---")
    print(df_summary[["Model", "Accuracy", "Balanced Accuracy", "Sensitivity", "F1-Score", "ROC-AUC"]].to_string(index=False))
    print("\n--- Paired Test Results (Mild Soft Surgery vs Baseline VQC) ---")
    for k, v in paired_tests["Ours_vs_Baseline"]["Metrics"].items():
        print(f"  {k}: diff={v['Mean Difference (A - B)']:+.4f} | 95% CI={v['95% CI Difference']} | t-test p={v['Paired t-test p-value']} | Wilcoxon p={v['Wilcoxon p-value']}")
        print(f"       -> {v['Conclusion']}")
    print(f"\n--- Magnitude-Only Systematic Validation ({len(seeds)} Seeds) ---")
    print(f"  {systematic_mag_eval['Scientific_Interpretation']}")

    return df_summary, df_per_seed, paired_tests


def run_cross_dataset_baseline_comparison(
    dataset_names: List[str] = ["pima", "breast_cancer", "heart_disease", "ionosphere"],
    seeds: List[int] = [42, 10, 101, 777, 999],
    max_iter_vqc: int = 60,
    finetune_iter: int = 45,
    output_dir: str = "results",
) -> pd.DataFrame:
    """
    Generate Cross-Dataset Baseline Comparison Table:
    Proposed Score vs Magnitude-Only Score vs Random Layer Selection vs No Pruning across multiple random seeds.
    """
    os.makedirs(os.path.join(output_dir, "tables"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "figures"), exist_ok=True)

    from src.data_preprocessing import prepare_dataset

    ds_labels = {
        "pima": "Pima Diabetes",
        "breast_cancer": "Wisconsin Breast Cancer",
        "heart_disease": "Heart Disease",
        "ionosphere": "Ionosphere Radar",
    }

    raw_records = []
    print("\n=======================================================")
    print(f" Cross-Dataset Pruning & Layer-Scoring Baseline Suite ({len(seeds)} Seeds) ")
    print(" Proposed Score vs Magnitude-Only vs Random vs No Pruning")
    print("=======================================================")

    for ds in dataset_names:
        label = ds_labels.get(ds, ds.title())
        print(f"\nProcessing {label} ({ds}) across {len(seeds)} seeds...")
        for s in seeds:
            set_seed(s)
            dataset = prepare_dataset(dataset_name=ds, random_state=s)

            # 1. No Pruning (Baseline VQC)
            vqc = VariationalQuantumClassifier(
                n_qubits=4,
                n_layers=2,
                ansatz_type="strongly_entangling",
                optimizer="COBYLA",
                max_iter=max_iter_vqc,
                batch_size=64,
                random_state=s,
            )
            vqc.fit(dataset.X_train_4q, dataset.y_train)
            probs = vqc.predict_proba(dataset.X_test_4q)[:, 1]
            preds = vqc.predict(dataset.X_test_4q)
            base_m = compute_metrics(dataset.y_test, preds, y_prob=probs, model_name=f"{label} - Baseline VQC")

            surgeon = LayerWiseAdaptiveCircuitSurgery(random_state=s)

            # 2. Proposed Score (Product: mean(|W|) x Entanglement)
            _, surg_prod = surgeon.perform_surgery(
                base_model=vqc,
                X_train=dataset.X_train_4q,
                y_train=dataset.y_train,
                X_test=dataset.X_test_4q,
                y_test=dataset.y_test,
                strength="mild",
                scoring_method="product",
                finetune_iter=finetune_iter,
                save_dir=None,
            )

            # 3. Magnitude-Only Score (mean(|W|) only)
            _, surg_mag = surgeon.perform_surgery(
                base_model=vqc,
                X_train=dataset.X_train_4q,
                y_train=dataset.y_train,
                X_test=dataset.X_test_4q,
                y_test=dataset.y_test,
                strength="mild",
                scoring_method="magnitude",
                finetune_iter=finetune_iter,
                save_dir=None,
            )

            # 4. Random Layer Selection Baseline
            _, surg_rand = surgeon.perform_surgery(
                base_model=vqc,
                X_train=dataset.X_train_4q,
                y_train=dataset.y_train,
                X_test=dataset.X_test_4q,
                y_test=dataset.y_test,
                strength="mild",
                scoring_method="random",
                finetune_iter=finetune_iter,
                save_dir=None,
            )

            # Add raw per-seed records
            raw_records.append({
                "Dataset": label,
                "Seed": s,
                "Method": "No Pruning (Baseline VQC)",
                "Active CNOTs": vqc.entangling_gate_count,
                "Accuracy": base_m["Accuracy"],
                "Balanced Accuracy": base_m["Balanced Accuracy"],
                "F1-Score": base_m["F1-Score"],
                "ROC-AUC": base_m["ROC-AUC"],
                "Retention (%)": 100.0,
            })
            raw_records.append({
                "Dataset": label,
                "Seed": s,
                "Method": "Proposed Composite Score (Ours)",
                "Active CNOTs": surg_prod["Active CNOTs"],
                "Accuracy": surg_prod["Fine-Tuned Accuracy"],
                "Balanced Accuracy": surg_prod["Fine-Tuned Balanced Accuracy"],
                "F1-Score": surg_prod["Fine-Tuned F1-Score"],
                "ROC-AUC": surg_prod["Fine-Tuned ROC-AUC"],
                "Retention (%)": (surg_prod["Fine-Tuned Accuracy"] / max(1e-4, base_m["Accuracy"])) * 100.0,
            })
            raw_records.append({
                "Dataset": label,
                "Seed": s,
                "Method": "Magnitude-Only Score",
                "Active CNOTs": surg_mag["Active CNOTs"],
                "Accuracy": surg_mag["Fine-Tuned Accuracy"],
                "Balanced Accuracy": surg_mag["Fine-Tuned Balanced Accuracy"],
                "F1-Score": surg_mag["Fine-Tuned F1-Score"],
                "ROC-AUC": surg_mag["Fine-Tuned ROC-AUC"],
                "Retention (%)": (surg_mag["Fine-Tuned Accuracy"] / max(1e-4, base_m["Accuracy"])) * 100.0,
            })
            raw_records.append({
                "Dataset": label,
                "Seed": s,
                "Method": "Random Layer Selection",
                "Active CNOTs": surg_rand["Active CNOTs"],
                "Accuracy": surg_rand["Fine-Tuned Accuracy"],
                "Balanced Accuracy": surg_rand["Fine-Tuned Balanced Accuracy"],
                "F1-Score": surg_rand["Fine-Tuned F1-Score"],
                "ROC-AUC": surg_rand["Fine-Tuned ROC-AUC"],
                "Retention (%)": (surg_rand["Fine-Tuned Accuracy"] / max(1e-4, base_m["Accuracy"])) * 100.0,
            })

    df_raw = pd.DataFrame(raw_records)
    df_raw.to_csv(os.path.join(output_dir, "tables", "scoring_baseline_per_seed_cross_dataset.csv"), index=False)

    # Aggregate by Dataset and Method
    records = []
    methods_order = [
        "No Pruning (Baseline VQC)",
        "Proposed Composite Score (Ours)",
        "Magnitude-Only Score",
        "Random Layer Selection"
    ]
    for ds in dataset_names:
        label = ds_labels.get(ds, ds.title())
        for m in methods_order:
            sub = df_raw[(df_raw["Dataset"] == label) & (df_raw["Method"] == m)]
            if sub.empty:
                continue
            records.append({
                "Dataset": label,
                "Method": m,
                "Active CNOTs": int(sub["Active CNOTs"].iloc[0]),
                "Accuracy": round(float(sub["Accuracy"].mean()), 4),
                "Accuracy (Std)": round(float(sub["Accuracy"].std(ddof=1)), 4) if len(sub) > 1 else 0.0,
                "Balanced Accuracy": round(float(sub["Balanced Accuracy"].mean()), 4),
                "F1-Score": round(float(sub["F1-Score"].mean()), 4),
                "ROC-AUC": round(float(sub["ROC-AUC"].mean()), 4),
                "Retention (%)": round(float(sub["Retention (%)"].mean()), 2),
            })

    df_base_comp = pd.DataFrame(records)
    csv_path = os.path.join(output_dir, "tables", "scoring_baseline_comparison_cross_dataset.csv")
    df_base_comp.to_csv(csv_path, index=False)
    print(f"\n[Saved] Cross-dataset baseline table saved to: {csv_path}")

    # Generate LaTeX Booktabs Table without requiring external jinja2
    latex_path = os.path.join(output_dir, "tables", "scoring_baseline_comparison_cross_dataset.tex")
    tex_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Ablation of Layer-Scoring Baselines Across Benchmark Datasets.}",
        r"\label{tab:layer_scoring_ablation_datasets}",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"\textbf{Dataset} & \textbf{Method} & \textbf{CNOTs} & \textbf{Accuracy} & \textbf{Bal. Acc.} & \textbf{F1-Score} & \textbf{ROC-AUC} \\",
        r"\midrule",
    ]
    cur_ds = None
    for _, r in df_base_comp.iterrows():
        if cur_ds is not None and r["Dataset"] != cur_ds:
            tex_lines.append(r"\midrule")
        cur_ds = r["Dataset"]
        m_str = f"\\textbf{{{r['Method']}}}" if "Ours" in r["Method"] else r["Method"]
        if r.get("Accuracy (Std)", 0.0) > 0:
            acc_val = f"{r['Accuracy']:.4f} \\pm {r['Accuracy (Std)']:.4f}"
        else:
            acc_val = f"{r['Accuracy']:.4f}"
        acc_s = f"\\textbf{{{acc_val}}}" if "Ours" in r["Method"] else acc_val
        tex_lines.append(
            f"{r['Dataset']} & {m_str} & {int(r['Active CNOTs'])} & {acc_s} & {r['Balanced Accuracy']:.4f} & {r['F1-Score']:.4f} & {r['ROC-AUC']:.4f} \\\\"
        )
    tex_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    with open(latex_path, "w", encoding="utf-8") as f:
        f.write("\n".join(tex_lines))
    print(f"[Saved] LaTeX cross-dataset baseline table saved to: {latex_path}")

    return df_base_comp


if __name__ == "__main__":
    canonical_seeds = [42, 10, 101, 777, 999, 123, 256, 512, 888, 1234]
    print(f"\n>>> Running Multi-Seed Significance Study across {len(canonical_seeds)} seeds...")
    run_statistical_significance_study(
        data_path="data/diabetes.csv",
        seeds=canonical_seeds,
        max_iter_vqc=60,
        finetune_iter=45,
        output_dir="results",
    )
    print("\n>>> Running Systematic Cross-Dataset Scoring Baseline Comparison...")
    run_cross_dataset_baseline_comparison(
        dataset_names=["pima", "breast_cancer", "heart_disease", "ionosphere"],
        seeds=[42, 10, 101, 777, 999],
        max_iter_vqc=60,
        finetune_iter=45,
        output_dir="results",
    )

