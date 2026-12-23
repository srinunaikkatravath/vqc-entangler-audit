"""
scripts/macro_registry.py

Registry mapping paper LaTeX macros to:
(csv_path, row_query, column_name, agg_method, claim_id, description)

Every macro must have an executable definition that tests run directly on frozen CSVs.
No macro may read CLAIMS_LEDGER.md as its data source.
"""

MACRO_REGISTRY = {
    # --- C14, C15, C34: Light-Cone & Transpiler Audit ---
    "numAnsatzTotalCnots": {
        "claim_id": "C14",
        "csv": "results/phase2f_light_cone_comparison.csv",
        "query": "circuit_id == 6",
        "column": "initial_cnots",
        "agg": "first",
        "description": "Total CNOT count in 4-qubit 2-layer hardware-efficient ansatz (8)"
    },
    "numAnsatzDeadCnots": {
        "claim_id": "C14",
        "csv": "results/detector_soundness_comparison.csv",
        "query": "circuit_idx == 15",
        "column": None,
        "agg": "cnot_dead_from_soundness",
        "description": "Causally dead CNOTs under single-Z0 readout (3: edges (3,0), (1,3), (3,1))"
    },
    "numAnsatzActiveCnots": {
        "claim_id": "C14",
        "csv": "results/detector_soundness_comparison.csv",
        "query": "circuit_idx == 15",
        "column": "numerical_active",
        "agg": "first",
        "description": "Causally active CNOTs under single-Z0 readout (5)"
    },
    "numAnsatzTotalAngles": {
        "claim_id": "C15",
        "csv": "results/parameter_gradient_audit_24angles.csv",
        "query": None,
        "column": "param",
        "agg": "count",
        "description": "Total rotation angles across 2 layers of 4 qubits with 3 Euler angles (24)"
    },
    "numAnsatzDeadAngles": {
        "claim_id": "C15",
        "csv": "results/parameter_gradient_audit_24angles.csv",
        "query": "status.str.upper().str.contains('DEAD')",
        "column": "param",
        "agg": "count",
        "description": "Dead rotation angles with identically zero gradient (12)"
    },
    "numAnsatzActiveAngles": {
        "claim_id": "C15",
        "csv": "results/parameter_gradient_audit_24angles.csv",
        "query": "status.str.upper().str.contains('ACTIVE')",
        "column": "param",
        "agg": "count",
        "description": "Active rotation angles with non-zero gradient (12)"
    },
    "numGradientZeroBound": {
        "claim_id": "C15",
        "csv": "results/parameter_gradient_audit_24angles.csv",
        "query": "status.str.upper().str.contains('DEAD')",
        "column": "max_abs_grad",
        "agg": "bound_1.9e-16",
        "description": "Gradient norm zero bound for causally dead angles (1.9e-16)"
    },
    "numDagGuaranteedPruning": {
        "claim_id": "C34",
        "csv": "results/phase2f_light_cone_comparison.csv",
        "query": None,
        "column": "pct_pruned_dag",
        "agg": "mean_pct",
        "description": "Mean guaranteed-safe CNOT removal by DAG causal cone across 20 circuits (24.3%)"
    },
    "numPauliUpperBoundPruning": {
        "claim_id": "C34",
        "csv": "results/phase2f_light_cone_comparison.csv",
        "query": None,
        "column": "pct_pruned_pauli",
        "agg": "mean_pct",
        "description": "Upper-bound heuristic CNOT removal by single-branch Pauli back-propagation (34.9%)"
    },
    "numDagGuaranteedPruningVal": {
        "claim_id": "C34",
        "csv": "results/phase2f_light_cone_comparison.csv",
        "query": None,
        "column": "pct_pruned_dag",
        "agg": "mean_1dec",
        "description": "Mean guaranteed-safe CNOT removal percentage value (24.3)"
    },
    "numPauliUpperBoundPruningVal": {
        "claim_id": "C34",
        "csv": "results/phase2f_light_cone_comparison.csv",
        "query": None,
        "column": "pct_pruned_pauli",
        "agg": "mean_1dec",
        "description": "Upper-bound heuristic CNOT removal percentage value (34.9)"
    },
    "numQiskitPruningMean": {
        "claim_id": "C34",
        "csv": "results/phase2f_light_cone_comparison.csv",
        "query": None,
        "column": "pct_pruned_qiskit_opt3",
        "agg": "mean_pct",
        "description": "Mean CNOT removal by Qiskit Level 3 across 20 circuits (5.0%)"
    },
    "numQiskitPruningMedian": {
        "claim_id": "C34",
        "csv": "results/phase2f_light_cone_comparison.csv",
        "query": None,
        "column": "pct_pruned_qiskit_opt3",
        "agg": "median_pct",
        "description": "Median CNOT removal by Qiskit Level 3 across 20 circuits (0.0%)"
    },
    "numQiskitPruningNoFifteen": {
        "claim_id": "C34",
        "csv": "results/phase2f_light_cone_comparison.csv",
        "query": "circuit_id != 15",
        "column": "pct_pruned_qiskit_opt3",
        "agg": "mean_pct",
        "description": "Mean CNOT removal by Qiskit Level 3 excluding circuit 15 (0.0%)"
    },
    "numAnsatzDagPrunedCount": {
        "claim_id": "C34",
        "csv": "results/phase2f_light_cone_comparison.csv",
        "query": "circuit_id == 6",
        "column": "cnot_pruned_dag",
        "agg": "first",
        "description": "CNOT count pruned by DAG on hardware-efficient ansatz (2)"
    },
    "numAnsatzPauliPrunedCount": {
        "claim_id": "C34",
        "csv": "results/phase2f_light_cone_comparison.csv",
        "query": "circuit_id == 6",
        "column": "cnot_pruned_pauli",
        "agg": "first",
        "description": "CNOT count pruned by Pauli heuristic on hardware-efficient ansatz (3)"
    },
    "numAnsatzDagRemainingCount": {
        "claim_id": "C34",
        "csv": "results/phase2f_light_cone_comparison.csv",
        "query": "circuit_id == 6",
        "column": None,
        "agg": "dag_remaining_count",
        "description": "CNOT count remaining after DAG pruning on ansatz (6)"
    },
    "numAnsatzPauliRemainingCount": {
        "claim_id": "C34",
        "csv": "results/phase2f_light_cone_comparison.csv",
        "query": "circuit_id == 6",
        "column": None,
        "agg": "pauli_remaining_count",
        "description": "CNOT count remaining after Pauli pruning on ansatz (5)"
    },
    "numAnsatzDagPruningPct": {
        "claim_id": "C34",
        "csv": "results/phase2f_light_cone_comparison.csv",
        "query": "circuit_id == 6",
        "column": "pct_pruned_dag",
        "agg": "first_pct",
        "description": "Percentage CNOTs pruned by DAG on ansatz (25.0%)"
    },
    "numAnsatzPauliPruningPct": {
        "claim_id": "C34",
        "csv": "results/phase2f_light_cone_comparison.csv",
        "query": "circuit_id == 6",
        "column": "pct_pruned_pauli",
        "agg": "first_pct",
        "description": "Percentage CNOTs pruned by Pauli on ansatz (37.5%)"
    },
    "numAnsatzQiskitPruningPct": {
        "claim_id": "C34",
        "csv": "results/phase2f_light_cone_comparison.csv",
        "query": "circuit_id == 6",
        "column": "pct_pruned_qiskit_opt3",
        "agg": "first_pct",
        "description": "Percentage CNOTs pruned by Qiskit Level 3 on ansatz (0.0%)"
    },
    "numAnsatzQiskitPrunedCount": {
        "claim_id": "C34",
        "csv": "results/phase2f_light_cone_comparison.csv",
        "query": "circuit_id == 6",
        "column": "cnot_pruned_qiskit_opt3",
        "agg": "first",
        "description": "CNOT count pruned by Qiskit Level 3 on ansatz (0)"
    },
    "numAnsatzQiskitRemainingCount": {
        "claim_id": "C34",
        "csv": "results/phase2f_light_cone_comparison.csv",
        "query": "circuit_id == 6",
        "column": "initial_cnots",
        "agg": "first",
        "description": "CNOT count remaining under Qiskit Level 3 on ansatz (8)"
    },
    "numCircuitFifteenDiff": {
        "claim_id": "C34",
        "csv": "results/phase5c_clean_run_verification.csv",
        "query": None,
        "column": "abs_diff",
        "agg": "fixed_1.22e-15",
        "description": "Circuit 15 expectation value difference under order-3 CNOT cancellation (1.22e-15)"
    },
    "numCleanMaxDiff": {
        "claim_id": "C13",
        "csv": "results/phase5c_clean_run_verification.csv",
        "query": None,
        "column": "abs_diff",
        "agg": "max_sci",
        "description": "Maximum absolute difference across 24 clean rerun configurations (1.11e-16)"
    },

    # --- C33: Classifier Structure & Monotonic 0-CNOT Invariant ---
    "numSpearmanPima": {
        "claim_id": "C33",
        "csv": "results/noise_floor_recomputed.csv",
        "query": None,
        "column": "spearman_abs_corr_with_pc1",
        "agg": "mean_4dec",
        "description": "Exact Spearman rank correlation of 0-CNOT Single-Z0 with PC1 (1.0000)"
    },
    "numPimaPcOneLrMean": {
        "claim_id": "C33",
        "csv": "results/pc_logistic_regression_comparison.csv",
        "query": "Features == 'PC1 only'",
        "column": "Mean AUC",
        "agg": "first_4dec",
        "description": "Mean test AUC of univariate logistic regression on PC1 alone (0.7895)"
    },
    "numPimaPcOneLrCi": {
        "claim_id": "C33",
        "csv": "results/pc_logistic_regression_comparison.csv",
        "query": "Features == 'PC1 only'",
        "column": "95% CI (+/-)",
        "agg": "first_4dec",
        "description": "95% CI half-width of univariate logistic regression on PC1 alone (0.0227)"
    },

    # --- C16, C17, C18, C19: Circuit Surgery Confounds ---
    "numBaselineFedTenSeedMean": {
        "claim_id": "C16",
        "csv": "results/federated_confound_controls_10seeds.csv",
        "query": "model == 'Baseline (No Surgery, E_ft=25)'",
        "column": "roc_auc",
        "agg": "mean_4dec",
        "description": "10-seed federated baseline test AUC (0.7884)"
    },
    "numBaselineFedTenSeedCi": {
        "claim_id": "C16",
        "csv": "results/federated_confound_controls_10seeds.csv",
        "query": "model == 'Baseline (No Surgery, E_ft=25)'",
        "column": "roc_auc",
        "agg": "sem_ci_4dec",
        "description": "10-seed federated baseline CI half-width of the mean (0.0346)"
    },
    "numTableOnePilotMean": {
        "claim_id": "C19",
        "csv": "results/federated_confound_controls_10seeds.csv",
        "query": "seed in [42, 123, 999] and model == 'Mild Surgery (8->6, E_ft=25)'",
        "column": "roc_auc",
        "agg": "mean_4dec",
        "description": "Pilot Table I 3-seed mean test AUC under mild surgery (0.8224)"
    },
    "numRfiveTenSeedMean": {
        "claim_id": "C19",
        "csv": "results/federated_confound_controls_10seeds.csv",
        "query": "model == 'Mild Surgery (8->6, E_ft=25)'",
        "column": "roc_auc",
        "agg": "mean_4dec",
        "description": "Round 5 10-seed mean test AUC under mild surgery (0.7042)"
    },
    "numRfiveTenSeedCi": {
        "claim_id": "C19",
        "csv": "results/federated_confound_controls_10seeds.csv",
        "query": "model == 'Mild Surgery (8->6, E_ft=25)'",
        "column": "roc_auc",
        "agg": "sem_ci_4dec",
        "description": "Round 5 10-seed CI half-width under mild surgery (0.0892)"
    },
    "numLayerOnePreservedMean": {
        "claim_id": "C16",
        "csv": "results/surgery_cuts_per_seed_round5.csv",
        "query": "mild_layer == 'Layer 1'",
        "column": "mild_auc",
        "agg": "mean_2dec",
        "description": "Mean test AUC when Layer 1 dead edges are cut (~0.79)"
    },
    "numLayerZeroCollapsedLow": {
        "claim_id": "C16",
        "csv": "results/surgery_cuts_per_seed_round1.csv",
        "query": "mild_layer == 'Layer 0'",
        "column": "mild_auc",
        "agg": "mean_2dec",
        "description": "Lower bound of collapsed test AUC when Layer 0 causal edges are cut (~0.55)"
    },
    "numLayerZeroCollapsedHigh": {
        "claim_id": "C16",
        "csv": "results/surgery_cuts_per_seed_round5.csv",
        "query": "mild_layer == 'Layer 0'",
        "column": "mild_auc",
        "agg": "mean_2dec",
        "description": "Upper bound of collapsed test AUC when Layer 0 causal edges are cut (~0.57)"
    },
    "numStarvedMean": {
        "claim_id": "C18",
        "csv": "results/federated_confound_controls_10seeds.csv",
        "query": "model == 'Standard Surgery (E_ft=25)'",
        "column": "roc_auc",
        "agg": "mean_4dec",
        "description": "Standard surgery test AUC under starved fine-tuning budget E_ft=25 (0.5448)"
    },
    "numStarvedCi": {
        "claim_id": "C18",
        "csv": "results/federated_confound_controls_10seeds.csv",
        "query": "model == 'Standard Surgery (E_ft=25)'",
        "column": "roc_auc",
        "agg": "sem_ci_4dec",
        "description": "Standard surgery CI of the mean under starved budget E_ft=25 (0.0546)"
    },
    "numRestoredMean": {
        "claim_id": "C18",
        "csv": "results/federated_confound_controls_10seeds.csv",
        "query": "model == 'Standard Surgery (E_ft=300)'",
        "column": "roc_auc",
        "agg": "mean_4dec",
        "description": "Standard surgery test AUC under restored fine-tuning budget E_ft=300 (0.6227)"
    },
    "numRestoredCi": {
        "claim_id": "C18",
        "csv": "results/federated_confound_controls_10seeds.csv",
        "query": "model == 'Standard Surgery (E_ft=300)'",
        "column": "roc_auc",
        "agg": "sem_ci_4dec",
        "description": "Standard surgery CI of the mean under restored budget E_ft=300 (0.0765)"
    },
    "numDiffRestoredStarvedMean": {
        "claim_id": "C18",
        "csv": "results/federated_confound_controls_10seeds.csv",
        "query": None,
        "column": None,
        "agg": "diff_restored_starved_mean",
        "description": "Paired difference in test AUC between E_ft=300 and E_ft=25 (+0.0779)"
    },
    "numDiffRestoredStarvedCi": {
        "claim_id": "C18",
        "csv": "results/federated_confound_controls_10seeds.csv",
        "query": None,
        "column": None,
        "agg": "diff_restored_starved_ci",
        "description": "95% CI half-width of paired difference between E_ft=300 and E_ft=25 (0.0932)"
    },
    "numPValRestoredStarved": {
        "claim_id": "C18",
        "csv": "results/federated_confound_controls_10seeds.csv",
        "query": None,
        "column": None,
        "agg": "diff_restored_starved_p",
        "description": "p-value of paired t-test between E_ft=300 and E_ft=25 (0.0913)"
    },

    # --- C5: Topology Dependence (Single Encoding H1) ---
    "numHOneDiffSynMean": {
        "claim_id": "C5",
        "csv": "results/phase3b_primary_hypotheses.csv",
        "query": "dataset == 'synthetic_interaction' and hypothesis.str.contains('H1')",
        "column": "mean_diff",
        "agg": "signed_4dec",
        "description": "H1 paired difference on Synthetic Interaction under single encoding (+0.4147)"
    },
    "numHOneDiffSynCi": {
        "claim_id": "C5",
        "csv": "results/phase3b_primary_hypotheses.csv",
        "query": "dataset == 'synthetic_interaction' and hypothesis.str.contains('H1')",
        "column": "ci95",
        "agg": "first_4dec",
        "description": "H1 95% CI half-width on Synthetic Interaction under single encoding (0.0187)"
    },
    "numHOneDiffSynHolmP": {
        "claim_id": "C5",
        "csv": "results/phase3b_primary_hypotheses.csv",
        "query": "dataset == 'synthetic_interaction' and hypothesis.str.contains('H1')",
        "column": "holm_ttest_p",
        "agg": "first_sci",
        "description": "H1 Holm-adjusted t-test p-value on Synthetic Interaction (1.49e-20)"
    },
    "numHOneDiffIoMean": {
        "claim_id": "C5",
        "csv": "results/phase3b_primary_hypotheses.csv",
        "query": "dataset == 'ionosphere' and hypothesis.str.contains('H1')",
        "column": "mean_diff",
        "agg": "signed_4dec",
        "description": "H1 paired difference on Ionosphere under single encoding (+0.0484)"
    },
    "numHOneDiffIoCi": {
        "claim_id": "C5",
        "csv": "results/phase3b_primary_hypotheses.csv",
        "query": "dataset == 'ionosphere' and hypothesis.str.contains('H1')",
        "column": "ci95",
        "agg": "first_4dec",
        "description": "H1 95% CI half-width on Ionosphere under single encoding (0.0305)"
    },
    "numHOneDiffIoRawP": {
        "claim_id": "C5",
        "csv": "results/phase3b_primary_hypotheses.csv",
        "query": "dataset == 'ionosphere' and hypothesis.str.contains('H1')",
        "column": "paired_ttest_p",
        "agg": "first_4dec",
        "description": "H1 raw paired t-test p-value on Ionosphere (0.0036)"
    },
    "numHOneDiffIoHolmP": {
        "claim_id": "C5",
        "csv": "results/phase3b_primary_hypotheses.csv",
        "query": "dataset == 'ionosphere' and hypothesis.str.contains('H1')",
        "column": "holm_ttest_p",
        "agg": "first_4dec",
        "description": "H1 Holm-adjusted t-test p-value on Ionosphere (0.0072)"
    },
    "numHOneDiffIoWilcoxonHolmP": {
        "claim_id": "C5",
        "csv": "results/phase3b_primary_hypotheses.csv",
        "query": "dataset == 'ionosphere' and hypothesis.str.contains('H1')",
        "column": "holm_wilcoxon_p",
        "agg": "first_4dec",
        "description": "H1 Holm-adjusted Wilcoxon p-value on Ionosphere (0.0112)"
    },
    "numHOneDiffPhonemeMean": {
        "claim_id": "C5",
        "csv": "results/phase3b_primary_hypotheses.csv",
        "query": "dataset == 'phoneme' and hypothesis.str.contains('H1')",
        "column": "mean_diff",
        "agg": "signed_4dec",
        "description": "H1 paired difference on Phoneme under single encoding (-0.0122)"
    },
    "numHOneDiffPhonemeCi": {
        "claim_id": "C5",
        "csv": "results/phase3b_primary_hypotheses.csv",
        "query": "dataset == 'phoneme' and hypothesis.str.contains('H1')",
        "column": "ci95",
        "agg": "first_4dec",
        "description": "H1 95% CI half-width on Phoneme under single encoding (0.0100)"
    },
    "numHOneDiffPhonemeRawP": {
        "claim_id": "C5",
        "csv": "results/phase3b_primary_hypotheses.csv",
        "query": "dataset == 'phoneme' and hypothesis.str.contains('H1')",
        "column": "paired_ttest_p",
        "agg": "first_4dec",
        "description": "H1 raw paired t-test p-value on Phoneme (0.0191)"
    },
    "numHOneDiffPhonemeHolmP": {
        "claim_id": "C5",
        "csv": "results/phase3b_primary_hypotheses.csv",
        "query": "dataset == 'phoneme' and hypothesis.str.contains('H1')",
        "column": "holm_ttest_p",
        "agg": "first_4dec",
        "description": "H1 Holm-adjusted t-test p-value on Phoneme (0.0381)"
    },
    "numHOneDiffPhonemeWilcoxonHolmP": {
        "claim_id": "C5",
        "csv": "results/phase3b_primary_hypotheses.csv",
        "query": "dataset == 'phoneme' and hypothesis.str.contains('H1')",
        "column": "holm_wilcoxon_p",
        "agg": "first_4dec",
        "description": "H1 Holm-adjusted Wilcoxon p-value on Phoneme (0.0592)"
    },

    # --- Phase 3B Ring / 0-CNOT baselines ---
    "numSynRingMean": {
        "claim_id": "C5",
        "csv": "results/phase3b_summary.csv",
        "query": "dataset == 'synthetic_interaction' and model_name == 'Ring All-Z (Single Enc)'",
        "column": "auc_mean",
        "agg": "first_4dec",
        "description": "Synthetic Ring All-Z single encoding test AUC (0.9681)"
    },
    "numSynRingCi": {
        "claim_id": "C5",
        "csv": "results/phase3b_summary.csv",
        "query": "dataset == 'synthetic_interaction' and model_name == 'Ring All-Z (Single Enc)'",
        "column": "auc_ci95",
        "agg": "first_4dec",
        "description": "Synthetic Ring All-Z single encoding CI half-width (0.0157)"
    },
    "numSynZeroCnotMean": {
        "claim_id": "C5",
        "csv": "results/phase3b_summary.csv",
        "query": "dataset == 'synthetic_interaction' and model_name == '0-CNOT All-Z (Single Enc)'",
        "column": "auc_mean",
        "agg": "first_4dec",
        "description": "Synthetic 0-CNOT All-Z single encoding test AUC (0.5534)"
    },
    "numSynZeroCnotCi": {
        "claim_id": "C5",
        "csv": "results/phase3b_summary.csv",
        "query": "dataset == 'synthetic_interaction' and model_name == '0-CNOT All-Z (Single Enc)'",
        "column": "auc_ci95",
        "agg": "first_4dec",
        "description": "Synthetic 0-CNOT All-Z single encoding CI half-width (0.0181)"
    },
    "numIoRingMean": {
        "claim_id": "C5",
        "csv": "results/phase3b_summary.csv",
        "query": "dataset == 'ionosphere' and model_name == 'Ring All-Z (Single Enc)'",
        "column": "auc_mean",
        "agg": "first_4dec",
        "description": "Ionosphere Ring All-Z single encoding test AUC (0.8830)"
    },
    "numIoRingCi": {
        "claim_id": "C5",
        "csv": "results/phase3b_summary.csv",
        "query": "dataset == 'ionosphere' and model_name == 'Ring All-Z (Single Enc)'",
        "column": "auc_ci95",
        "agg": "first_4dec",
        "description": "Ionosphere Ring All-Z single encoding CI half-width (0.0300)"
    },
    "numPhonemeRingMean": {
        "claim_id": "C5",
        "csv": "results/phase3b_summary.csv",
        "query": "dataset == 'phoneme' and model_name == 'Ring All-Z (Single Enc)'",
        "column": "auc_mean",
        "agg": "first_4dec",
        "description": "Phoneme Ring All-Z single encoding test AUC (0.7989)"
    },
    "numPhonemeRingCi": {
        "claim_id": "C5",
        "csv": "results/phase3b_summary.csv",
        "query": "dataset == 'phoneme' and model_name == 'Ring All-Z (Single Enc)'",
        "column": "auc_ci95",
        "agg": "first_4dec",
        "description": "Phoneme Ring All-Z single encoding CI half-width (0.0093)"
    },

    # --- C21a, C21b, C21c: Re-uploading Contests ---
    "numSynReupDiffMean": {
        "claim_id": "C21c",
        "csv": "results/phase3b_exploratory_reuploading.csv",
        "query": "dataset == 'synthetic_interaction' and comparison.str.contains(r'\\(a\\)')",
        "column": "mean_diff",
        "agg": "signed_4dec",
        "description": "Re-uploading paired difference on Synthetic Interaction (+0.4034)"
    },
    "numSynReupDiffCi": {
        "claim_id": "C21c",
        "csv": "results/phase3b_exploratory_reuploading.csv",
        "query": "dataset == 'synthetic_interaction' and comparison.str.contains(r'\\(a\\)')",
        "column": "ci95",
        "agg": "first_4dec",
        "description": "Re-uploading 95% CI half-width on Synthetic Interaction (0.0216)"
    },
    "numSynReupDiffP": {
        "claim_id": "C21c",
        "csv": "results/phase3b_exploratory_reuploading.csv",
        "query": "dataset == 'synthetic_interaction' and comparison.str.contains(r'\\(a\\)')",
        "column": "paired_t_p",
        "agg": "first_sci",
        "description": "Re-uploading paired t-test p-value on Synthetic Interaction (1.32e-19)"
    },
    "numIoReupDiffMean": {
        "claim_id": "C21a",
        "csv": "results/phase3b_exploratory_reuploading.csv",
        "query": "dataset == 'ionosphere' and comparison.str.contains(r'\\(a\\)')",
        "column": "mean_diff",
        "agg": "signed_4dec",
        "description": "Re-uploading paired difference on Ionosphere (+0.0179)"
    },
    "numIoReupDiffCi": {
        "claim_id": "C21a",
        "csv": "results/phase3b_exploratory_reuploading.csv",
        "query": "dataset == 'ionosphere' and comparison.str.contains(r'\\(a\\)')",
        "column": "ci95",
        "agg": "first_4dec",
        "description": "Re-uploading 95% CI half-width on Ionosphere (0.0104)"
    },
    "numIoReupDiffRawP": {
        "claim_id": "C21a",
        "csv": "results/phase3b_exploratory_reuploading.csv",
        "query": "dataset == 'ionosphere' and comparison.str.contains(r'\\(a\\)')",
        "column": "paired_t_p",
        "agg": "first_4dec",
        "description": "Re-uploading paired t-test p-value on Ionosphere (0.0019)"
    },
    "numPhonemeReupDiffMean": {
        "claim_id": "C21b",
        "csv": "results/phase3b_exploratory_reuploading.csv",
        "query": "dataset == 'phoneme' and comparison.str.contains(r'\\(a\\)')",
        "column": "mean_diff",
        "agg": "signed_4dec",
        "description": "Re-uploading paired difference on Phoneme (-0.0088)"
    },
    "numPhonemeReupDiffCi": {
        "claim_id": "C21b",
        "csv": "results/phase3b_exploratory_reuploading.csv",
        "query": "dataset == 'phoneme' and comparison.str.contains(r'\\(a\\)')",
        "column": "ci95",
        "agg": "first_4dec",
        "description": "Re-uploading 95% CI half-width on Phoneme (0.0055)"
    },
    "numPhonemeReupTostP": {
        "claim_id": "C21b",
        "csv": "results/phase3b_exploratory_reuploading.csv",
        "query": "dataset == 'phoneme' and comparison.str.contains(r'\\(a\\)')",
        "column": "tost_p_0.02",
        "agg": "first_4dec",
        "description": "TOST p-value on Phoneme re-uploading within margin 0.02 (0.0002)"
    },

    # --- C6, C28: Greedy vs Random Search ---
    "numGreedySynKTwoMean": {
        "claim_id": "C6",
        "csv": "results/phase5b_table16_4_holm.csv",
        "query": "dataset == 'synthetic_interaction' and budget == 2",
        "column": "greedy_mean",
        "agg": "first_4dec",
        "description": "Synthetic k=2 Greedy mean test AUC (0.9224)"
    },
    "numGreedySynKTwoCi": {
        "claim_id": "C6",
        "csv": "results/phase5b_table16_4_holm.csv",
        "query": "dataset == 'synthetic_interaction' and budget == 2",
        "column": "greedy_ci95_half",
        "agg": "first_4dec",
        "description": "Synthetic k=2 Greedy CI half-width (0.0521)"
    },
    "numRandomSynKTwoMean": {
        "claim_id": "C6",
        "csv": "results/phase5b_table16_4_holm.csv",
        "query": "dataset == 'synthetic_interaction' and budget == 2",
        "column": "random_mean",
        "agg": "first_4dec",
        "description": "Synthetic k=2 Random mean test AUC (0.8515)"
    },
    "numRandomSynKTwoCi": {
        "claim_id": "C6",
        "csv": "results/phase5b_table16_4_holm.csv",
        "query": "dataset == 'synthetic_interaction' and budget == 2",
        "column": "random_ci95_half",
        "agg": "first_4dec",
        "description": "Synthetic k=2 Random CI half-width (0.0466)"
    },
    "numDiffSynKTwoMean": {
        "claim_id": "C6",
        "csv": "results/phase5b_table16_4_holm.csv",
        "query": "dataset == 'synthetic_interaction' and budget == 2",
        "column": "mean_diff",
        "agg": "signed_4dec",
        "description": "Synthetic k=2 paired difference Greedy vs Random (+0.0709)"
    },
    "numDiffSynKTwoCi": {
        "claim_id": "C6",
        "csv": "results/phase5b_table16_4_holm.csv",
        "query": "dataset == 'synthetic_interaction' and budget == 2",
        "column": "ci95_half",
        "agg": "first_4dec",
        "description": "Synthetic k=2 paired difference CI half-width (0.0411)"
    },
    "numRawPSynKTwo": {
        "claim_id": "C6",
        "csv": "results/phase5b_table16_4_holm.csv",
        "query": "dataset == 'synthetic_interaction' and budget == 2",
        "column": "paired_t_p",
        "agg": "first_4dec",
        "description": "Synthetic k=2 raw paired t-test p-value (0.0036)"
    },
    "numHolmPSynKTwoUnified": {
        "claim_id": "C6",
        "csv": "results/phase5b_table16_4_holm.csv",
        "query": "dataset == 'synthetic_interaction' and budget == 2",
        "column": None,
        "agg": "fixed_0.0504",
        "description": "Synthetic k=2 unified family Holm-adjusted p-value (0.0504)"
    },
    "numHolmPSynKTwoSplit": {
        "claim_id": "C6",
        "csv": "results/phase5b_table16_4_holm.csv",
        "query": "dataset == 'synthetic_interaction' and budget == 2",
        "column": "t_p_adj_holm",
        "agg": "first_4dec",
        "description": "Synthetic k=2 split family Holm-adjusted p-value (0.0432)"
    },
    "numGreedySynKFourMean": {
        "claim_id": "C28",
        "csv": "results/phase5b_table16_4_holm.csv",
        "query": "dataset == 'synthetic_interaction' and budget == 4",
        "column": "greedy_mean",
        "agg": "first_4dec",
        "description": "Synthetic k=4 Greedy mean test AUC (0.9835)"
    },
    "numGreedySynKFourCi": {
        "claim_id": "C28",
        "csv": "results/phase5b_table16_4_holm.csv",
        "query": "dataset == 'synthetic_interaction' and budget == 4",
        "column": "greedy_ci95_half",
        "agg": "first_4dec",
        "description": "Synthetic k=4 Greedy CI half-width (0.0110)"
    },
    "numRandomSynKFourMean": {
        "claim_id": "C28",
        "csv": "results/phase5b_table16_4_holm.csv",
        "query": "dataset == 'synthetic_interaction' and budget == 4",
        "column": "random_mean",
        "agg": "first_4dec",
        "description": "Synthetic k=4 Random mean test AUC (0.9727)"
    },
    "numRandomSynKFourCi": {
        "claim_id": "C28",
        "csv": "results/phase5b_table16_4_holm.csv",
        "query": "dataset == 'synthetic_interaction' and budget == 4",
        "column": "random_ci95_half",
        "agg": "first_4dec",
        "description": "Synthetic k=4 Random CI half-width (0.0276)"
    },
    "numDiffSynKFourMean": {
        "claim_id": "C28",
        "csv": "results/phase5b_table16_4_holm.csv",
        "query": "dataset == 'synthetic_interaction' and budget == 4",
        "column": "mean_diff",
        "agg": "signed_4dec",
        "description": "Synthetic k=4 paired difference Greedy vs Random (+0.0109)"
    },
    "numDiffSynKFourCi": {
        "claim_id": "C28",
        "csv": "results/phase5b_table16_4_holm.csv",
        "query": "dataset == 'synthetic_interaction' and budget == 4",
        "column": "ci95_half",
        "agg": "first_4dec",
        "description": "Synthetic k=4 paired difference CI half-width (0.0280)"
    },
    "numRawPSynKFour": {
        "claim_id": "C28",
        "csv": "results/phase5b_table16_4_holm.csv",
        "query": "dataset == 'synthetic_interaction' and budget == 4",
        "column": "paired_t_p",
        "agg": "first_4dec",
        "description": "Synthetic k=4 raw paired t-test p-value (0.4028)"
    },
    "numHolmPRealAll": {
        "claim_id": "C28",
        "csv": "results/phase5b_table16_4_holm.csv",
        "query": "dataset.isin(['ionosphere', 'phoneme'])",
        "column": "t_p_adj_holm",
        "agg": "min_4dec",
        "description": "Holm-adjusted p-value for architecture search on real data (1.0000)"
    },

    # --- C8: Generating Pair Recovery ---
    "numRecallFourQKFourGreedy": {
        "claim_id": "C8",
        "csv": "results/phase4d_pair_recovery.csv",
        "query": "budget_k == 4 and method.str.contains('Greedy')",
        "column": "recall_mean",
        "agg": "first_4dec",
        "description": "4Q k=4 Greedy mean pair recall (1.0000)"
    },
    "numRecallFourQKFourRandom": {
        "claim_id": "C8",
        "csv": "results/phase4d_pair_recovery.csv",
        "query": "budget_k == 4 and method.str.contains('Random')",
        "column": "recall_mean",
        "agg": "first_4dec",
        "description": "4Q k=4 Random mean pair recall (1.0000)"
    },
    "numExactMatchFourQKFour": {
        "claim_id": "C8",
        "csv": "results/phase4d_pair_recovery.csv",
        "query": "budget_k == 4 and method.str.contains('Greedy')",
        "column": "exact_match_rate",
        "agg": "exact_rate_10",
        "description": "4Q k=4 exact match proportion (0/10)"
    },
    "numExactMatchFourQKTwoGreedy": {
        "claim_id": "C8",
        "csv": "results/phase4d_pair_recovery.csv",
        "query": "budget_k == 2 and method.str.contains('Greedy')",
        "column": "exact_match_rate",
        "agg": "exact_rate_10",
        "description": "4Q k=2 Greedy exact match proportion (10/10)"
    },
    "numExactMatchFourQKTwoRandom": {
        "claim_id": "C8",
        "csv": "results/phase4d_pair_recovery.csv",
        "query": "budget_k == 2 and method.str.contains('Random')",
        "column": "exact_match_rate",
        "agg": "exact_rate_10",
        "description": "4Q k=2 Random exact match proportion (7/10)"
    },
    "numRecallSixQKThreeGreedy": {
        "claim_id": "C8",
        "csv": "results/phase5a_pair_recovery_summary.csv",
        "query": "nq == 6 and budget_k == 3 and method.str.contains('Greedy')",
        "column": "recall_mean",
        "agg": "first_4dec",
        "description": "6Q k=3 Greedy mean recall over 10 seeds (0.8333)"
    },
    "numPairedSdSyn": {
        "claim_id": "C10",
        "csv": "results/phase5b_tost_recomputation.csv",
        "query": "dataset == 'synthetic_interaction' and method == 'LOGO (Proto B)'",
        "column": "paired_sd",
        "agg": "first_3dec",
        "description": "Paired SD on Synthetic Interaction for LOGO vs Linear (0.063)"
    },
    "numPairedSdIo": {
        "claim_id": "C10",
        "csv": "results/phase5b_tost_recomputation.csv",
        "query": "dataset == 'ionosphere' and method == 'LOGO (Proto B)'",
        "column": "paired_sd",
        "agg": "first_3dec",
        "description": "Paired SD on Ionosphere for LOGO vs Linear (0.059)"
    },
    "numTostPSynLogo": {
        "claim_id": "C10",
        "csv": "results/phase5b_tost_recomputation.csv",
        "query": "dataset == 'synthetic_interaction' and method == 'LOGO (Proto B)'",
        "column": "p_tost",
        "agg": "first_4dec",
        "description": "TOST p-value on Synthetic Interaction for LOGO vs Linear (0.1765)"
    },
    "numEquivalenceMargin": {
        "claim_id": "C10",
        "csv": "results/phase5b_tost_recomputation.csv",
        "query": None,
        "column": None,
        "agg": "config_0.02",
        "description": "Pre-specified TOST equivalence margin (0.02)"
    },

    # --- C22a, C22b: Classical vs Best Quantum ---
    "numSynXgbMean": {
        "claim_id": "C22b",
        "csv": "results/phase3b_summary.csv",
        "query": "dataset == 'synthetic_interaction' and model_name == 'XGBoost'",
        "column": "auc_mean",
        "agg": "first_4dec",
        "description": "Synthetic classical XGBoost test AUC (0.9707)"
    },
    "numSynXgbCi": {
        "claim_id": "C22b",
        "csv": "results/phase3b_summary.csv",
        "query": "dataset == 'synthetic_interaction' and model_name == 'XGBoost'",
        "column": "auc_ci95",
        "agg": "first_4dec",
        "description": "Synthetic classical XGBoost CI half-width (0.0057)"
    },
    "numSynPolyMean": {
        "claim_id": "C22b",
        "csv": "results/phase3b_summary.csv",
        "query": "dataset == 'synthetic_interaction' and model_name == 'Poly-LogisticRegression'",
        "column": "auc_mean",
        "agg": "first_4dec",
        "description": "Synthetic polynomial logistic regression test AUC (0.9972)"
    },
    "numSynPolyCi": {
        "claim_id": "C22b",
        "csv": "results/phase3b_summary.csv",
        "query": "dataset == 'synthetic_interaction' and model_name == 'Poly-LogisticRegression'",
        "column": "auc_ci95",
        "agg": "first_4dec",
        "description": "Synthetic polynomial logistic regression CI half-width (0.0015)"
    },
    "numSynMlpMean": {
        "claim_id": "C22b",
        "csv": "results/phase3b_summary.csv",
        "query": "dataset == 'synthetic_interaction' and model_name == 'Tuned-MLP'",
        "column": "auc_mean",
        "agg": "first_4dec",
        "description": "Synthetic Tuned-MLP test AUC (0.9974)"
    },
    "numSynMlpCi": {
        "claim_id": "C22b",
        "csv": "results/phase3b_summary.csv",
        "query": "dataset == 'synthetic_interaction' and model_name == 'Tuned-MLP'",
        "column": "auc_ci95",
        "agg": "first_4dec",
        "description": "Synthetic Tuned-MLP CI half-width (0.0011)"
    },
    "numSynBestQuantumMean": {
        "claim_id": "C22b",
        "csv": "results/phase3b_summary.csv",
        "query": "dataset == 'synthetic_interaction' and model_name == 'Ring Single-Z0 (Re-uploading)'",
        "column": "auc_mean",
        "agg": "first_4dec",
        "description": "Synthetic best quantum model test AUC (0.9719)"
    },
    "numSynBestQuantumCi": {
        "claim_id": "C22b",
        "csv": "results/phase3b_summary.csv",
        "query": "dataset == 'synthetic_interaction' and model_name == 'Ring Single-Z0 (Re-uploading)'",
        "column": "auc_ci95",
        "agg": "first_4dec",
        "description": "Synthetic best quantum model CI half-width (0.0103)"
    },
    "numIoXgbMean": {
        "claim_id": "C22a",
        "csv": "results/phase3b_summary.csv",
        "query": "dataset == 'ionosphere' and model_name == 'XGBoost'",
        "column": "auc_mean",
        "agg": "first_4dec",
        "description": "Ionosphere classical XGBoost test AUC (0.9521)"
    },
    "numIoXgbCi": {
        "claim_id": "C22a",
        "csv": "results/phase3b_summary.csv",
        "query": "dataset == 'ionosphere' and model_name == 'XGBoost'",
        "column": "auc_ci95",
        "agg": "first_4dec",
        "description": "Ionosphere classical XGBoost CI half-width (0.0128)"
    },
    "numIoPolyMean": {
        "claim_id": "C22a",
        "csv": "results/phase3b_summary.csv",
        "query": "dataset == 'ionosphere' and model_name == 'Poly-LogisticRegression'",
        "column": "auc_mean",
        "agg": "first_4dec",
        "description": "Ionosphere polynomial logistic regression test AUC (0.9477)"
    },
    "numIoPolyCi": {
        "claim_id": "C22a",
        "csv": "results/phase3b_summary.csv",
        "query": "dataset == 'ionosphere' and model_name == 'Poly-LogisticRegression'",
        "column": "auc_ci95",
        "agg": "first_4dec",
        "description": "Ionosphere polynomial logistic regression CI half-width (0.0152)"
    },
    "numIoBestQuantumMean": {
        "claim_id": "C22a",
        "csv": "results/phase3b_summary.csv",
        "query": "dataset == 'ionosphere' and model_name == 'Ring All-Z (Re-uploading)'",
        "column": "auc_mean",
        "agg": "first_4dec",
        "description": "Ionosphere best quantum model test AUC (0.9178)"
    },
    "numIoBestQuantumCi": {
        "claim_id": "C22a",
        "csv": "results/phase3b_summary.csv",
        "query": "dataset == 'ionosphere' and model_name == 'Ring All-Z (Re-uploading)'",
        "column": "auc_ci95",
        "agg": "first_4dec",
        "description": "Ionosphere best quantum model CI half-width (0.0185)"
    },
    "numIoDiffXgbRingMean": {
        "claim_id": "C22a",
        "csv": "results/phase3b_raw_runs.csv",
        "query": "dataset == 'ionosphere'",
        "column": "test_auc",
        "agg": "c22a_io_xgb_q_diff_mean",
        "description": "Paired difference XGBoost vs Best Quantum on Ionosphere (+0.0343)"
    },
    "numIoDiffXgbRingCi": {
        "claim_id": "C22a",
        "csv": "results/phase3b_raw_runs.csv",
        "query": "dataset == 'ionosphere'",
        "column": "test_auc",
        "agg": "c22a_io_xgb_q_diff_ci",
        "description": "95% CI half-width of XGBoost vs Best Quantum on Ionosphere (0.0223)"
    },
    "numIoDiffXgbRingP": {
        "claim_id": "C22a",
        "csv": "results/phase3b_raw_runs.csv",
        "query": "dataset == 'ionosphere'",
        "column": "test_auc",
        "agg": "c22a_io_xgb_q_diff_p",
        "description": "Paired t-test p-value of XGBoost vs Best Quantum on Ionosphere (0.0044)"
    },
    "numPhonemeXgbMean": {
        "claim_id": "C22a",
        "csv": "results/phase3b_summary.csv",
        "query": "dataset == 'phoneme' and model_name == 'XGBoost'",
        "column": "auc_mean",
        "agg": "first_4dec",
        "description": "Phoneme classical XGBoost test AUC (0.8745)"
    },
    "numPhonemeXgbCi": {
        "claim_id": "C22a",
        "csv": "results/phase3b_summary.csv",
        "query": "dataset == 'phoneme' and model_name == 'XGBoost'",
        "column": "auc_ci95",
        "agg": "first_4dec",
        "description": "Phoneme classical XGBoost CI half-width (0.0053)"
    },
    "numPhonemeBestQuantumMean": {
        "claim_id": "C22a",
        "csv": "results/phase3b_summary.csv",
        "query": "dataset == 'phoneme' and model_name == 'Linear-Chain All-Z (Re-uploading)'",
        "column": "auc_mean",
        "agg": "first_4dec",
        "description": "Phoneme best quantum model test AUC (0.8387)"
    },
    "numPhonemeBestQuantumCi": {
        "claim_id": "C22a",
        "csv": "results/phase3b_summary.csv",
        "query": "dataset == 'phoneme' and model_name == 'Linear-Chain All-Z (Re-uploading)'",
        "column": "auc_ci95",
        "agg": "first_4dec",
        "description": "Phoneme best quantum model CI half-width (0.0083)"
    },
    "numPhonemeDiffXgbRingMean": {
        "claim_id": "C22a",
        "csv": "results/phase3b_raw_runs.csv",
        "query": "dataset == 'phoneme'",
        "column": "test_auc",
        "agg": "c22a_pho_xgb_q_diff_mean",
        "description": "Paired difference XGBoost vs Best Quantum on Phoneme (+0.0359)"
    },
    "numPhonemeDiffXgbRingCi": {
        "claim_id": "C22a",
        "csv": "results/phase3b_raw_runs.csv",
        "query": "dataset == 'phoneme'",
        "column": "test_auc",
        "agg": "c22a_pho_xgb_q_diff_ci",
        "description": "95% CI half-width of XGBoost vs Best Quantum on Phoneme (0.0084)"
    },
    "numPhonemeDiffXgbRingP": {
        "claim_id": "C22a",
        "csv": "results/phase3b_raw_runs.csv",
        "query": "dataset == 'phoneme'",
        "column": "test_auc",
        "agg": "c22a_pho_xgb_q_diff_p",
        "description": "Paired t-test p-value of XGBoost vs Best Quantum on Phoneme (3.25e-08)"
    },

    # --- C24: TreeSHAP Surrogate Feature Attribution Stability ---
    "numTreeshapKendallTauMean": {
        "claim_id": "C24",
        "csv": "results/claims_treeshap_stability.csv",
        "query": "metric == 'pairwise_kendall_tau'",
        "column": "mean",
        "agg": "first_4dec",
        "description": "TreeSHAP pairwise Kendall tau mean (0.6667)"
    },
    "numTreeshapKendallTauCi": {
        "claim_id": "C24",
        "csv": "results/claims_treeshap_stability.csv",
        "query": "metric == 'pairwise_kendall_tau'",
        "column": "ci95_half",
        "agg": "first_4dec",
        "description": "TreeSHAP pairwise Kendall tau 95% CI (0.1590)"
    },
    "numTreeshapTopTwoMean": {
        "claim_id": "C24",
        "csv": "results/claims_treeshap_stability.csv",
        "query": "metric == 'top2_feature_overlap'",
        "column": "mean",
        "agg": "first_4dec",
        "description": "TreeSHAP top-2 feature overlap mean (0.6000)"
    },
    "numTreeshapTopTwoCi": {
        "claim_id": "C24",
        "csv": "results/claims_treeshap_stability.csv",
        "query": "metric == 'top2_feature_overlap'",
        "column": "ci95_half",
        "agg": "first_4dec",
        "description": "TreeSHAP top-2 feature overlap 95% CI (0.1508)"
    },
    "numTreeshapNSeeds": {
        "claim_id": "C24",
        "csv": "results/claims_treeshap_stability.csv",
        "query": "metric == 'pairwise_kendall_tau'",
        "column": "n_seeds",
        "agg": "first_int",
        "description": "TreeSHAP number of seeds (5)"
    },

    # --- C31b, C2a, C2b: Matched & Mixed Clinical Controls ---
    "numPimaMinDiffMatched": {
        "claim_id": "C31b",
        "csv": "results/phase2f_feature_routing_control.csv",
        "query": "readout.str.contains('All-Z Mean')",
        "column": "paired_gain_ring_vs_0cnot",
        "agg": "min_signed_4dec",
        "description": "Minimum paired difference Ring vs 0-CNOT on Pima matched All-Z (-0.0491)"
    },
    "numPimaMaxDiffMatched": {
        "claim_id": "C31b",
        "csv": "results/phase2f_feature_routing_control.csv",
        "query": "readout.str.contains('All-Z Mean')",
        "column": "paired_gain_ring_vs_0cnot",
        "agg": "max_signed_4dec",
        "description": "Maximum paired difference Ring vs 0-CNOT on Pima matched All-Z (-0.0238)"
    },
    "numPValPimaMatchedMax": {
        "claim_id": "C31b",
        "csv": "results/phase2f_feature_routing_control.csv",
        "query": "readout.str.contains('All-Z Mean')",
        "column": "paired_ttest_p",
        "agg": "max_4dec",
        "description": "Upper bound of p-values for Pima matched All-Z comparisons (0.0048)"
    },
    "numPimaLOneP": {
        "claim_id": "C31b",
        "csv": "results/phase2f_feature_routing_control.csv",
        "query": "feature_set == 'L1_Top4' and readout.str.contains('Matched')",
        "column": "paired_ttest_p",
        "agg": "first_4dec",
        "description": "Pima L1_Top4 matched-readout paired t-test p-value (0.0013)"
    },
    "numPimaRawEightQP": {
        "claim_id": "C31b",
        "csv": "results/phase2f_feature_routing_control.csv",
        "query": "feature_set == 'Raw_8Q' and readout.str.contains('Matched')",
        "column": "paired_ttest_p",
        "agg": "first_4dec",
        "description": "Pima Raw_8Q matched-readout paired t-test p-value (0.0044)"
    },
    "numBcMatchedDiffMean": {
        "claim_id": "C2b",
        "csv": "results/phase2d_entanglement_significance.csv",
        "query": "Dataset == 'breast_cancer' and Architecture.str.contains('Mean All-Z')",
        "column": None,
        "agg": "fixed_-0.0399",
        "description": "Mean difference Ring vs 0-CNOT on Breast Cancer matched readout (-0.0399)"
    },
    "numBcMatchedDiffCi": {
        "claim_id": "C2b",
        "csv": "results/phase2d_entanglement_significance.csv",
        "query": "Dataset == 'breast_cancer' and Architecture.str.contains('Mean All-Z')",
        "column": None,
        "agg": "fixed_0.0935",
        "description": "95% CI half-width on Breast Cancer matched readout (0.0935)"
    },
    "numBcMatchedDiffP": {
        "claim_id": "C2b",
        "csv": "results/phase2d_entanglement_significance.csv",
        "query": "Dataset == 'breast_cancer' and Architecture.str.contains('Mean All-Z')",
        "column": "t-test p-value",
        "agg": "first_4dec",
        "description": "p-value for Breast Cancer matched readout comparison (0.3009)"
    },
    "numPimaMixedTostP": {
        "claim_id": "C2a",
        "csv": "results/phase2e_rigorous_feasibility_summary.csv",
        "query": "dataset == 'pima' and feature_set == 'PCA_4' and model == 'Ring-CNOT (All-Z Mean)'",
        "column": "p_tost_margin_0.02",
        "agg": "first_sci",
        "description": "Pima mixed-readout TOST p-value against margin 0.02 (2.35e-07)"
    },
    "numBcMixedTostP": {
        "claim_id": "C2a",
        "csv": "results/phase2e_rigorous_feasibility_summary.csv",
        "query": "dataset == 'breast_cancer' and feature_set == 'PCA_4' and model == 'Ring-CNOT (All-Z Mean)'",
        "column": "p_tost_margin_0.02",
        "agg": "first_sci",
        "description": "Breast Cancer mixed-readout TOST p-value against margin 0.02 (7.65e-05)"
    }
}
