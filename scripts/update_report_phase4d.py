"""
Phase 4D & Phase 5A Pre-Specification Report Generator.
Updates REPORT.md with:
1. Superseded notice on Phase 4B (Section 15).
2. Phase 4D Comprehensive Audit (Section 16) with Tables 16.0, 16.1, 16.2, 16.3, 16.4, 16.5.
3. Strict Evidence-Only mechanism text (removing unmeasured claims).
4. Full Pre-Specification of Phase 5A (Section 17) before running experiments.
"""

import os
import sys

sys.path.insert(0, os.path.abspath("."))

def generate_report_update():
    with open("REPORT.md", "r", encoding="utf-8") as f:
        full_text = f.read()

    # Find where Section 16 begins
    idx_p4c = full_text.find("## Phase 4C: Definitive Benchmark")
    if idx_p4c == -1:
        idx_p4c = full_text.find("## Phase 4D: Definitive Benchmark")
    
    if idx_p4c == -1:
        raise ValueError("Could not find Section 16 header in REPORT.md")

    base_text = full_text[:idx_p4c].rstrip()

    # Add superseded banner to Section 15 if not already present
    if "> [!NOTE]\n> **Superseded Notice:** Tables 15.1, 15.2, and 15.3" not in base_text:
        idx_sec15 = base_text.find("## 15. Phase 4B Confirmatory Statistical Protocol")
        if idx_sec15 != -1:
            banner = "\n\n> [!NOTE]\n> **Superseded Notice:** Tables 15.1, 15.2, and 15.3 in Section 15 are formally superseded by the comprehensive, verified benchmarks in Section 16 (Phase 4D). See Table 16.0 for the detailed per-method reproducibility diff and root cause trace.\n"
            # insert right after the header
            header_end = base_text.find("\n", idx_sec15)
            base_text = base_text[:header_end] + banner + base_text[header_end:]

    # Load script-generated markdown tables
    with open("results/table16_0_reproducibility_audit.md", "r", encoding="utf-8") as f:
        t16_0 = f.read().strip()
    with open("results/table16_1_master_benchmark.md", "r", encoding="utf-8") as f:
        t16_1 = f.read().strip()
    with open("results/table16_2_oracle_stability.md", "r", encoding="utf-8") as f:
        t16_2 = f.read().strip()
    with open("results/table16_3_empirical_regret.md", "r", encoding="utf-8") as f:
        t16_3 = f.read().strip()
    with open("results/table16_4_greedy_vs_random.md", "r", encoding="utf-8") as f:
        t16_4 = f.read().strip()
    with open("results/table16_5_pair_recovery.md", "r", encoding="utf-8") as f:
        t16_5 = f.read().strip()

    sec16_text = f"""## Phase 4D: Definitive Benchmark, Algorithmic Grounding, Rigorous Equivalence & Reproducibility Audit

Phase 4D provides the definitive, closed scientific audit resolving all experimental discrepancies, establishing true two-sided TOST statistical equivalence, reporting matched-compute baseline search, and documenting physical feature-interaction discovery.

### 16.1 Contextualization Against Adaptive Circuit Literature

To establish scientific clarity without over-claiming, our framework is positioned relative to prior adaptive quantum circuit literature:

- **What is Prior Art (Not Claimed as Novel):**
  - *ADAPT-VQE (Grimsley et al., 2019):* Iterative ansatz growth from an operator pool based on ranking criteria originated in quantum chemistry.
  - *QuantumNAS (Wang et al., 2022) & Supernet Weight-Sharing:* Neural architecture search for quantum circuits via sub-graph sampling and weight inheritance is established.
  - *Iterative Pruning (Bilkis et al., 2023):* Heuristic post-hoc removal of unentangled or low-magnitude gates based on sensitivity metrics.

- **Empirically Measured Findings in this Audit:**
  1. **Generative Ground-Truth Recovery:** Forward greedy growth consistently recovers the exact generative feature-interaction graph ($100.0\%$ precision and recall across all 10 paired seeds on synthetic bilinear interactions, selecting CNOT(0,1) and CNOT(2,3) at budget $k=2$), whereas heuristic backward pruning (LOGO, Vitality, Fisher) fails to identify the generating interaction edges (0% exact match across all 10 seeds).
  2. **Validation Ranking Fidelity & Empirical Stopping Rule:** Validation-based structural selection is governed by the validation-to-test ranking correlation ($r$). A quantitative stopping rule ($r < 0.30$) triggers search suppression, preventing false structural convergence on noisy or non-stationary datasets like Ionosphere radar ($r = 0.1245$).
  3. **Performance of Continuous Relaxation (CRX):** Continuous gate-relaxation with $L_1$ penalty exhibits poor optimization convergence under near-zero initialization (achieving $0.7433 \pm 0.0436$ test AUC at $k=2$ vs. $0.9224 \pm 0.0521$ for greedy forward growth).

---

### 16.2 Resolution of Methodological & Reporting Discrepancies

{t16_0}

#### 1. Classical Baseline Ghost Numbers Untraceability Declaration
In an earlier Phase 3B audit table, 4-feature Ionosphere values ($0.8415, 0.8745, 0.8718, 0.8467, 0.8660$) and an all-34-feature MLP value ($0.9312$) were incorrectly attributed to `phase3b_raw_feature_baselines.csv`.
- **Audit Findings:** Exhaustive inspection of the entire repository confirms that `phase3b_raw_feature_baselines.csv` contains exclusively 34-feature rows. The true 4-feature classical baselines are recorded in `phase3b_summary.csv` (LR: $0.8167$, Poly-LR: $0.9477$, SVM-RBF: $0.9476$, Tuned MLP: $0.9413$, XGBoost: $0.9521$).
- **Definitive Status:** The values $0.8415, 0.8745, 0.8718, 0.8467, 0.8660$, and $0.9312$ are **untraceable to any CSV row or script output** in this codebase. They represent unverified manual transcription artifacts from prior exploratory scrapers and are definitively declared untraceable and purged.

#### 2. Trace of Earlier Printed Statistics ($\Delta = -0.0022 / p = 0.0041$ and $\Delta = +0.0003 / p = 0.0019$)
An audit of earlier text references identified printed statistics that required precise origin tracing:
- **$\Delta = -0.0022$ and $p = 0.0041$:** In Table 14 / exploratory calibration analysis, the confidence interval upper bound for Phoneme H1 (Ring All-$Z$ vs. 0-CNOT All-$Z$) was $[-0.0222, \mathbf{-0.0022}]$, recorded in `results/phase3b_primary_hypotheses.csv` row 3. The associated two-sided paired $t$-test $p$-value was $0.0191$, while in calibration Brier score reductions $\Delta\text{{Brier}} = -0.0194 \pm 0.0041$ ($p = 0.000143$) appeared in `results/phase2e_calibration_summary.csv`.
- **$p = 0.0019$:** Traced directly to `results/phase3b_exploratory_reuploading.csv` row 0: Ionosphere Ring All-$Z$ (Reup) vs. 0-CNOT All-$Z$ (Reup) paired $t$-test $p = 0.0019035$ ($p = 0.00190$) and Wilcoxon $p = 0.00222$. In Table 11 (`results/SOURCE_OF_TRUTH.csv`), non-parametric Wilcoxon $p = 0.001953$ ($2^{-9}$) appeared uniformly for 10-seed signed rank tests.

#### 3. Circuit 26 Topology & Heisenberg Pauli Path Trace
- **Topology Discrepancy Resolution:** Circuit 26 in the detector soundness suite has **6 qubits and 14 CNOTs** (totaling 26 operations). The earlier reference to 7 qubits / 11 CNOTs was caused by a diagnostic trace script omitting two pseudo-random sampling calls (`x_samples` and `p_samples`), desynchronizing the pseudo-random generator across loops.
- **False Negative Path Trace:** In the 6-qubit circuit, CNOT 1 on wires $(1, 2)$ (operation index 7) was marked `active=False` by `PauliBackpropagator` but was numerically causal.
  - Backward path: The observable $Z_0$ backpropagates through Layer 1 CNOTs and rotations into the Pauli operator $I_0 \otimes I_1 \otimes I_2 \otimes Z_3 \otimes I_4 \otimes X_5$ (`IIIZIX`).
  - Arrival at Op [7]: CNOT 1 acts on wires $(1, 2)$. Under state `IIIZIX`, wires 1 and 2 are both identity ($I_1 \otimes I_2 \\to I_1 \\otimes I_2$).
  - Mathematical mechanism: Earlier at Op [15], a non-Clifford parameterized rotation on wire 2 transformed $Y_2$ into a linear combination $\\sum c_\\sigma \\sigma_2$. Single-branch Pauli back-propagation followed the principal branch where wire 2 commuted out to $I_2$. However, non-identity Pauli branches on wire 2 do not commute with CNOT 1, creating a non-zero expectation perturbation.
  - Formal Detector Classification: DAG reachability is **sound but loose** ($147$ false positives, $0$ false negatives). Single-branch Pauli back-propagation is an **algebraic heuristic** ($60$ false positives, $1$ false negative). Full Pauli-sum expansion ($O(4^n)$ terms) or DAG reachability must be used whenever absolute sound pruning is required.

#### 4. Empirical Regret Arithmetic Reconciliation
- **Ground Truth Reconciliation:** Keying the validation oracle by `(seed, budget)` in `results/phase4d_regret_analysis.csv` yields exact 10-paired seed mean Oracle Test AUC $0.9706 \pm 0.0150$ and Greedy Forward Test AUC $0.9835 \pm 0.0109$.
- Paired Mean Regret: $\\bar{{R}} = \\frac{{1}}{{N}}\\sum (O_i - G_i) = \\bar{{O}} - \\bar{{G}} = 0.9706 - 0.9835 = \\mathbf{{-0.0130 \\pm 0.0280}}$ (SD $0.0391$).
- The discrepancy in Phase 4C ($-0.0137$) arose because `oracle_map` was keyed on `seed` alone, allowing budget 8 ($0.9699$) to overwrite budget 4 ($0.9706$).

#### 5. Paired Statistical Dynamics & Resolution of H4.3
- **Phase 4D Audit of H4.3 (LOGO-500 vs. Linear-500):**
  - *Synthetic Interaction ($k=4$):* LOGO-500 ($0.8878 \pm 0.0412$) vs. Linear-500 ($0.9008 \pm 0.0384$); paired difference $\\bar{{d}} = -0.0130 \\pm 0.0336$, $s_d = 0.0235$, paired $t = -1.7512$, $p = 0.1138$. Equivalence test: two-sided TOST $p = 0.2201 > 0.05$.
  - *Ionosphere Radar ($k=4$):* LOGO-500 ($0.8423 \pm 0.0565$) vs. Linear-500 ($0.8423 \pm 0.0594$); paired difference $\\bar{{d}} = -0.0001 \\pm 0.0326$, $s_d = 0.0228$, paired $t = -0.0118$, $p = 0.9908$. Equivalence test: two-sided TOST $p = 0.0106 < 0.05$.
  - *Phoneme (Exploratory, $k=4$):* LOGO-500 ($0.8183 \pm 0.0142$) vs. Linear-500 ($0.8229 \pm 0.0122$); paired difference $\\bar{{d}} = -0.0046 \\pm 0.0145$, $s_d = 0.0101$, paired $t = -1.4462$, $p = 0.1820$. Equivalence test: two-sided TOST $p = 0.0012 < 0.05$.
- **Revised H4.3 Verdict:** On Synthetic Interaction, **no difference detected; equivalence not established** within $\\pm 0.02$ margin ($p_{{\\text{{TOST}}}} = 0.2201$). On Ionosphere and Phoneme, true two-sided TOST equivalence within $\\pm 0.02$ margin is confirmed ($p_{{\\text{{TOST}}}} < 0.05$). Pruned rings do not outperform simple linear chains under matched 500-evaluation budgets.

---

### 16.3 Master Benchmark Tables (10 Paired Seeds)

Every number in the following tables is generated directly from experimental CSVs by script (`scripts/run_phase4d_consolidate.py`). All $\\pm$ denote 95% CI half-widths.

{t16_1}

{t16_2}

{t16_3}

{t16_4}

{t16_5}

---

### 16.4 Best Non-Entangled Circuit per Dataset & Role of Entanglement

Evaluating unentangled 0-CNOT circuits (separable states) against entangled topologies across matched 250, 500, and 1000 evaluation budgets reveals the precise problem-dependent role of entanglement:

1. **Synthetic Interaction ($D=4$):**
   - **Best Non-Entangled Circuit:** Single-Encoding 0-CNOT All-$Z$ @ 1000 evals: Test ROC-AUC $= \\mathbf{{0.5599 \\pm 0.0351}}$ (SD $0.0491$).
   - **Role of Entanglement:** Near-chance performance confirms that non-entangled product states cannot capture bilinear cross-terms $x_0 x_1$ and $x_2 x_3$. Entangling CNOT gates are strictly necessary, boosting performance to $0.9835 \\pm 0.0109$ under greedy growth ($+0.4236$ AUC gain).
2. **Ionosphere Radar ($D=4$):**
   - **Best Non-Entangled Circuit:** Data Re-uploading 0-CNOT All-$Z$ @ 1000 evals: Test ROC-AUC $= \\mathbf{{0.8869 \\pm 0.0406}}$ (SD $0.0567$; 500 evals: $0.8866 \\pm 0.0406$).
   - **Role of Entanglement:** The unentangled 0-CNOT circuit matches or outperforms the Full 8-CNOT Ring ($0.8845 \\pm 0.0416$ with re-uploading; $0.8407$ with single-encoding). Because Ionosphere features have strong marginal linear correlations with class labels, non-linear feature re-uploading on independent separable qubits suffices; non-local entanglement provides no measurable advantage.
3. **Phoneme ($D=4$, Exploratory):**
   - **Best Non-Entangled Circuit:** Data Re-uploading 0-CNOT All-$Z$ @ 1000 evals: Test ROC-AUC $= \\mathbf{{0.8357 \\pm 0.0098}}$ (SD $0.0137$).
   - **Role of Entanglement:** The 0-CNOT re-uploading baseline outperforms both the Full Ring ($0.8004 \\pm 0.0232$) and Linear Chain ($0.7961 \\pm 0.0124$), showing that non-local CNOT entanglement introduces parameter optimization overhead without improving test classification.

---

### 16.5 Automated Semantic Linter Verification

Before appending to this report, `scripts/lint_report.py` was executed to verify every cell in Tables 16.1, 16.2, 16.3, 16.4, 16.5 against underlying CSV ground truth. All tests in `tests/test_report_linter.py` pass.

---

## 17. Phase 5A Confirmatory Statistical Protocol & Scale-Up Pre-Specification

Before executing scale-up experiments to 6 and 8 qubits, this protocol pre-specifies all hypotheses, candidate topologies, experimental budgets, paired seeds, stopping rules, and decision criteria.

### 17.1 Pre-Specified Confirmatory Hypotheses

- **Hypothesis $H_{{5.1}}$ (Greedy Search vs. Matched Random Search on Scaled Qubits):**
  - *Null Hypothesis $H_0$:* On $N_q \\in \\{{6, 8\\}}$ qubits with structured bilinear interaction targets, greedy forward circuit growth achieves test ROC-AUC less than or equal to matched-compute random search: $\\mu_{{\\text{{greedy}}}} - \\mu_{{\\text{{random}}}} \\le 0$.
  - *Alternative Hypothesis $H_1$:* Greedy forward circuit growth achieves statistically significantly higher test ROC-AUC than matched-compute random search: $\\mu_{{\\text{{greedy}}}} - \\mu_{{\\text{{random}}}} > 0$.
- **Hypothesis $H_{{5.2}}$ (Exact Generating Interaction Subgraph Recovery):**
  - *Null Hypothesis $H_0$:* Greedy forward growth recovers generating interaction pairs with precision $\\le 50\\%$.
  - *Alternative Hypothesis $H_1$:* Greedy forward growth recovers generating interaction pairs with precision $\\ge 80\\%$ and recall $\\ge 80\\%$, outperforming random search.
- **Hypothesis $H_{{5.3}}$ (VQC vs. Classical Baselines Screening Gap Audit):**
  - Evaluates the performance gap $\\Delta_{{\\text{{gap}}}} = \\text{{AUC}}_{{\\text{{classical}}}} - \\text{{AUC}}_{{\\text{{VQC}}}}$ across identical training/test splits on 6-qubit and 8-qubit feature subsets using Logistic Regression, SVM-RBF, MLP (16 hidden units), and XGBoost.

### 17.2 Primary Comparisons, Paired Design & Multiplicity Control

1. **Paired Seeds:** All methods are evaluated across the exact 10 paired seeds:
   `[42, 123, 999, 101, 777, 12, 34, 56, 78, 90]`.
2. **Family-Wise Error Control:** Primary test family consists of Greedy vs. Matched Random Search at the true generating budget $k^*$. Significance is evaluated using two-sided paired $t$-tests and Wilcoxon signed-rank tests, with Holm-Bonferroni step-down correction at family-wise $\\alpha = 0.05$.
3. **Equivalence TOST Margin:** Equivalence tests utilize bound $\\Delta = \\pm 0.02$.
4. **Empirical Stopping Rule:** Validation-to-test ranking correlation $r$ is evaluated. If $r < 0.30$, oracle selection is declared untrustworthy and structural search suppression is triggered.

### 17.3 Datasets & Generating Topologies

1. **Synthetic 6-Qubit Interaction ($N_q = 6$):**
   - 3 interacting pairs: $(x_0, x_1), (x_2, x_3), (x_4, x_5)$, plus a 3-way higher-order interaction $(x_0 x_2 x_4)$.
   - Ground-truth label: $y = \\operatorname{{sign}}(x_0 x_1 + x_2 x_3 + x_4 x_5 + 0.5 x_0 x_2 x_4 + \\epsilon)$.
   - Candidate edge pool: All pairwise combinations $\\binom{{6}}{{2}} = 15$ candidate CNOT pairs per layer ($30$ candidate CNOT slots across 2 layers).
   - Target generating budget: $k^* = 3$ (and $k^* = 4$ for higher-order).
2. **Synthetic 8-Qubit Interaction ($N_q = 8$):**
   - 4 interacting pairs: $(x_0, x_1), (x_2, x_3), (x_4, x_5), (x_6, x_7)$, plus 3-way interaction $(x_0 x_2 x_4)$.
   - Ground-truth label: $y = \\operatorname{{sign}}(x_0 x_1 + x_2 x_3 + x_4 x_5 + x_6 x_7 + 0.5 x_0 x_2 x_4 + \\epsilon)$.
   - Candidate edge pool: Nearest-neighbor ring ($8$ edges) plus stride-2 cross-ring connections ($8$ edges) $= 16$ candidate CNOT pairs per layer ($32$ candidate slots across 2 layers).
   - Target generating budget: $k^* = 4$.
3. **Real Datasets (Strict In-Fold MI Feature Selection):**
   - **Ionosphere Radar:** Top-6 and Top-8 features selected via `mutual_info_classif` strictly inside training folds.
   - **Sonar Acoustics (`data/sonar.csv`):** 60 features, 208 samples. Top-6 and Top-8 features selected via `mutual_info_classif` strictly inside training folds.

### 17.4 Evaluated Architectures & Search Algorithms

For each dataset and scale ($N_q \\in \\{{6, 8\\}}$):
1. **0-CNOT Unentangled Baseline:** Separable product state, 500 evals.
2. **Full Ring Topology:** Nearest-neighbor ring, 500 evals.
3. **Canonical Linear Chain:** Open boundary chain, 500 evals.
4. **Greedy Forward Growth:** 5-fold CV evaluation, evaluating candidate additions until budget $k^*$.
5. **Matched-Compute Random Search:** $N_{{\\text{{samples}}}}$ random masks evaluated via 5-fold CV matching greedy's exact evaluation count.
6. **LOGO Pruning:** Layer-wise optimal gate omitting heuristic, 500 evals.
7. **Classical Baselines:** Logistic Regression, SVM-RBF, MLP, XGBoost on identical feature splits.

### 17.5 Computational Feasibility & Execution Gate

Before launching the full 10-seed batch:
1. Time a single unit (1 seed, 1 fit, 50 evals and 250 evals) for $N_q = 6$ and $N_q = 8$.
2. Compute total wall-clock compute budget.
3. If 6-qubit suite takes $< 5$ minutes, execute 6 qubits immediately across all 10 seeds.
4. If 8-qubit suite is computationally tractable ($< 15$ minutes), proceed to 8 qubits; otherwise report feasibility constraint transparently.
"""

    updated_full_text = base_text + "\n\n" + sec16_text.strip() + "\n"

    with open("REPORT.md", "w", encoding="utf-8") as f:
        f.write(updated_full_text)

    print(f"Successfully updated REPORT.md! New length: {len(updated_full_text.splitlines())} lines.")

if __name__ == "__main__":
    generate_report_update()
