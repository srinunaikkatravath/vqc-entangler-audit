### Table 17.1: Phase 5A 6-Qubit Master Benchmark (10 Paired Seeds, All $\pm$ are 95% CI Half-Widths)

| Dataset | Method | Category | Budget $k$ | Total $N_{\text{fev}}$ | Test ROC-AUC (Mean $\pm$ 95% CI) | SD |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Synthetic Interaction** ($N_q=6$) | 0-CNOT Unentangled | Quantum Model | 0 | 500 | $0.5270 \pm 0.0468$ | 0.0655 |
|  | Full Ring | Quantum Model | 6 | 500 | $0.8795 \pm 0.0430$ | 0.0601 |
|  | Greedy Forward Growth | Quantum Model | 3 | 10750 | $0.8243 \pm 0.0728$ | 0.1017 |
|  | LOGO Pruning | Quantum Model | 3 | 1000 | $0.7648 \pm 0.0370$ | 0.0517 |
|  | Linear Chain | Quantum Model | 5 | 500 | $0.8721 \pm 0.0400$ | 0.0560 |
|  | Logistic Regression | Classical Baseline | 6 | 0 | $0.5275 \pm 0.0540$ | 0.0755 |
|  | MLP (16 Hidden) | Classical Baseline | 6 | 0 | $0.8610 \pm 0.0443$ | 0.0619 |
|  | Matched Random Search | Quantum Model | 3 | 10750 | $0.7378 \pm 0.0834$ | 0.1166 |
|  | SVM-RBF | Classical Baseline | 6 | 0 | $0.9486 \pm 0.0372$ | 0.0520 |
|  | XGBoost | Classical Baseline | 6 | 0 | $0.8583 \pm 0.0388$ | 0.0542 |
| **Ionosphere Radar** ($N_q=6$) | 0-CNOT Unentangled | Quantum Model | 0 | 500 | $0.8186 \pm 0.0517$ | 0.0722 |
|  | Full Ring | Quantum Model | 6 | 500 | $0.8614 \pm 0.0425$ | 0.0594 |
|  | Greedy Forward Growth | Quantum Model | 3 | 10750 | $0.8564 \pm 0.0436$ | 0.0609 |
|  | LOGO Pruning | Quantum Model | 3 | 1000 | $0.8620 \pm 0.0513$ | 0.0717 |
|  | Linear Chain | Quantum Model | 5 | 500 | $0.8646 \pm 0.0468$ | 0.0655 |
|  | Logistic Regression | Classical Baseline | 6 | 0 | $0.8327 \pm 0.0349$ | 0.0488 |
|  | MLP (16 Hidden) | Classical Baseline | 6 | 0 | $0.9433 \pm 0.0228$ | 0.0318 |
|  | Matched Random Search | Quantum Model | 3 | 10750 | $0.8510 \pm 0.0458$ | 0.0640 |
|  | SVM-RBF | Classical Baseline | 6 | 0 | $0.9668 \pm 0.0161$ | 0.0224 |
|  | XGBoost | Classical Baseline | 6 | 0 | $0.9700 \pm 0.0082$ | 0.0115 |
| **Sonar Acoustics** ($N_q=6$) | 0-CNOT Unentangled | Quantum Model | 0 | 500 | $0.8218 \pm 0.0378$ | 0.0529 |
|  | Full Ring | Quantum Model | 6 | 500 | $0.8114 \pm 0.0317$ | 0.0444 |
|  | Greedy Forward Growth | Quantum Model | 3 | 10750 | $0.8191 \pm 0.0389$ | 0.0544 |
|  | LOGO Pruning | Quantum Model | 3 | 1000 | $0.8198 \pm 0.0452$ | 0.0632 |
|  | Linear Chain | Quantum Model | 5 | 500 | $0.8061 \pm 0.0262$ | 0.0366 |
|  | Logistic Regression | Classical Baseline | 6 | 0 | $0.8095 \pm 0.0424$ | 0.0593 |
|  | MLP (16 Hidden) | Classical Baseline | 6 | 0 | $0.8157 \pm 0.0403$ | 0.0563 |
|  | Matched Random Search | Quantum Model | 3 | 10750 | $0.8207 \pm 0.0383$ | 0.0535 |
|  | SVM-RBF | Classical Baseline | 6 | 0 | $0.8191 \pm 0.0369$ | 0.0516 |
|  | XGBoost | Classical Baseline | 6 | 0 | $0.7966 \pm 0.0519$ | 0.0726 |
