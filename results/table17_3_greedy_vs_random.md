### Table 17.3: Scale-Up Paired Comparison: Greedy Forward Growth vs. Matched Random Search (10 Paired Seeds)

| Dataset | Scale $N_q$ | Greedy ROC-AUC (Mean $\pm$ 95% CI) | Greedy SD | Random Search (Mean $\pm$ 95% CI) | Random SD | Paired Diff (Greedy - Random) | Paired SD ($s_d$) | Paired $t$ $p$ | Wilcoxon $p$ | Significant at $\alpha=0.05$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| synthetic | 6 | $0.8243 \pm 0.0728$ | 0.1017 | $0.7378 \pm 0.0834$ | 0.1166 | $+0.0865 \pm 0.0649$ | 0.0908 | 0.0146 | 0.0156 | **Yes (Greedy > Random)** |
| ionosphere | 6 | $0.8564 \pm 0.0436$ | 0.0609 | $0.8510 \pm 0.0458$ | 0.0640 | $+0.0055 \pm 0.0244$ | 0.0341 | 0.6235 | 0.6953 | No |
| sonar | 6 | $0.8191 \pm 0.0389$ | 0.0544 | $0.8207 \pm 0.0383$ | 0.0535 | $-0.0016 \pm 0.0189$ | 0.0265 | 0.8536 | 0.9805 | No |
