### Table 16.2: Oracle Regret & Stopping Rule Verification

| Dataset | Pearson $r$ (Val-Test) | Spearman $\rho$ | Stopping Rule Status | Oracle Status & Regret Protocol |
| :--- | :---: | :---: | :---: | :--- |
| **Synthetic Interaction** | $0.9132$ | $0.7271$ | Not Triggered ($r \ge 0.30$) | Oracle sound and verified; regret evaluated. |
| **Ionosphere Radar** | $0.1245$ | $0.0993$ | **Triggered** ($r < 0.30$) | Oracle unreliable due to validation ranking noise; regret suppressed. |
| **Phoneme (Exploratory)** | $0.6241$ | $0.5892$ | Not Triggered ($r \ge 0.30$) | Exploratory Oracle evaluated. |
