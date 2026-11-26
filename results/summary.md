## Detection (HumBugDB official split)

| Model | n seeds | Test A ROC-AUC | Test A PR-AUC | Test B ROC-AUC | Test B PR-AUC |
|---|---|---|---|---|---|
| Published Bayesian CNN, best per test set (Kiskin et al. 2021) | 1 | 0.985 | 0.981 | 0.770 | 0.749 |
| Log-mel CNN, from scratch (our reproduction of HumBugDB Feature B) | 3 | 0.974 ± 0.006 | 0.973 ± 0.006 | 0.777 ± 0.045 | 0.754 ± 0.036 |
| Frozen AST + linear probe (band-limited train audio) | 1 | 0.916 | 0.897 | 0.760 | 0.753 |
| Frozen AST + linear probe, training audio NOT band-limited | 1 | 0.929 | 0.915 | 0.763 | 0.754 |
| Frozen AST + MLP head, clean view only | 5 | 0.945 ± 0.005 | 0.932 ± 0.007 | 0.813 ± 0.007 | 0.819 ± 0.004 |
| Frozen AST + MLP, H0: noise mixing as augmentation | 5 | 0.959 ± 0.003 | 0.957 ± 0.004 | 0.885 ± 0.005 | 0.854 ± 0.007 |
| Frozen AST + MLP, H0 + consistency (fixed weight) | 5 | 0.957 ± 0.003 | 0.953 ± 0.004 | 0.879 ± 0.005 | 0.855 ± 0.005 |
| Frozen AST + MLP, H0 + SNR-weighted consistency (ours) | 5 | 0.957 ± 0.003 | 0.953 ± 0.005 | 0.887 ± 0.005 | 0.858 ± 0.007 |

### PR-AUC on Test A windows re-mixed with held-out background at fixed in-band SNR (5 seeds)

| Arm | -10 dB | -5 dB | 0 dB | 5 dB | 10 dB | clean |
|---|---|---|---|---|---|---|
| clean | 0.744 ± 0.011 | 0.867 ± 0.006 | 0.900 ± 0.005 | 0.915 ± 0.007 | 0.925 ± 0.008 | 0.926 ± 0.008 |
| h0 | 0.715 ± 0.021 | 0.865 ± 0.014 | 0.924 ± 0.010 | 0.942 ± 0.008 | 0.954 ± 0.006 | 0.957 ± 0.005 |
| fixed | 0.717 ± 0.021 | 0.862 ± 0.016 | 0.926 ± 0.010 | 0.941 ± 0.008 | 0.952 ± 0.006 | 0.955 ± 0.005 |
| snr | 0.712 ± 0.021 | 0.861 ± 0.017 | 0.923 ± 0.011 | 0.940 ± 0.009 | 0.951 ± 0.007 | 0.954 ± 0.006 |

## Species (BioDCASE 2026 CD-MSC development test split)

| Model | n seeds | BA_seen | BA_unseen | DSG |
|---|---|---|---|---|
| Official MTRCNN baseline (10 seeds, released outputs) | 10 | 0.879 ± 0.010 | 0.185 ± 0.014 | 0.694 ± 0.019 |
| Frozen AST + linear probe | 5 | 0.662 ± 0.007 | 0.218 ± 0.004 | 0.443 ± 0.008 |
| Frozen AST + MLP | 5 | 0.672 ± 0.007 | 0.221 ± 0.005 | 0.451 ± 0.005 |
| Frozen AST + MLP + MMD (Gong et al. recipe) | 5 | 0.679 ± 0.010 | 0.232 ± 0.007 | 0.447 ± 0.008 |
| Frozen AST + MLP, H0 noise mixing (ESC-50) | 5 | 0.656 ± 0.009 | 0.222 ± 0.007 | 0.435 ± 0.013 |
| Frozen AST + MLP, SNR-weighted consistency (ours) | 5 | 0.659 ± 0.007 | 0.221 ± 0.007 | 0.438 ± 0.011 |
| Frozen AST + MLP, SNR-weighted consistency + MMD | 5 | 0.648 ± 0.005 | 0.221 ± 0.004 | 0.427 ± 0.006 |
