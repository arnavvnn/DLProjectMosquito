# Final results (61 runs)

## 1. Detection, HumBugDB official split (LoRA AST, 10 epochs x 600 steps)

| Arm | seeds | Test B PR-AUC (primary) | Test B ROC-AUC | Test A PR-AUC | Test A ROC-AUC | Test B ECE raw | Test B ECE after temp. scaling | Test B Brier |
|---|---|---|---|---|---|---|---|---|
| Clean only (no mixing) | 3 | 0.816 ± 0.016 | 0.817 ± 0.021 | 0.968 ± 0.003 | 0.971 ± 0.002 | 0.222 ± 0.001 | 0.132 ± 0.006 | 0.219 ± 0.001 |
| Frozen AST + head, H0 | 3 | 0.856 ± 0.006 | 0.888 ± 0.008 | 0.972 ± 0.001 | 0.974 ± 0.000 | 0.173 ± 0.004 | 0.127 ± 0.004 | 0.175 ± 0.003 |
| H0: noise mixing | 5 | 0.900 ± 0.021 | 0.904 ± 0.028 | 0.960 ± 0.006 | 0.969 ± 0.002 | 0.143 ± 0.008 | 0.099 ± 0.006 | 0.141 ± 0.009 |
| Control: uniform down-weight | 3 | 0.898 ± 0.018 | 0.902 ± 0.026 | 0.964 ± 0.005 | 0.971 ± 0.002 | 0.146 ± 0.006 | 0.104 ± 0.005 | 0.143 ± 0.005 |
| Control: shuffled w(s) | 3 | 0.907 ± 0.013 | 0.916 ± 0.020 | 0.965 ± 0.008 | 0.971 ± 0.004 | 0.152 ± 0.003 | 0.107 ± 0.008 | 0.147 ± 0.003 |
| Proposed: SNR reliability weight | 3 | 0.865 ± 0.015 | 0.871 ± 0.022 | 0.972 ± 0.003 | 0.975 ± 0.001 | 0.192 ± 0.003 | 0.124 ± 0.007 | 0.187 ± 0.004 |
| Proposed + SNR soft targets (alpha 0.5) | 3 | 0.845 ± 0.016 | 0.846 ± 0.024 | 0.970 ± 0.002 | 0.973 ± 0.001 | 0.206 ± 0.005 | 0.198 ± 0.003 | 0.197 ± 0.006 |

Published reference (Kiskin et al. 2021, Bayesian CNN): Test A ROC 0.985 / PR 0.981, Test B ROC 0.770 / PR 0.749.

## 2. Pre-registered comparisons (Test B PR-AUC)

| Comparison | paired seed diff (mean ± sd, wins) | bootstrap on seed-averaged predictions: delta [95% CI], P(delta <= 0) |
|---|---|---|
| det_snr vs det_h0 | -0.0461 ± 0.0167 (0/3) | -0.0381 [-0.0476, -0.0293], p = 1.000 |
| det_snr vs det_mean | -0.0338 ± 0.0117 (0/3) | -0.0260 [-0.0343, -0.0182], p = 1.000 |
| det_snr vs det_shuf | -0.0425 ± 0.0130 (0/3) | -0.0352 [-0.0439, -0.0271], p = 1.000 |
| det_snrsoft vs det_snr | -0.0196 ± 0.0012 (0/3) | -0.0227 [-0.0290, -0.0166], p = 1.000 |
| det_snrsoft vs det_h0 | -0.0657 ± 0.0178 (0/3) | -0.0608 [-0.0741, -0.0484], p = 1.000 |
| det_mean vs det_h0 | -0.0123 ± 0.0114 (1/3) | -0.0121 [-0.0156, -0.0088], p = 1.000 |

**Decision rule (beat H0 by > 2 seed sd AND bootstrap CI excludes 0): NOT PASSED.**

## 3. Controlled SNR sweep (Test A windows re-mixed with held-out background)

| Arm | -10 dB | -5 dB | 0 dB | 5 dB | 10 dB | clean | ECE @ -10 dB | ECE clean |
|---|---|---|---|---|---|---|---|---|
| Clean only (no mixing) | 0.843 | 0.915 | 0.944 | 0.959 | 0.964 | 0.972 | 0.288 | 0.078 |
| H0: noise mixing | 0.815 | 0.910 | 0.944 | 0.952 | 0.953 | 0.959 | 0.247 | 0.095 |
| Control: uniform down-weight | 0.820 | 0.912 | 0.949 | 0.957 | 0.960 | 0.963 | 0.237 | 0.091 |
| Proposed: SNR reliability weight | 0.831 | 0.926 | 0.961 | 0.972 | 0.973 | 0.974 | 0.267 | 0.073 |
| Proposed + SNR soft targets (alpha 0.5) | 0.827 | 0.929 | 0.959 | 0.970 | 0.973 | 0.977 | 0.295 | 0.057 |

## 4. Species, BioDCASE 2026 CD-MSC development test split

| Arm | seeds | BA_unseen (primary) | BA_seen | DSG | ECE unseen (raw) | ECE unseen (temp. scaled) |
|---|---|---|---|---|---|---|
| Official MTRCNN baseline (released outputs) | 10 | 0.185 ± 0.014 | 0.879 ± 0.010 | 0.694 ± 0.019 | n/a | n/a |
| Frozen AST + head | 3 | 0.264 ± 0.003 | 0.661 ± 0.002 | 0.397 ± 0.005 | 0.335 ± 0.006 | 0.442 ± 0.008 |
| H0: noise mixing (ESC-50) | 3 | 0.234 ± 0.004 | 0.806 ± 0.002 | 0.572 ± 0.004 | 0.613 ± 0.009 | 0.496 ± 0.012 |
| Proposed: SNR reliability weight | 3 | 0.239 ± 0.013 | 0.804 ± 0.002 | 0.565 ± 0.013 | 0.635 ± 0.011 | 0.490 ± 0.013 |
| Proposed + MMD domain alignment | 3 | 0.111 ± 0.000 | 0.167 ± 0.000 | 0.056 ± 0.000 | 0.110 ± 0.013 | 0.169 ± 0.010 |

## 5. Ablations and follow-ups (each compared with H0 on the same seeds)

| Arm | seeds | Test B PR-AUC | H0, same seeds | paired diff (wins) | Test A PR-AUC | Test B ECE raw | H0 ECE, same seeds |
|---|---|---|---|---|---|---|---|
| Proposed (reference) | 3 | 0.865 ± 0.015 | 0.911 ± 0.010 | -0.046 (0/3) | 0.972 ± 0.003 | 0.192 ± 0.003 | 0.138 ± 0.006 |
| Proposed + SNR-weighted SupCon | 2 | 0.830 ± 0.022 | 0.918 ± 0.002 | -0.088 (0/2) | 0.967 ± 0.003 | 0.189 ± 0.001 | 0.138 ± 0.007 |
| H0 + unweighted SupCon | 2 | 0.899 ± 0.025 | 0.918 ± 0.002 | -0.019 (1/2) | 0.958 ± 0.007 | 0.133 ± 0.025 | 0.138 ± 0.007 |
| H0 + SNR-weighted KL (old proposal) | 3 | 0.915 ± 0.015 | 0.911 ± 0.010 | +0.004 (2/3) | 0.960 ± 0.008 | 0.127 ± 0.005 | 0.138 ± 0.006 |
| H0 + unweighted KL consistency (follow-up) | 5 | 0.912 ± 0.021 | 0.900 ± 0.021 | +0.012 (5/5) | 0.956 ± 0.010 | 0.109 ± 0.012 | 0.143 ± 0.008 |
| SNR soft targets only, no weighting (follow-up) | 2 | 0.882 ± 0.027 | 0.918 ± 0.002 | -0.036 (0/2) | 0.973 ± 0.001 | 0.193 ± 0.005 | 0.138 ± 0.007 |
| Proposed, pooled noisy-only views (25% clean) | 2 | 0.904 ± 0.005 | 0.918 ± 0.002 | -0.014 (0/2) | 0.971 ± 0.002 | 0.177 ± 0.009 | 0.138 ± 0.007 |
| Proposed, no curriculum (s0 = 5 dB) | 2 | 0.865 ± 0.007 | 0.918 ± 0.002 | -0.053 (0/2) | 0.973 ± 0.000 | 0.202 ± 0.001 | 0.138 ± 0.007 |
| Proposed, full fine-tuning | 2 | 0.909 ± 0.003 | 0.918 ± 0.002 | -0.009 (0/2) | 0.971 ± 0.006 | 0.197 ± 0.010 | 0.138 ± 0.007 |
| H0, full fine-tuning | 2 | 0.930 ± 0.007 | 0.918 ± 0.002 | +0.012 (2/2) | 0.964 ± 0.007 | 0.128 ± 0.019 | 0.138 ± 0.007 |

Species follow-up, proposed + MMD at weight 0.1 (2 seeds): BA_unseen 0.255 ± 0.010, BA_seen 0.806 ± 0.002.
