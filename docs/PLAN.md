# Project plan: Noise-Robust Mosquito Sound Classification using Parameter-Efficient Fine-Tuning of a Pretrained Audio Transformer

## Research questions
- **RQ1 (detection):** On HumBugDB's official split, does an SNR-weighted consistency loss on a LoRA-adapted Audio Spectrogram Transformer improve mosquito detection on the unseen, low-SNR Test B? The comparison is against identical noise mixing used only as augmentation (H0).
- **RQ2 (species):** On the BioDCASE 2026 cross-domain benchmark, does the same recipe improve balanced accuracy on unseen recording domains (BA_unseen)? And does it beat a frozen pretrained model with an alignment (MMD) loss?

## Pre-registered primary endpoints
- RQ1: Test B PR-AUC.
- RQ2: BA_unseen on the official development test split.
- Secondary endpoints:
  - Test A ROC-AUC and PR-AUC;
  - PR-AUC against controlled SNR;
  - BA_seen and the domain shift gap (DSG);
  - calibration (ECE).

## Stages

| Stage | What | Where | Status |
|---|---|---|---|
| 0 | Download, verify (md5) and prepare HumBugDB, CD-MSC and ESC-50; window index; official splits | CPU | Done |
| 1 | Exploratory data analysis: splits, devices, sample rates, species, wingbeat f0, harmonic-to-floor ratio, domain decodability, leakage | CPU | Done |
| 2a | Baselines: log-mel CNN (HumBugDB Feature B), frozen AST + linear probe, official CD-MSC baseline numbers | CPU | Done (pilot) |
| 2b | Pilot of the loss on cached frozen embeddings (head-only): clean vs H0 vs fixed vs SNR-weighted, 5 seeds; SNR sweep | CPU | Done (pilot) |
| 3 | LoRA runs, detection: H0, fixed, SNR-weighted; 3 seeds | Colab/Kaggle T4, about 15 to 21 GPU-h | Ready to run |
| 4 | LoRA runs, species: H0, SNR-weighted, SNR-weighted + MMD, frozen; 3 seeds | T4, about 12 to 17 GPU-h | Ready to run |
| 5 | Ablations: full fine-tuning (capacity), curriculum direction, band replacement off, synthetic vs real noise, λ_sup, rank | T4, about 10 to 14 GPU-h | Ready to run |
| 6 | Final 5-seed comparison of the best arm against H0 and frozen + MMD; paired bootstrap; calibration; leakage study (random vs day-grouped species split) | T4, about 12 GPU-h | Planned |
| 7 | Write-up and viva | | Planned |

## Decision rules
- **If the SNR-weighted arm beats H0 by more than two seed standard deviations on Test B PR-AUC:** the consistency term is responsible. Report it as the main result.
- **If it does not:** report the null result, then analyse the SNR curves and calibration for where, if anywhere, it helps.
- **On CD-MSC, if LoRA + SNR loses to frozen + MMD:** report it, consistent with Gong et al. (October 2026). Then test the combination of the two (snr_mmd).

## Fairness rules
- All LoRA arms share the encoder, rank, heads, steps, two views, background pool, SNR sampler and seeds. Only the loss differs.
- Tuning uses validation only:
  - detection: a held-out training experiment (Thailand cup);
  - species: the official validation split.
- Test sets are never used for tuning.
- No HumBugDB audio is used in species training or as its background, because CD-MSC domain D1 appears to contain HumBugDB recordings.
