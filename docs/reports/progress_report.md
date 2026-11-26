# Noise-Robust Mosquito Sound Classification using Parameter-Efficient Fine-Tuning of a Pretrained Audio Transformer: progress report

Stage 0 to 2 results: data, exploratory analysis, baselines and a CPU pilot of the proposed loss. Prepared November 2026.

## 1. Summary

**What is done**
- Both datasets are downloaded, checksum-verified, indexed and split exactly as the official protocols define:
  - HumBugDB: 9,295 files, 58,790 windows of 1.92 s.
  - BioDCASE 2026 Cross-Domain Mosquito Species Classification (CD-MSC): 271,380 clips.
- Exploratory analysis covers sites, devices, sample rates, species, wingbeat frequency, signal strength, domain leakage and recording-day leakage.
- Baselines:
  - a log-mel CNN that reproduces the published HumBugDB model (Test B ROC-AUC 0.777 ± 0.045 over 3 seeds, against the published 0.770);
  - frozen Audio Spectrogram Transformer (AST) probes on both tasks.
- A CPU pilot of the proposed SNR-weighted consistency loss, run on cached frozen embeddings with 5 seeds.
- A complete GPU training codebase: LoRA plus the consistency loss, every arm and ablation, and a Colab notebook. It is smoke-tested end to end.

**Headline findings**
1. **Strong acquisition shortcuts in both datasets.**
   - In HumBugDB training data, 79% of 44.1 kHz audio is mosquito, against 7% of 8 kHz audio.
   - The recording experiment can be identified from background spectra alone with 98.9% accuracy (chance 20%).
   - In CD-MSC, the domain can be identified from a clip's average spectrum with 89.7% accuracy (chance 20%), and 99.4% of training clips come from one domain.
2. **Mixing in background noise is a large win for detection.** With a frozen AST head, Test B ROC-AUC rises from 0.813 to 0.885 and PR-AUC from 0.819 to 0.854. That is already above the published Bayesian CNN (0.770 / 0.749) and our 3-seed CNN reproduction (0.777 / 0.754).
3. **The SNR-weighted consistency loss gives a small, consistent edge at head level.** Test B PR-AUC is +0.004 over noise mixing alone, positive in 5 of 5 seeds. The effect is too small to claim yet; the real test is LoRA (Stage 3), where the consistency loss can reshape the representation.
4. **Noise mixing hurts at very low SNR.** At −10 dB, PR-AUC drops to 0.715 from 0.744 without mixing. This is the failure the SNR weighting is designed to prevent, and it is now measured.
5. **On CD-MSC, frozen AST already beats the official baseline on unseen domains.** BA_unseen is 0.218 to 0.232 against 0.185, with the domain shift gap cut from 0.69 to 0.44. The alignment loss (MMD) helps most. Additive-noise mixing does not help here, because this shift is the device (optical lab sensor vs field microphone), not background noise.

## 2. Data acquired

| Dataset | Source and licence | Contents (verified on disk) | Use |
|---|---|---|---|
| HumBugDB v0.0.1 | Zenodo 4904800, CC BY 4.0, md5 checked | 9,295 labelled files; 20 h mosquito, 15 h background; 8 experiments in 5 countries; 36 species; 6,102 files at 44.1 kHz and 3,193 at 8 kHz | Detection (Task 1) |
| Detection windows, official split | HumBugDB code (Test A = Tanzania field, Test B = UK culture) | Train 29,141 mosquito / 24,171 other; Test A 1,714 / 2,068; Test B 614 / 1,082 (non-overlapping 1.92 s) | Test A and B counts match the paper |
| BioDCASE 2026 CD-MSC development set | Zenodo 20478577, CC BY 4.0, md5 checked | 271,380 clips, 60.3 h, 9 species, 5 domains; train 213,647, validation 30,516, test 27,217 (23,015 seen, 4,202 unseen) | Species (Task 2) |
| ESC-50 | GitHub, CC BY-NC | 2,000 environmental clips; insects class excluded, leaving 1,960 | Background noise bank for Task 2 (HumBugDB audio cannot be used there) |

## 3. Exploratory data analysis

![HumBugDB experiments and sample rates](../figures/01_humbug_experiments.png)

**Finding 1: sample rate is a shortcut.**
- Field-microphone (Telinga) training audio at 44.1 kHz is 79% mosquito by duration; phone audio at 8 kHz is 7.3% mosquito.
- Both test sets are mostly 8 kHz phone recordings.
- A model that sees content above 4 kHz can partly learn "wide bandwidth means mosquito".
- **Decision:** all audio is band-limited to 8 kHz sampling (0 to 4 kHz) before the model.
- **Check:** a frozen-AST linear probe trained on audio that is not band-limited scores the same on Test B as the band-limited one (ROC-AUC 0.763 vs 0.760). So band-limiting costs nothing. Whether a fine-tuned model would exploit the extra bandwidth is tested as a LoRA ablation in Stage 5.
- **Discarded ablation:** a first not-band-limited CNN ablation was dropped. Its train and test mel axes covered different frequency ranges, so its numbers were not interpretable.

![Mean spectra by experiment](../figures/03_humbug_mean_spectra.png)

**Finding 2: every recording setup has its own spectral "colour".**
- A logistic regression on background-only spectra identifies the training experiment with 98.9% accuracy (5 classes, chance 20%).
- Test A phones show a distinctive bump at 2.5 to 3.6 kHz.
- **Decision:** the perturbed training view includes random channel colouring and out-of-band replacement, not just added noise.

![Wingbeat frequency by species](../figures/04_humbug_f0_species.png)

**Finding 3: the species signal lives in a narrow, harmonic band.**
- Estimated wingbeat fundamentals are 340 to 480 Hz (median by species), with harmonics up to about 3 kHz.
- Almost all labelled mosquito audio is female: 3,655 female vs 50 male labelled segments.
- **Decision:** protect the 250 Hz to 3 kHz band and perturb outside it.

![Harmonic-to-floor ratio](../figures/07_humbug_hfr.png)

**Finding 4: Test B is the low-SNR set.**
- The median harmonic-to-floor ratio of mosquito windows is 13.5 dB for Test B phones, against 17 to 23 dB for the training field-microphone sets.
- This gain-invariant measure confirms the HumBugDB authors' suspicion that SNR drives the Test B failure.

![CD-MSC overview](../figures/06_cdmsc_overview.png)

**Finding 5: CD-MSC is dominated by one domain and confounded by domain.**
- 99.4% of training clips are from D5.
- Every D5 clip is exactly 0.62 s long, and D5's spectrum shows clean, sharp harmonics. This is consistent with an optical lab sensor rather than a microphone.
- An. dirus, An. minimus and An. stephensi have no D5 data at all.
- The domain can be identified from the average spectrum with 89.7% accuracy (chance 20%).
- Unseen-domain test clips per species range from 40 (An. dirus) to 1,820 (An. arabiensis), so balanced accuracy is noisy for the rare species.

**Finding 6: within-site species labels cluster by recording day.**
- HumBugDB's Tanzania species recordings come from one recorder over 42 days.
- Ae. aegypti comes from only 4 days, and An. maculipalpis has 51% of its files on one day.
- The paper's random split by recording therefore leaks day-level cues such as temperature (which shifts wingbeat frequency) and background.
- A day-grouped split is planned as a leakage study.

![Training views](../figures/05_training_views.png)

**Engineering decisions made during this stage**
- **Hugging Face AST positional embeddings.** Hugging Face's AST silently re-initialises its positional embeddings at random when asked for 1.92 s inputs. That would discard part of the pretraining. We slice the pretrained 12×101 positional grid to 12×18 instead, as the original AST code does (`src/ast_short.py`).
- **Disk.** HumBugDB's 44.1 kHz files are stored at 16 kHz, cutting disk use from about 13 GB to 3 GB without losing any content the model uses.
- **Background pools.**
  - Training background windows are split by file into a mixing pool and a held-out pool for the SNR sweep.
  - Task 2 uses only ESC-50 backgrounds, because CD-MSC domain D1 appears to contain HumBugDB recordings.

## 4. Preliminary results

All numbers below are from this stage's runs on CPU. They are frozen-AST pilots (the transformer is not trained) or a from-scratch CNN. LoRA results are Stage 3.

### 4.1 Detection (HumBugDB official split)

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

**PR-AUC on Test A windows re-mixed with held-out background at fixed in-band SNR (5 seeds)**

| Arm | -10 dB | -5 dB | 0 dB | 5 dB | 10 dB | clean |
|---|---|---|---|---|---|---|
| clean | 0.744 ± 0.011 | 0.867 ± 0.006 | 0.900 ± 0.005 | 0.915 ± 0.007 | 0.925 ± 0.008 | 0.926 ± 0.008 |
| h0 | 0.715 ± 0.021 | 0.865 ± 0.014 | 0.924 ± 0.010 | 0.942 ± 0.008 | 0.954 ± 0.006 | 0.957 ± 0.005 |
| fixed | 0.717 ± 0.021 | 0.862 ± 0.016 | 0.926 ± 0.010 | 0.941 ± 0.008 | 0.952 ± 0.006 | 0.955 ± 0.005 |
| snr | 0.712 ± 0.021 | 0.861 ± 0.017 | 0.923 ± 0.011 | 0.940 ± 0.009 | 0.951 ± 0.007 | 0.954 ± 0.006 |

![SNR sweep](../figures/08_snr_sweep.png)

**Interpretation**
- **Pretrained features plus a small head beat the from-scratch CNN on the hard test set.** Test B ROC-AUC is 0.885 ± 0.005 against 0.777 ± 0.045, with only 4,051 of the 53,312 training windows used. The from-scratch CNN is also far less stable across seeds on Test B (0.714 to 0.811).
- **Noise mixing carries most of the Test B gain** (+0.07 ROC-AUC).
- **The SNR-weighted consistency loss is not yet distinguishable from noise mixing at head level.**
  - Paired by seed, its Test B PR-AUC is higher in 5 of 5 seeds (mean +0.004) and its ROC-AUC in 4 of 5 (mean +0.002).
  - Both differences are within one standard deviation.
  - With the transformer frozen, the loss can only adjust a 200k-parameter head, so a small effect is what we expected.
- **The sweep shows the cost of hard-labelling inaudible mixes.** At −10 dB, every noise-mixed arm falls below the clean-only head (0.715 vs 0.744). At head level, the SNR weight does not yet repair this. Testing whether it does under LoRA is the main Stage 3 question.

### 4.2 Species (CD-MSC development test split)

| Model | Seeds | BA_seen | BA_unseen | DSG |
|---|---|---|---|---|
| Official MTRCNN baseline (released outputs) | 10 | 0.879 ± 0.010 | 0.185 ± 0.014 | 0.694 ± 0.019 |
| Frozen AST + linear probe | 5 | 0.662 ± 0.007 | 0.218 ± 0.004 | 0.443 ± 0.008 |
| Frozen AST + MLP | 5 | 0.672 ± 0.007 | 0.221 ± 0.005 | 0.451 ± 0.005 |
| Frozen AST + MLP + MMD | 5 | 0.679 ± 0.010 | **0.232 ± 0.007** | 0.447 ± 0.008 |
| Frozen AST + MLP, noise mixing (H0) | 5 | 0.656 ± 0.009 | 0.222 ± 0.007 | 0.435 ± 0.013 |
| Frozen AST + MLP, SNR-weighted consistency | 5 | 0.659 ± 0.007 | 0.221 ± 0.007 | 0.438 ± 0.011 |
| Frozen AST + MLP, SNR-weighted + MMD | 5 | 0.648 ± 0.005 | 0.221 ± 0.004 | 0.427 ± 0.006 |

How these runs were set up:
- Training used a balanced subset: at most 150 clips per species and domain, 2,087 in total.
- Testing used at most 300 unseen-domain clips per species and 100 seen-domain clips per species and domain cell, 2,309 in total. Balanced accuracy is a per-species average, so this capping does not bias it.

![Per-species unseen recall](../figures/09_cdmsc_unseen_recall.png)

**Interpretation**
- **Frozen AST already beats the official baseline on unseen domains** while training on 1% of its data. The domain shift gap (DSG) falls from 0.69 to 0.44.
- **The alignment loss is the only lever that moves BA_unseen.** This matches Gong et al. (October 2026).
- **Unseen-domain balanced accuracy is carried by two species:** Cx. pipiens (about 0.96 recall) and An. minimus (0.55 to 0.65).
- **The three species tested on D1 are near zero recall:** Cx. quinquefasciatus, An. gambiae and An. arabiensis. Their training data is almost all lab optical (D5), and D1 is field microphone audio. That transfer is the core of the problem.
- **Additive background noise does not address this shift; it is a device and channel change.**
  - Stage 4 will run LoRA with stronger channel colouring and the alignment term.
  - Noise mixing does help An. minimus, from 0.54 to 0.65.

## 5. Plan for the next stages

| Stage | Experiments | Estimated compute (T4) | Primary endpoint |
|---|---|---|---|
| 3 | LoRA detection: H0, fixed, SNR-weighted; 3 seeds | 15 to 21 GPU-h | Test B PR-AUC |
| 4 | LoRA species: H0, SNR-weighted, SNR-weighted + MMD, frozen; 3 seeds | 12 to 17 GPU-h | BA_unseen |
| 5 | Ablations: full fine-tuning, curriculum direction and no curriculum, no band replacement, synthetic vs real noise, λ_sup, LoRA rank | 10 to 14 GPU-h | Same |
| 6 | Final 5-seed comparison; paired bootstrap; calibration (ECE); day-grouped species leakage study | about 12 GPU-h | Same |

All timings are estimates; the first-epoch time measured in Stage 3 replaces them. Kaggle's free tier (stated as 30 GPU-hours a week) covers Stages 3 to 6 in about two weeks.

**Changes to the plan from this stage's evidence**
1. **Primary claim on detection.** The detection task (Test B) is where SNR is the measured driver, so it carries the main claim.
2. **Channel colouring on the species task.** It moves from optional to default, and the MMD alignment term becomes a standard arm on that task.
3. **The −10 dB failure becomes a secondary endpoint.** The SNR weight should specifically protect performance at −10 dB; the area under the PR-AUC-versus-SNR curve is now a secondary endpoint.
4. **Per-species reporting on CD-MSC.** BA_unseen is driven by two species, so we report per-species recall and genus-level accuracy.

**Decision rules** (pre-registered; full detail in `PLAN.md`)
- If the SNR-weighted LoRA arm beats H0 by more than two seed standard deviations on Test B PR-AUC, the consistency loss is the result.
- If not, we report the null result alongside the SNR-curve and calibration analysis.
- On CD-MSC, we report honestly against frozen + MMD.

## 6. Codebase (ready for the GPU stages)

- **`src/train_lora.py`:** one script covers both tasks and all arms (h0, fixed, snr, clean, frozen) plus the MMD and full-fine-tuning options.
  - LoRA rank 8 on the query and value projections gives 294,912 adapter parameters, 0.35% of AST.
  - Validation for detection is a held-out training experiment, Thailand cup. No test-site data is used for tuning.
  - It ran end to end on CPU (smoke test).
- **`notebooks/colab_training.ipynb`:** runs on a free Colab or Kaggle T4. It downloads and verifies all data, runs Stages 3 to 5 and writes results back to Drive.
- **Reproduction scripts:** every number and figure in this report is reproduced by the scripts in `src/` (see README).

## 7. Points for the viva

- **Why band-limit to 4 kHz?** Sample rate is confounded with the label in training (79% vs 7% mosquito), and the wingbeat signal lies below 3 kHz.
- **Why should a consistency loss help?** Recording setups are almost perfectly identifiable from background alone (98.9%). The model must be told that predictions should not change when only the background or channel changes.
- **Why weight by SNR?** At −10 dB, noise mixing with hard labels makes the model worse than no mixing. The weight removes the pressure to predict species from clips where the mosquito is inaudible.
- **What does the pilot show and not show?**
  - It shows noise mixing is a big win, and that the consistency loss is consistently but slightly ahead at head level.
  - It does not yet test the representation-level effect. That needs LoRA (Stage 3).
- **Honest risk.** On CD-MSC, a frozen model with an alignment loss is a strong baseline, and the main shift is the device, not noise.
