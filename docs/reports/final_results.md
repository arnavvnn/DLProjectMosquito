# Noise-Robust Mosquito Sound Classification: full-scale HPC results (21 November 2026, all 61 runs)

**Bottom line**
- **The pre-registered test of our method failed.** With the encoder fine-tuned (LoRA), SNR reliability weighting is significantly *worse* than plain noise mixing on Test B, the primary endpoint:
  - Test B PR-AUC 0.865 vs 0.911 (H0);
  - paired bootstrap difference −0.038, 95% CI [−0.048, −0.029];
  - worse in 3 of 3 seeds.
- **The frozen-head pilot gain does not transfer** (+0.016 there; −0.046 here, paired by seed). Both controls (uniform down-weight, shuffled weights) sit close to H0, so the SNR-specific part of the weighting is what hurts.
- **The headline still holds.** LoRA AST with noise mixing reaches Test B PR-AUC 0.911 ± 0.010 against the published Bayesian CNN's 0.749, and against our own reproduction of that CNN (0.754 ± 0.036).
- **Where weighting does help:** Test A (0.972 vs 0.960) and every controlled re-mix of Test A from −5 dB to clean. It improves performance on noise like the training noise and hurts it on the genuinely new quiet domain.
- **Species:** the frozen AST generalises best to unseen recording domains (BA_unseen 0.264 vs official baseline 0.185). Fine-tuning raises seen-domain accuracy but lowers unseen-domain accuracy. SNR weighting makes no difference there (0.239 vs 0.234).
- **The follow-up finding (exploratory, chosen after seeing results):** plain, unweighted KL consistency between the clean and noisy views improves on H0 over 5 seeds.
  - Test B PR-AUC +0.012, better in 5 of 5 seeds, paired t-test p = 0.009.
  - Bootstrap Δ +0.014, 95% CI [+0.011, +0.018].
  - Raw calibration error falls from 0.143 to 0.109.
  - Making the same KL term SNR-weighted makes it worse again (−0.008, CI [−0.012, −0.006]).
  - So consistency regularisation, the term the TA questioned, is what helps, and down-weighting noisy views is what hurts.

## 1. What was run
- **Model:** AudioSet AST adapted to 1.92 s inputs, LoRA r = 8 on the query and value projections, 527 k trainable parameters.
- **Training:** 10 epochs × 600 steps, batch 16 clips (two views each).
- **Hardware:** NVIDIA RTX PRO 6000 Blackwell on the Plaksha HPC, about 12 minutes per detection run.
- **Grid:** 49 pre-registered runs (`FINAL_PLAN.md`):
  - 7 detection arms × 3 seeds;
  - 4 species arms × 3 seeds;
  - 8 ablations × 2 seeds.
- **Rules fixed before running:**
  - Temperature for calibration is fitted on the validation experiment only.
  - The final epoch is evaluated; there is no model selection on test data.
- **Primary endpoint and decision rule:** Test B PR-AUC, proposed vs H0. The proposed method wins only if it beats H0 by more than 2 seed standard deviations **and** the bootstrap 95% CI excludes zero.

## 2. Detection results (HumBugDB official split, mean ± sd over 3 seeds)

| Arm | Test B PR-AUC (primary) | Test B ROC-AUC | Test A PR-AUC | Test B ECE raw | Test B ECE, temp. scaled |
|---|---|---|---|---|---|
| Clean only (no mixing) | 0.816 ± 0.016 | 0.817 ± 0.021 | 0.968 ± 0.003 | 0.222 | 0.132 |
| Frozen AST + head, H0 | 0.856 ± 0.006 | 0.888 ± 0.008 | 0.972 ± 0.001 | 0.173 | 0.127 |
| **H0: noise mixing (LoRA)** | **0.911 ± 0.010** | **0.916 ± 0.018** | 0.960 ± 0.007 | 0.138 | 0.102 |
| Control: uniform down-weight | 0.898 ± 0.018 | 0.902 ± 0.026 | 0.964 ± 0.005 | 0.146 | 0.104 |
| Control: shuffled w(s) | 0.907 ± 0.013 | 0.916 ± 0.020 | 0.965 ± 0.008 | 0.152 | 0.107 |
| Proposed: SNR reliability weight | 0.865 ± 0.015 | 0.871 ± 0.022 | **0.972 ± 0.003** | 0.192 | 0.124 |
| Proposed + SNR soft targets (α 0.5) | 0.845 ± 0.016 | 0.846 ± 0.024 | 0.970 ± 0.002 | 0.206 | 0.198 |

Published reference (Kiskin et al. 2021, Bayesian CNN): Test B ROC 0.770 / PR 0.749.

**Pre-registered comparisons (Test B PR-AUC; bootstrap of 2,000 resamples over Test B windows, seed-averaged predictions):**

| Comparison | Paired seed difference (wins) | Bootstrap Δ [95% CI] |
|---|---|---|
| Proposed vs H0 | −0.046 ± 0.017 (0/3) | −0.038 [−0.048, −0.029] |
| Proposed vs uniform down-weight | −0.034 ± 0.012 (0/3) | −0.026 [−0.034, −0.018] |
| Proposed vs shuffled w(s) | −0.043 ± 0.013 (0/3) | −0.035 [−0.044, −0.027] |
| Soft targets vs proposed | −0.020 ± 0.001 (0/3) | −0.023 [−0.029, −0.017] |
| Uniform down-weight vs H0 | −0.012 ± 0.011 (1/3) | −0.012 [−0.016, −0.009] |

**Decision rule: NOT PASSED.**

![](../figures/fig_testB_bars.png)

## 3. Why the weighting backfires once the encoder adapts
- **The mechanism.** Test B's mosquitoes are quiet: their wingbeat sits 13.5 dB above the noise floor, against 17 to 23 dB in training.
  - Down-weighting low-SNR mixtures removes exactly the examples that teach the model to call a faint mosquito a mosquito.
  - On Test B mosquito windows, mean predicted probability falls from 0.55 (H0) to 0.43 (proposed).
  - The calibration temperature fitted on validation rises from about 1.6 to about 1.9, meaning the weighted model is more over-confident before scaling.
- **Why the pilot pointed the other way.** With a frozen encoder, a buried mixture could not be represented well, so its label behaved like noise and down-weighting helped. With LoRA the encoder can learn to pick out faint harmonics. The "impossible" examples become hard-but-learnable, and they are worth keeping.
- **Consistency with the sweep.** The controlled sweep supports this reading. Weighting wins on re-mixed Test A, where the noise is like the training background, and loses on the unseen quiet domain.

![](../figures/fig_snr_sweep.png)

## 4. Species results (BioDCASE 2026 CD-MSC development test split, 3 seeds)

| Arm | BA_unseen (primary) | BA_seen | Domain shift gap |
|---|---|---|---|
| Official MTRCNN baseline (10 seeds) | 0.185 ± 0.014 | 0.879 ± 0.010 | 0.694 |
| **Frozen AST + head** | **0.264 ± 0.003** | 0.661 ± 0.002 | **0.397** |
| H0: noise mixing (LoRA) | 0.234 ± 0.004 | 0.806 ± 0.002 | 0.572 |
| Proposed: SNR reliability weight (LoRA) | 0.239 ± 0.013 | 0.804 ± 0.002 | 0.565 |
| Proposed + MMD (weight 1.0) | diverged (NaN loss, chance level) | | |

- **Fine-tuning trades generalisation for fit.** It overfits to the dominant lab domain (D5, 99.4% of training clips): seen-domain accuracy rises and unseen-domain accuracy falls.
- **The MMD arm at weight 1.0 diverged** with LoRA (NaN loss). At weight 0.1 it trains stably: BA_unseen 0.255 ± 0.010 (2 seeds, follow-up).

## 5. Ablations and follow-ups (each compared with H0 on exactly the same seeds)

| Arm | Seeds | Test B PR-AUC | H0, same seeds | Paired Δ (wins) | Test B ECE raw (H0) |
|---|---|---|---|---|---|
| **H0 + unweighted KL consistency** (follow-up) | 5 | **0.912 ± 0.021** | 0.900 ± 0.021 | **+0.012 (5/5)** | **0.109** (0.143) |
| H0 + SNR-weighted KL (the TA-response version) | 3 | 0.915 ± 0.015 | 0.911 ± 0.010 | +0.004 (2/3) | 0.127 (0.138) |
| H0, full fine-tuning (instead of LoRA) | 2 | 0.930 ± 0.007 | 0.918 ± 0.002 | +0.012 (2/2) | 0.128 (0.138) |
| Proposed, full fine-tuning | 2 | 0.909 ± 0.003 | 0.918 ± 0.002 | −0.009 (0/2) | 0.197 (0.138) |
| Proposed, pooled noisy-only views (25% clean) | 2 | 0.904 ± 0.005 | 0.918 ± 0.002 | −0.014 (0/2) | 0.177 (0.138) |
| H0 + unweighted SupCon | 2 | 0.899 ± 0.025 | 0.918 ± 0.002 | −0.019 (1/2) | 0.133 (0.138) |
| SNR soft targets only, no weighting (follow-up) | 2 | 0.882 ± 0.027 | 0.918 ± 0.002 | −0.036 (0/2) | 0.193 (0.138) |
| Proposed, no curriculum (s0 = 5 dB) | 2 | 0.865 ± 0.007 | 0.918 ± 0.002 | −0.053 (0/2) | 0.202 (0.138) |
| Proposed + SNR-weighted SupCon | 2 | 0.830 ± 0.022 | 0.918 ± 0.002 | −0.088 (0/2) | 0.189 (0.138) |

**Unweighted KL vs H0, 5 seeds:**
- **Test B PR-AUC:** +0.012 ± 0.005, paired t-test p = 0.009; bootstrap on seed-averaged predictions +0.014, 95% CI [+0.011, +0.018].
- **Test B ROC-AUC:** +0.013 (4/5 seeds, p = 0.026).
- **Raw ECE:** −0.034 (5/5 seeds, p < 0.001). After temperature scaling, both are equally calibrated (0.100 vs 0.099), so the KL term gives honest probabilities without needing a separate calibration step.
- **Cost:** Test A PR-AUC drops by 0.004, and PR-AUC at −10 dB on the controlled sweep drops by 0.011.
- **SNR-weighted KL vs unweighted KL, same 3 seeds:** −0.008, bootstrap CI [−0.012, −0.006].

**Reading across all arms:**
- Every intervention that weakens the training signal from low-SNR views (down-weighting, soft targets, SNR-weighted contrastive or KL) lowers Test B.
- Interventions that keep every view and add an agreement constraint (KL) or more capacity (full fine-tuning) raise it.
- Species follow-up: proposed + MMD at weight 0.1 trains stably, reaching BA_unseen 0.255 ± 0.010 (2 seeds). That is better than H0 (0.234) but still below the frozen AST (0.264).

## 6. Problems found and fixed during the run
- **Home quota.** The 10 GB home quota was exceeded during setup, so the data, environment and results moved to `/scratch`.
- **Contrastive loss in half precision.** The supervised contrastive mask overflowed fp16; it is now computed in fp32.
- **KL consistency under autocast.** It called a function that is unsafe under autocast; it is now fp32 with log-sigmoids.
- **Checkpoint resume.** Resuming failed because the random-number state had been loaded onto the GPU.
- **Full fine-tuning.**
  - fp16 gave NaN losses, so it now uses bfloat16.
  - 1 GB checkpoints failed to write on scratch, so checkpointing is off for those short runs.
  - Both full fine-tuning arms were re-run cleanly.
- **Two flag-wiring bugs.**
  - Soft targets and the KL weight read the loss weight after it had been overwritten.
  - The affected runs were relabelled (the first "SNR-weighted KL" runs were in fact unweighted KL) or re-run.
- **None of these affect the 7 main detection arms or the 4 species arms.**

## 7. Conclusions and recommended next steps
1. **Report the negative result honestly and lead with the diagnosis.**
   - The pre-registered method fails: SNR reliability weighting −0.038 vs H0, CI excludes zero.
   - Hard, faint examples are what a quiet unseen domain needs. Down-weighting them helps only when the encoder cannot learn from them (frozen), and also helps on familiar noise (Test A).
2. **The new method candidate is clean-vs-noisy KL consistency without weighting.**
   - It beats H0 in all 5 seeds on the primary metric and is better calibrated.
   - It was chosen after seeing results, so it needs a fresh confirmation before it is a claim. Next step: 5 new seeds plus a held-out check (for example Test B split by recording session), with this exact comparison fixed in advance.
3. **Headline numbers:**
   - Detection: LoRA AST with noise mixing and KL consistency reaches Test B PR-AUC 0.91 to 0.93, against the published 0.749.
   - Species: the frozen AST gets BA_unseen 0.264, against the official baseline's 0.185.
4. **Species direction:** keep the encoder frozen, or regularise it towards the pretrained weights (MMD 0.1 helps a little), to protect unseen-domain generalisation.
5. **The framing for the viva:** "We tested our principled fix at scale with controls. It failed for an identifiable reason, and the experiments pointed us to a simpler regulariser that works."
