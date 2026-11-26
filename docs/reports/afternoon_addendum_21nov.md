# Mosquito project: afternoon addendum (21 Nov 2026)

## 8. Autopsy: challenging our assumptions (21 Nov afternoon)
**Bottom line:** the SNR weighting really does not work at full scale. The loss is real, not a measurement artefact. It comes from one wrong assumption: that heavily buried mixtures are unlearnable. That held for the frozen pilot, but stops being true once the encoder adapts.

- **Is the loss an evaluation artefact? No.**
  - Test B has only 80 mosquito and 83 non-mosquito recordings, so window-level confidence intervals are too narrow. Re-running the bootstrap over recordings rather than windows keeps the result: SNR weighting vs H0 is −0.038, recording-level 95% CI [−0.062, −0.019].
  - KL consistency vs H0 survives the same test: +0.014, CI [+0.005, +0.025].
- **Where does the difficulty sit? Entirely on the Alcatel phone.**
  - The Olympus recorder subset is trivially separable (PR-AUC 1.0 for every arm). All the errors are in the 1,443 Alcatel windows.
- **Which mosquitoes are lost?** Recall at 5% false-positive rate, by the recording's own loudness (thirds: faint, middle, loud):

| Arm | Faint | Middle | Loud |
|---|---|---|---|
| H0 (noise mixing) | 0.731 | 0.732 | 0.832 |
| SNR weighting | 0.615 | 0.592 | 0.803 |
| KL consistency | 0.742 | 0.762 | 0.844 |

  - SNR weighting loses most on faint and middle mosquitoes, exactly the cases the weighting tells the model to ignore. It also pushes the median score of true mosquito windows from 0.55 to 0.19.
- **The broken premise.**
  - On the controlled SNR sweep, the fine-tuned H0 still reaches PR-AUC 0.81 at −10 dB and 0.91 at −5 dB.
  - The weighting curve gives those mixtures weights of 0.02 and 0.12.
  - The curve was calibrated on what a frozen probe could detect. Once the encoder adapts, "buried" mixtures become learnable, and down-weighting them throws away the most useful training signal for a quiet, unseen domain like Test B.
- **Why nothing warned us:** the validation set (Thailand cup recordings) is saturated at about 0.99 for every arm, so it cannot rank methods.
- **Quick fixes tried, seed 0, Test B PR-AUC (H0 0.916, KL 0.920):**
  - Weight only mosquito mixtures: 0.891.
  - A gentler curve (s0 ending at −10 dB): 0.905. This is consistent with the diagnosis: less down-weighting is less harmful, but never better than none.
  - Test-time adaptation (Tent) lowered PR-AUC on all 6 models it was run on, by 0.010 to 0.029, and roughly doubled calibration error.
  - Per-device score normalisation lowered PR-AUC (0.916 to 0.893), because the two devices have very different mosquito rates.
- **Is KL consistency novel? No.**
  - Clean-vs-perturbed prediction consistency is Stability Training (Zheng et al., 2016) and AugMix (Hendrycks et al., 2020).
  - It is known to help with noisy labels (Englesson and Azizpour, 2021).
  - It has been used for audio pretrained transformers on AudioSet (2025).
  - What is new here is the evidence that it helps cross-device mosquito detection, and the controlled comparison against SNR weighting.

## 9. New ideas tested on 21 November afternoon (exploratory, seed 0)
**Bottom line:** of 14 new ideas, only the **counterfactual noise twin** beat KL consistency on its own: Test B PR-AUC 0.934 (seed 0) vs 0.920, recording-level CI [+0.001, +0.030]. Seed 1 gave 0.921, so its 2-seed mean is 0.927 against 0.911 for 6 KL runs: promising, not proven. Everything else landed at or below KL.

- **Protocol.**
  - Every idea is added on top of the KL-consistency model (noise mixing + unweighted KL, λ = 1), with the same seed, same data and same 10 × 600 steps, and the final epoch is evaluated.
  - Runs shared one GPU slice, 4 or 5 at a time.
  - A repeat of the KL run under the same conditions measures run-to-run noise: an identical KL rerun scored 0.902 against 0.920 originally (different data-loader worker count), so single-run differences under about 0.02 are noise. Δ below is vs the original KL seed-0 run.
  - Everything here was chosen after seeing results, so it is exploratory and needs fresh seeds before it becomes a claim.
- The run definitions are in `hpc/idea_runs.tsv`; the per-run outputs of these afternoon runs are **not** in `results/runs/` (only the 61 morning runs are).

| Idea (borrowed from) | What it does | Test B PR-AUC | Δ vs KL (recording-level 95% CI) |
|---|---|---|---|
| KL consistency alone (reference) | clean-vs-noisy agreement | 0.920 | – |
| **Counterfactual noise twin** (counterfactual augmentation, NLP/causal ML) | exact noise without the mosquito trained as a negative, plus a ranking margin | **0.934** | **+0.014 [+0.001, +0.030]** |
| SNR as an auxiliary target (noise-aware training, speech) | predict the mixture SNR from the embedding | 0.915 | −0.004 [−0.018, +0.008] |
| Stronger KL (λ = 3) | more agreement pressure | 0.913 | −0.007 [−0.018, +0.005] |
| Device EQ augmentation (multi-device ASC, DCASE) | random microphone EQ and phone-like roll-off on the noisy view | 0.910 | −0.010 [−0.023, +0.003] |
| Symmetric JS consistency (label-noise learning, GJS) | both views learn from each other | 0.904 | −0.015 [−0.031, −0.001] |
| Inverse SNR weighting (from our autopsy) | faint mosquito mixtures weighted up to 2× | 0.904 | −0.016 [−0.035, −0.000] |
| LoRA on all linear layers | more adapter capacity | 0.904 | −0.015 [−0.032, +0.000] |
| Weight averaging, SWA/SWAD (domain generalisation) | average of weights over epochs 5 to 10 | 0.903 | −0.017 [−0.037, +0.000] |
| Freq-MixStyle (device-robust ASC), on H0 | swap per-frequency statistics between clips | 0.887 | −0.032 [−0.051, −0.017] |
| SNR weighting, mosquito mixtures only, on H0 | weighting kept off background-only mixtures | 0.891 | −0.028 [−0.062, −0.000] |
| SNR weighting, gentler curve, on H0 | s0 annealed to −10 dB | 0.905 | −0.015 [−0.029, −0.004] |
| Tent test-time adaptation (vision/medical imaging) | entropy minimisation on test windows | −0.010 to −0.029 on all 6 models | – |
| Per-device score normalisation (speaker verification) | z-normalise scores per device | 0.893 (from H0's 0.916) | – |
| Attention-MIL pooling (computational pathology) | gated attention over patch tokens instead of the mean | 0.924 | +0.005 [−0.008, +0.019] |
| Adaptive band gating (radio-astronomy RFI excision) | per-clip learned gates on frequency bins | 0.918 | −0.002 [−0.009, +0.007] |
| Harmonic stacking (pitch detection, pulsar searches) | add energy at 2×, 3× and 4× each bin's frequency | 0.903 | −0.017 [−0.035, −0.001] |
| KL repeat, identical settings (noise floor) | – | 0.902 | −0.018 |
| Counterfactual twin, seed 1 | – | 0.921 | −0.014 vs KL seed 1 (0.935) |

- **The counterfactual noise twin, in one line.**
  - For every positive mixture x + g·n, the exact scaled noise g·n (same out-of-band replacement, same channel colouring) is also trained as a negative.
  - A margin loss asks that score(x + g·n) > score(g·n) + 1.
  - Only synthetic mixing gives these perfectly matched with/without-mosquito pairs. It is the audio analogue of counterfactual data augmentation (NLP, causal ML), and it uses the "known SNR mixture" setup in a way the weighting did not: it tells the model exactly which part of the input is the mosquito.
- **What did not work, and why that is informative.**
  - Ideas that change how much each noisy view counts all hurt: down-weighting, up-weighting faint mosquitoes, and soft targets.
  - Ideas that only add invariance pressure were neutral: device EQ, stronger KL, and symmetric JS.
  - Test-time adaptation and per-device normalisation hurt.

## 10. The error ceiling on Test B
**Bottom line:** the remaining errors are shared by every model. This points to a property of the benchmark, not of any one model.

- Across 14 different models, 73 of the 614 mosquito windows (12%) are missed by all of them at a 5% false-positive operating point. 98 are missed by at least 80% of them, and 401 are caught by every model.
- The misses cluster in a few recordings: 5 of the 80 mosquito recordings are missed almost entirely.
- Ensembling therefore barely helps: averaging 5 KL seeds gives 0.922, against a 0.920 single-model mean.
- Test B labels are per recording (every window of a recording carries its label), and a mosquito can leave the microphone's range within a recording. The always-missed windows carry less of their energy in the wingbeat band (300 to 900 Hz) than the windows every model catches (0.96 dB vs 2.76 dB in-band share, median). They carry even less than true negatives (2.29 dB). That is consistent with no audible mosquito in many of them, though it is not proof.
- **Recording-level view.** Because labels are per recording, averaging scores over a few neighbouring windows raises window-level PR-AUC to about 0.95 to 0.97 (KL: 0.920 → 0.962 with 9-window smoothing). This is a recording-level result and is reported separately. It is not comparable with the published window-level numbers.
