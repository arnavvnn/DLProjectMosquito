# Response to TA feedback (13 November): what the two losses are for, what we got wrong, and new results

**Bottom line**
- **The consistency term is a standard classification method,** not a generative one. The objection comes from a name clash with "consistency models", which are a generative diffusion method. We have renamed ours *noise-invariance regularization*, following *stability training*.
- **The TA's second objection exposed a real flaw.** The model cannot work out the SNR from a single clip: a probe recovers only R² = 0.06 of it from the embedding. But our old design applied the SNR weight to the wrong loss term.
- **Fixing it (the weight goes on the noisy-view supervised loss) gives the first gain above our pre-registered threshold.** Test B PR-AUC rises from 0.858 ± 0.007 (H0) to 0.874 ± 0.005, positive in 5 of 5 paired seeds.
- **Controls show about half of that gain is SNR-specific.** The other half comes from down-weighting the noisy view at all.
- **The KL consistency term adds nothing measurable at head level** (−0.003 PR-AUC vs H0). It drops to an ablation.

## 1. Objection 1: "consistency loss is for generative tasks"

A consistency (invariance) loss penalises a classifier whose prediction changes when the input is perturbed in a way that should not change the label. Uses in classification:

| Paper | Task | Loss |
|---|---|---|
| Zheng, Song, Leung, Goodfellow, *Stability Training*, CVPR 2016 | Image classification robustness | KL(p(clean) ‖ p(perturbed)). Closest to ours. |
| Hendrycks et al., *AugMix*, ICLR 2020 | Classifier robustness to corruptions | Jensen-Shannon consistency over augmented views. Its ablation shows a gain beyond augmentation alone. |
| Laine & Aila, ICLR 2017; Tarvainen & Valpola (Mean Teacher), NeurIPS 2017 | Semi-supervised classification | Consistency between perturbed predictions. |
| Xie et al. (UDA), NeurIPS 2020; Sohn et al. (FixMatch), NeurIPS 2020 | Semi-supervised classification | KL / pseudo-label consistency on augmented views. |
| Liang et al. (R-Drop), NeurIPS 2021 | Text and image classification | KL between two dropout passes. |
| DCASE Task 4 baseline (since 2019) | Sound event detection (audio classification) | Mean-teacher consistency. |

The generative usage is Song et al. 2023, "Consistency Models", which is a different idea that happens to share the name.

**Why we wanted it.** A training experiment can be identified from its background noise alone 98.9% of the time (chance is 20%), so the classifier can learn "this background goes with mosquitoes". The invariance term says the prediction must not move when only the background changes.

**What the data now says.** At head level it does not help: H0 + KL scores 0.855 vs 0.858 for H0, and is better in only 1 of 5 seeds. H0 already sees both views with labels, so the KL term has little left to add when only a small head can learn. It stays as an ablation for the LoRA stage, but it is no longer our main claim.

## 2. Objection 2: "the model naturally learns whether noise is present, so why weight by SNR?"

**What the weight is.** The weight is a training-time importance weight on each *artificially mixed* example. It is not an input to the model and is not used at test time. We know the SNR of each training mixture exactly because we created it.

**Why it is needed.**
- Mixing a mosquito clip with background at −8 dB still gives it the hard label "mosquito", whether or not the mosquito is still detectable.
- HumBugDB's negative class is itself background noise. So a buried positive looks like a negative carrying a positive label: label noise that *we* introduce.
- Experiment D1 measures this. A probe scored out of fold, grouped by recording file, reaches ROC-AUC 0.963 on clean windows but only 0.823 on the same windows mixed at −10 to −5 dB.
- In that bin, 11% of mosquito mixtures score below the median background clip, against 1 to 4% above 5 dB.

**Does the model "know" the noise level?**
- Experiment D2 regresses the SNR from the frozen embedding out of fold: R² = 0.06, mean error 6.6 dB.
- So the model cannot tell from one clip how degraded it is, and cannot discount its own bad labels.
- The weight supplies that information from the mixing process, where it is known exactly.

**What we got wrong.**
- We put w(s) only on the KL term.
- The noisy-view cross-entropy still pushed every buried clip to "mosquito" at full strength. In the real example in section 4, clip 3's gradient was unchanged by the old weighting.
- That is why the old SNR arm was indistinguishable from H0.

## 3. New results (frozen AST + MLP head, identical data, seeds and steps; only the loss differs)

| Loss | Test B ROC-AUC | Test B PR-AUC (primary) | Test A PR-AUC | Test B ECE | Sweep PR @ −10 dB | Sweep PR @ +10 dB |
|---|---|---|---|---|---|---|
| Clean view only | 0.812 ± 0.010 | 0.815 ± 0.010 | 0.926 ± 0.011 | 0.290 | 0.731 | 0.918 |
| H0: noise mixing, hard labels | 0.888 ± 0.005 | 0.858 ± 0.007 | 0.954 ± 0.003 | 0.102 | 0.719 | 0.951 |
| H0 + KL (fixed weight) | 0.879 ± 0.010 | 0.855 ± 0.009 | 0.953 ± 0.005 | 0.103 | 0.720 | 0.952 |
| H0 + w(s)·KL (old proposal) | 0.886 ± 0.005 | 0.859 ± 0.006 | 0.954 ± 0.004 | 0.099 | 0.719 | 0.952 |
| Control: uniform down-weight of noisy view (same mean weight) | 0.896 ± 0.004 | 0.866 ± 0.005 | 0.955 ± 0.004 | 0.097 | 0.717 | 0.953 |
| Control: w(s) shuffled across the batch | 0.895 ± 0.006 | 0.864 ± 0.009 | 0.954 ± 0.005 | 0.109 | 0.714 | 0.952 |
| **w(s) on noisy-view CE (new proposal)** | **0.899 ± 0.006** | **0.874 ± 0.005** | 0.943 ± 0.006 | **0.094** | 0.679 | 0.934 |
| w(s) on noisy-view CE and KL | 0.900 ± 0.006 | 0.875 ± 0.005 | 0.946 ± 0.004 | 0.095 | 0.676 | 0.938 |

Paired by seed, on Test B PR-AUC:
- **New proposal vs H0:** +0.016 ± 0.003, positive in 5 of 5 seeds. This is above our pre-registered rule of two seed standard deviations.
- **New proposal vs uniform down-weight:** +0.008 ± 0.003, positive in 5 of 5.
- **New proposal vs shuffled weights:** +0.009 ± 0.011, positive in 4 of 5.
- **Uniform down-weight vs H0:** +0.009 ± 0.002.

So about half of the gain is SNR-specific and half comes from giving mixed views less total weight.

**Cost.** The new loss is worse on Test A (0.943 vs 0.954) and on strongly mixed audio (−10 dB sweep 0.679 vs 0.719). It makes the model more conservative on buried signals: it gains on the real unseen low-SNR domain and loses on extreme synthetic noise. We report this rather than hide it.

![](../figures/10_ta_response.png)

## 4. One real training step (actual HumBugDB windows, model halfway through training, s0 = 5 dB)

Weight: w(s) = sigmoid(0.4 · (s − s0)). The gradient columns are ∂L/∂z₂, the push on the noisy view's logit; a negative value pushes toward "mosquito".

| Clip (experiment, file, offset) | Label | SNR of mix | p(clean) | p(noisy) | w(s) | CE noisy | KL | Gradient H0 | Gradient old (w on KL) | Gradient new (w on CE) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1. Thailand cup, 3086, 9.6 s | mosquito | +14.5 dB | 1.000 | 1.000 | 0.98 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 2. Tanzania cup, 222443, 1.9 s | mosquito | +1.4 dB | 1.000 | 0.957 | 0.19 | 0.044 | 0.044 | −0.043 | −0.052 | −0.008 |
| 3. Tanzania cup, 220737, 0.0 s | mosquito | −8.4 dB | 0.988 | 0.464 | 0.005 | 0.768 | 0.702 | −0.536 | −0.538 | −0.002 |
| 4. Tanzania cup, 220022, 34.6 s | background | +4.3 dB | 0.075 | 0.034 | 0.43 | 0.034 | 0.020 | +0.034 | +0.016 | +0.015 |

Clip 3 is the whole argument:
- After mixing at −8.4 dB the model is unsure (0.46), and our probe says such mixtures are often indistinguishable from background.
- H0 pushes hard to call it mosquito (−0.536). That teaches the head that this kind of noisy background means "mosquito".
- The old proposal left that push untouched (−0.538).
- The new proposal removes it (−0.002), while clean and clearly audible views still train at full strength.

## 5. Revised method and next steps

- **Revised loss:** L = CE(z₁, y) + λ_sup · w(s) · CE(z₂, y), with w(s) = sigmoid(0.4 · (s − s0)) and s0 annealed from 10 dB to 0 dB. The KL invariance term becomes an ablation.
- **New name:** *SNR-aware reliability weighting of noise-augmented views*. Related work: example reweighting under label noise (Ren et al., ICML 2018) and curriculum learning (Bengio et al., 2009).
- **GPU stage (unchanged infrastructure):** LoRA runs for H0, uniform down-weight, shuffled w(s) and the new loss, with 3 seeds each, then the full ablation set.
- **Open questions:**
  - whether the gain holds once the encoder adapts;
  - whether a softer weight (s0 lower) recovers the Test A and −10 dB losses.
