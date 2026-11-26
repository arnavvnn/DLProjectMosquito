# Next steps: mentor's two suggestions (handoff, 26 Nov 2026)

Status: **specified, not implemented.** Nothing below has been run. This file is the spec for whoever picks up the work, plus the design decisions already worked out against the existing code.

The two tracks come from the mentor:
1. **Track 1, semi-supervised learning (SSL):** simulate a low-label setting (30% labelled, 70% unlabelled) and compare SSL methods.
2. **Track 2, noise VAE:** learn a VAE on noise-only audio and use its latent code as an extra input to the classifier.

## Read this first: what the existing results already say

Any write-up of these tracks has to be consistent with the 21 Nov results (`docs/reports/final_results.md`, `docs/reports/afternoon_addendum_21nov.md`):

- **SNR reliability weighting failed its pre-registered test.** It scored Test B PR-AUC −0.038 vs plain noise mixing (H0), and the CI excludes zero at both window and recording level.
- **SNR-weighted KL was worse than unweighted KL** (−0.008, CI [−0.012, −0.006]).
- **Unweighted clean-vs-noisy KL consistency helps** (+0.012 over H0, 5 of 5 seeds). It is the current best method, alongside the exploratory counterfactual noise twin.
- **The diagnosis:** with LoRA the encoder learns from heavily buried mixtures (H0 still reaches PR-AUC 0.81 at −10 dB). So anything that down-weights low-SNR views throws away useful signal.

So **do not frame Track 1 as "proving" that SNR-weighted SSL wins.** Frame it as a test, and include the unweighted-KL SSL arm, because that is the method our own data supports. A prior hypothesis was that FixMatch/FlexMatch "collapse at −10 dB" because hard pseudo-labels get forced onto inaudible strong views. Be careful with it: in our setup the pseudo-label comes from the clean (weak) view, and H0 already trains with true hard labels on −10 dB views and benefits from it. The collapse may not happen. Report whatever the data shows.

## Track 1: SSL benchmark (`src/train_ssl.py`, to write)

**Build on `src/train_final.py`, don't fork the pipeline.** Import `Views`, `EvalSet`, `weighted_ce`, `kl_consistency`, `det_report`, `fit_temperature` and `logits` from `train_final`, and `ASTClassifier`, `humbug_tables` and `worker_init` from `train_lora`. Write `final.json` and `preds_*.npz` in exactly the format of `train_final.py`. Then `src/analyze_final.py`-style analysis and the existing Test A SNR sweep (−10, −5, 0, 5, 10 dB, clean; held-out `pool_eval` background) work unchanged.

**Labelled/unlabelled split.**
- Split by **recording id** (`id` column), not by window, so windows of one recording never land on both sides.
- Stratify by (`experiment`, `label`).
- Labelled fraction 0.30. Make the split a function of the seed, and use the same split for every method within a seed.

**Supervised part (every arm).**
- Identical to H0: clean and noisy views of each labelled clip, BCE on both, no weighting.
- Same schedule as the 21 Nov runs: 10 epochs × 600 steps, batch 16, LoRA r 8, lr 3e-4, OneCycle; evaluate the final epoch; temperature fitted on validation only.

| Arm id | What it is | Unlabelled loss |
|---|---|---|
| `ssl_sup30` | lower bound, 30% labels only | none |
| `ssl_oracle` | upper bound, 100% labels (same code path; should reproduce `det_h0` ≈ 0.911) | none |
| `ssl_selftrain` | Interspeech 2018 bootstrapping (arXiv:1810.06635) | Start from the `ssl_sup30` adapter of the same seed. 3 iterations, each: predict the clean unlabelled windows, keep those with confidence \|p − 0.5\| · 2 above a threshold (suggested 0.9, then 0.8, then 0.7), hard pseudo-label p > 0.5, fine-tune 3 × 600 steps on labelled + pseudo-labelled. |
| `ssl_fixmatch` | Sohn et al. 2020 | Weak view = clean view with gain/shift (Views view 1), forwarded under `no_grad`. Strong view = noise-mixed view 2 (SNR −10..20 dB, out-of-band replacement, channel colour). Mask = max(p, 1 − p) ≥ τ, τ = 0.90; BCE(strong, hard pseudo-label) · mask. No SNR gating. |
| `ssl_flexmatch` | Zhang et al. 2021, curriculum pseudo-labelling | Same as FixMatch, but per-class threshold T_c = M(β_c) · τ, M(x) = x / (2 − x). β_c = σ_c / max(max_c σ, N_unused) (warm-up form). σ_c counts unlabelled samples last predicted as class c with confidence > τ. Needs a per-sample memory, so the unlabelled dataset must return its index. |
| `ssl_snrmatch` | our earlier proposal | No pseudo-labels: w(s) · KL(stopgrad p_clean ‖ p_noisy) on unlabelled clips, w(s) = sigmoid(0.4 (s − s0(t))), s0 annealed 10 → 0 dB over the first half (as in `train_final`). |
| `ssl_klmatch` | **our current best method, as SSL** | Same as `ssl_snrmatch` with w = 1. |

**Settings and diagnostics.**
- Unlabelled ratio μ = 2 (32 unlabelled clips per step), λ_u = 1.
- **Log the pseudo-label quality.** Ground truth is available for the "unlabelled" pool, so per epoch log the mask rate and pseudo-label accuracy, and break both down by the strong view's SNR bin. This is the direct evidence for or against the "label noise at −10 dB" story.

**Metrics.**
- Test A and Test B PR-AUC and ROC-AUC, ECE raw and temperature-scaled, and PR-AUC on the SNR sweep.
- Gap recovered on Test B, paired by seed:

  Gap recovered = (score_method − score_sup30) / (score_oracle − score_sup30) × 100%

- Paired bootstrap at **recording level**, resampling Test B `id`s (window-level CIs are too narrow; see the addendum §8). Key comparisons:
  - klmatch vs sup30;
  - klmatch vs fixmatch;
  - snrmatch vs klmatch;
  - fixmatch vs sup30 at −10 dB.

## Track 2: noise VAE (`src/noise_vae.py`, `src/train_vae_classifier.py`, to write)

**VAE training data.**
- HumBugDB `bg_pool == "pool_train"` windows plus `data/esc50_bg.parquet` (insects class already excluded).
- **Never use `pool_eval`.** It is the held-out noise of the SNR sweep.
- Hold out 10% for a validation reconstruction curve.

**Input.**
- Exactly the AST input features: kaldi fbank, 128 mel bins, 192 frames, normalised (x − (−4.2677393)) / (2 · 4.5689974), as in `ASTClassifier.fbank`.
- Precompute and cache them; capping at about 12k windows keeps this under 1 GB in fp16.

**Model.**
- Encoder: conv stride 2 × 4 (32, 64, 128, 256 channels) down to 256 × 12 × 8, then linear layers to μ and log σ², d_z = 64. The decoder mirrors it.
- Loss: summed MSE + β · KL, β = 1, with KL warm-up over the first ~5 epochs to avoid posterior collapse.
- Log a "predict the mean spectrogram" MSE as a floor, so the reconstruction curve means something.

**Classifier.**
- Subclass `ASTClassifier`, holding a frozen VAE encoder in eval mode.
- z_noise = μ of the same input view.
- Head on [LayerNorm(h_AST, 768), LayerNorm(z_noise, 64)], then Dropout, then Linear. Name the module `head` so `train_final`'s checkpoint filter saves it.
- The cheapest route is to monkeypatch `train_final.ASTClassifier` with the subclass and call `train_final.main()` with `--weight none`. That gives the H0 recipe, so the baseline is the existing `det_h0` runs (same code, same seeds) and no rerun is needed.

**Figures.**
- Reconstruction and KL curves.
- t-SNE of μ for held-out noise, coloured by source (HumBugDB experiment, ESC-50 category).
- t-SNE of Test B windows coloured by label and device. If the noise latent separates mosquito from non-mosquito, the head may be using it as a shortcut. Check that before claiming disentanglement.

## Compute and how to run it

**Budget.**
- An H0 run took about 12 min on the RTX PRO 6000 (21 Nov). SSL arms forward about 3× more clips per step, so roughly 30 to 40 min each.
- Full grid: 7 SSL arms × 3 seeds, plus 1 VAE, plus 3 VAE-classifier runs, ≈ 10 GPU-hours. That's about 5 h of wall time with 2 workers (the student limit).

**Runner.** Reuse the queue runner (`hpc/worker.slurm`):
- It currently calls `src/train_final.py` only. Either generalise it so the tsv line names the script, or add a second worker for the new scripts.
- Order the queue so that `noise_vae` and every `ssl_sup30_s*` run come first. `ssl_selftrain_s*` and `vae_cond_s*` depend on them, so make those scripts wait for or check the dependency's output file.

**Before the full grid:** do a smoke test with `--limit` and 1 epoch × 50 steps, as in `hpc/smoke.slurm`.

## Deliverables expected

**Figures** (`figures/`):
- `ssl_benchmark_comparison.png`
- `ssl_gap_recovered.png`
- `ssl_snr_breakdown.png`
- `vae_reconstruction_and_tsne.png`
- `vae_vs_standard_roc.png`

**Report:** `results/VIVA_COMPLETE_FINDINGS.md` with mean ± sd tables on Test A and Test B, recording-level CIs, conclusions that follow the numbers, and five anticipated viva questions.
