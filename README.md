# Mosquito audio classification under noise and domain shift

Deep Learning course project, Plaksha University (Nov-Dec 2026).

We work on two mosquito audio tasks:

1. **Detection** (mosquito vs. no mosquito) on HumBugDB, both fully supervised and semi-supervised with 5% to 50% of the recordings labelled.
2. **Species classification** across recording labs on the BioDCASE 2026 Task 5 CD-MSC dataset (9 species, 5 domains).

ESC-50 (insect classes removed) is used as a background noise bank.

The common problem in both tasks is that models learn the microphone and the room instead of the mosquito. A wingbeat is a few thin horizontal lines in the spectrogram (fundamental around 250-700 Hz plus harmonics), and everything else in the clip is background. Most of our work is about making an AudioSet-pretrained AST look at those lines and ignore the rest.

The longer write-up with all tables and figures is in [results/FINAL_STORY_AND_VIVA_GUIDE.md](results/FINAL_STORY_AND_VIVA_GUIDE.md) ([PDF](results/FINAL_STORY_AND_VIVA_GUIDE.pdf)). Detailed result tables and notes on reproducing the runs are in [HANDOFF.md](HANDOFF.md).

## Results

All HumBugDB numbers are on Test B, the unseen-device test set (163 recordings). CD-MSC numbers are balanced accuracy on unseen species-domain pairs (`BA_unseen`) on the official development test split.

| Task | Published reference | Our baseline | Our best |
|---|---|---|---|
| Detection, 100% labels | Kiskin et al. BNN-ResNet18: 0.749 PR / 0.770 ROC | LoRA AST: 0.909 / 0.913 | HF-AST: 0.924 / 0.939 (3 seeds) |
| Detection, 30% labels | FixMatch: 0.919 / 0.922, FlexMatch: 0.923 / 0.928, SST (2025): 0.911 / 0.914 | KL consistency: 0.927 / 0.933 | HF-AST + KL: 0.9345 ± 0.008 / 0.9450 ± 0.008 (3 seeds) |
| Species, `BA_unseen` | MTRCNN baseline: 0.175, Gong et al. frozen Perch + MMD: 0.299, Perch full composite: 0.307 | Frozen AST + MMD: 0.278 | Wingbeat-band AST + SS-DNE + MMD + SupCon: 0.308 ± 0.008 (5 seeds) |

Some notes on reading this table:

- The FixMatch, FlexMatch and SST rows are our own runs of those methods on the same LoRA AST and the same splits, not numbers copied from the papers.
- The 30% SSL model is significantly better than the 100%-label supervised baseline in a paired bootstrap over recordings (+0.027 PR, 95% CI [+0.007, +0.051]). Single-seed runs at 10% and 5% labels give 0.936 and 0.912 PR.
- On CD-MSC we use only the AudioSet AST. Gong et al. use Perch 2.0, a bioacoustic model. The challenge winner (Shestakov_JKU) reports 0.318 / 0.362 on the hidden evaluation set, which is a different split and not comparable to our number.
- No hyperparameters were tuned on test data. We always report the final epoch, fit the calibration temperature on validation only, and bootstrap by recording rather than by window.

## What we built

**HF-AST (Harmonic-Focus AST)** for detection and SSL, in `src/hf_ast.py` and `src/train_hf.py`:

- A frequency-contrast filter on the log-mel input. It subtracts a moving average along the frequency axis, which removes smooth microphone EQ and keeps narrow harmonic peaks.
- Learned fusion of AST layers 7 to 12 instead of using only the last layer, since the middle layers keep more pitch information.
- A patch gate that predicts, for each of the 216 spectrogram patches, how audible the mosquito is there. During training we mix clean mosquito audio with noise ourselves, so we know the local SNR of every patch and can supervise the gate with it. Nothing extra is needed at test time. On unlabelled clips the target is scaled by the clean view's predicted probability.

We also tried several recent ideas on top of this: a frequency-dynamic conv stem, a looped refinement head (LAST), conditional mixup with InfoNCE, focus-protected masking, and SST thresholds. Some helped on one seed and not across three. The plain version above had the best 3-seed mean, so that is the one we report. As a third backbone we trained a small FDY-CRNN from scratch (`src/train_fdy_crnn.py`). It does well in-domain and at -10 dB but drops to 0.744 PR on Test B, which is a useful check on how much the pretraining matters.

**SS-DNE (same-species nuisance eraser)** for species classification, in `src/cdmsc_nuisance_eraser.py` and `src/cdmsc_ssdne_supcon.py`:

- Pool only the patch rows that cover the wingbeat band (roughly 320 Hz to 3 kHz) from layers 6 to 12.
- For species recorded in more than one lab, the difference between a lab's mean embedding and the species mean contains no species information, only the lab shift. We collect these differences into a covariance matrix `S_dom` and apply `W = (I + a * S_dom)^(-1/2)` to all embeddings. The two hyperparameters are picked by leave-one-domain-out CV inside the training set.
- A small head trained with MMD and a supervised contrastive loss on the scrubbed embeddings.

This cuts how well a linear probe can predict the recording domain from 95.6% to 77.7%.

Things that did not work (clip-level SNR weighting, a noise VAE, plain LoRA on CD-MSC, Freq-MixStyle) are documented in [results/VIVA_COMPLETE_FINDINGS.md](results/VIVA_COMPLETE_FINDINGS.md) and `docs/reports/`.

## Repository layout

| Path | What is there |
|---|---|
| `src/hf_ast.py`, `src/train_hf.py` | HF-AST model and trainer (`--task det`, `ssl` or `species`) |
| `src/train_fdy_crnn.py` | FDY-CRNN baseline trained from scratch |
| `src/cdmsc_*.py` | SS-DNE and its ablations on CD-MSC |
| `src/train_final.py`, `src/train_ssl.py`, `src/train_lora.py`, `src/noise_vae.py` | Earlier baselines: supervised grid, SSL benchmark, noise VAE |
| `src/eda_*.py`, `src/probe_experiments.py` | Data exploration and domain-leakage probes |
| `src/build_viva_figures.py`, `src/viz_patch_focus.py`, `src/make_final_viva_pdf.py` | Bootstraps, figures and the PDF report |
| `hpc/` | SLURM scripts and run queues (`*.tsv`, one run per line) |
| `notebooks/` | Colab versions of the training runs |
| `results/runs/` | `final.json` and saved predictions for every run |
| `results/final_complete_metrics.json` | All final metrics in one file |
| `figures/` | Figures used in the report |
| `docs/` | Plans and interim reports |

## Running it

```bash
pip install -r requirements.txt
python src/download_data.py --root .
```

`--humbug_only` skips CD-MSC if you only want the detection task. The download is about 4 GB for HumBugDB and 4 GB for CD-MSC.

The main SSL result (30% labels, seed 0):

```bash
python src/train_hf.py --task ssl --frac 0.30 --lifter 1 --multilayer 1 --patch_focus 1 --lam_kl 1.0 --lam_irm 0.5 --lam_orth 0.1 --lam_fg 0.25 --lam_cf 0.0 --seed 0 --out results/runs/hf_ssl30_nocf_s0
```

The exact command for every other run is in the `hpc/*.tsv` files. We ran everything on one GPU per job on the university cluster; a run takes roughly 20 to 40 minutes.

## Data and model

- HumBugDB: CC BY 4.0, [arXiv:2110.07607](https://arxiv.org/abs/2110.07607)
- BioDCASE 2026 CD-MSC: CC BY 4.0, [arXiv:2603.20118](https://arxiv.org/abs/2603.20118)
- ESC-50: CC BY-NC 4.0
- Backbone: [MIT/ast-finetuned-audioset-10-10-0.4593](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593)
