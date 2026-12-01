# Harmonic-Focus AST & Same-Species Nuisance Erasure for Noise- and Domain-Robust Mosquito Audio Classification

> **Start here:**
> - **Full Story, Verified 2025–2026 SSL & SOTA Tables, All 7 Figures, and 12 Viva Q&As (Markdown):** [`results/FINAL_STORY_AND_VIVA_GUIDE.md`](results/FINAL_STORY_AND_VIVA_GUIDE.md)
> - **Executive Visual PDF (all 7 figures + complete 3-seed tables):** [`results/FINAL_STORY_AND_VIVA_GUIDE.pdf`](results/FINAL_STORY_AND_VIVA_GUIDE.pdf)
> - **Complete Technical Handoff & Reproduction Guide:** [`HANDOFF.md`](HANDOFF.md)

Undergraduate Deep Learning course project (Plaksha University, Nov–Dec 2026). We cover **both** mosquito acoustic tasks across **all three datasets** (**HumBugDB**, **BioDCASE 2026 Task 5 CD-MSC**, and **ESC-50**), **3 backbone families** (`FDY-CRNN`, Standard LoRA AST, and `HF-AST` / `HF-AST v2`), and **2018–2026 SSL methods** over **170+ controlled HPC runs**.

## Headline Verified Results vs. 2026 State-of-the-Art

| Benchmark & Task | Verified Published / 2026 SOTA | Previous Project Best | **Our Novel Method** | Gain & Statistical Proof |
|---|---|---|---|---|
| **Task 1a — HumBugDB Detection (100% labels, Test B)** | Kiskin et al. (`arXiv:2110.07607`) BNN-ResNet18: `0.749 PR / 0.770 ROC` *(ResNet50: 0.750 / 0.76)* | LoRA AST H0 (3s): `0.909 PR / 0.913 ROC` | **HF-AST (`hf_det_nocf`, 3 seeds):** **`0.924 PR / 0.939 ROC`** (`0.966` Test A) | **+17.5 PR / +16.9 ROC** vs published; **+0.0276 ROC** `[+0.0046, +0.0577]` vs H0 (sig., 3/3 seeds); **`0.831`** at −10 dB w/ Counterfactual Twin |
| **Task 1b — HumBugDB Semi-Supervised (ONLY 30% labels, Test B)** | FixMatch 2020: `0.919 / 0.922`<br>FlexMatch 2021: `0.923 / 0.928`<br>**SST 2025** (`arXiv:2506.00467`, 3s): `0.911 ± 0.029 / 0.914 ± 0.035` | Unweighted KL 30% (3s): `0.927 PR / 0.933 ROC` | **HF-AST v1 SSL (`hf_ssl30_nocf`, 3 seeds):** **`0.9345 ± 0.008 PR / 0.9450 ± 0.008 ROC`** *(peak `0.943 / 0.952`; **10% labels: `0.936 / 0.949`**; **5% labels: `0.912 / 0.923`**!)* | **3-SEED CHAMPION & TIGHTEST SD!** Sig. beats **100% H0** (`+0.0270 PR / +0.0315 ROC`, 3/3 seeds), **FixMatch** (`+0.0171 ROC`), & **SST 2025** (`+0.0168 PR / +0.0216 ROC`, all `p < 0.05`). Even **5% labels** beats 100% H0! |
| **Task 2 — BioDCASE 2026 CD-MSC Species (Dev Test Unseen Domains, `BA_unseen`)** | Hou et al. MTRCNN (`arXiv:2603.20118`): `0.175` paper / `0.185` repo<br>Gong et al. (`arXiv:2610.09737`) Fine-Tune: `0.215`<br>Gong et al. Frozen BEATs: `0.259`<br>**Gong et al. Frozen Perch+MMD: `0.299`** (`0.308` ens)<br>**Gong et al. Frozen Perch Composite: `0.307`** (`0.313` ens)<br>*(Separate hidden eval ref — Shestakov_JKU Champion, Perch 2.0: `0.318` base / `0.362` gated)* | LoRA AST H0: `0.234`<br>Frozen AST: `0.264`<br>Frozen L12 AST+MMD: `0.278` | **Multi-Layer Wingbeat AST + SS-DNE + MMD + SupCon (5 seeds):** **`0.3083 ± 0.0076`** *(5-seed ens **`0.3110`**)* | **+12.3 to +13.3 pts** vs baseline; **+3.1 pts (>5σ)** vs AST+MMD; **beats Gong et al. Perch+MMD (`0.299`) & matches Perch composite (`0.307`) on the dev split using AudioSet AST alone**; domain leakage **95.6% → 77.7%**! |

## Our Innovations & 2025–2026 Architecture/SSL Benchmark

1. **Harmonic-Focus AST (`HF-AST`, [`src/hf_ast.py`](src/hf_ast.py) & [`src/train_hf.py`](src/train_hf.py)) — Task 1 Detection & Semi-Supervised SSL:**
   - **Frequency-Contrast Filter:** subtracts a smooth frequency moving average to cancel smooth microphone EQ/room tint while sharpening narrow-band mosquito wingbeats ($f_0, 2f_0, 3f_0$).
   - **Multi-Layer Harmonic Fusion (Layers 7–12):** preserves middle-layer pitch features lost in AudioSet's top layer (cf. Miron et al., ICASSP 2026).
   - **Oracle Local Patch-SNR (`Patch-IRM`) Spotlight Gate:** supervises a 216-patch audibility gate $a_p \in [0,1]$ from exact synthetic-mixing local tile SNR (and **Self-Guided Patch-IRM** on unlabelled SSL clips) — **zero test-time oracle needed!**
   - **2025–2026 Extensions & 3rd Backbone Family:** Tested **SST/SAT-SED (2025)**, **Frequency-Dynamic Conv Stem (`FDY-Stem`, 2025)** (`0.9401 PR / 0.0634 ECE` on Seed 0), **Looped Harmonic Refiner (`LAST-Head`, Oct 2026)** (`0.9543 ROC / 0.8284 @ −10 dB` on Seed 0), **Conditional Mixup + InfoNCE (`ATST-SEDv2`, SMC 2026)** (`0.9833` Test A), **Focus-Protected Aug (Sept 2026)**, combined **`HF-AST v2` (3 seeds)** (cutting SST's variance 2.4× and significantly beating plain SST!), and a scratch **1.5M-param `FDY-CRNN`** ([`src/train_fdy_crnn.py`](src/train_fdy_crnn.py)) that beats AST on Test A (`0.977`) & −10 dB (`0.828`) while collapsing on unseen Test B (`0.744`), cleanly isolating *why* AudioSet pretraining + global attention solve cross-device shift.
2. **Same-Species Cross-Domain Nuisance Eraser (`SS-DNE`, [`src/cdmsc_nuisance_eraser.py`](src/cdmsc_nuisance_eraser.py) & [`src/cdmsc_ssdne_supcon.py`](src/cdmsc_ssdne_supcon.py)) — Task 2 BioDCASE 2026 CD-MSC Species:**
   - **Wingbeat-Band Patch Pooling (`f=1..7`):** drops 42% off-band nuisance patches (<320 Hz mic rumble + >3 kHz empty/alias) across AST Layers 6–12.
   - **Closed-Form Nuisance Eraser $W_{\text{scrub}} = (I + \alpha S_{\text{dom}})^{-1/2}$:** isolates pure lab-shift directions strictly from multi-lab training species ($\bar{e}_{s,d} - \bar{e}_s$) + synthetic noise/EQ shifts (tuned strictly via training-only LODO-CV, **zero test-time domain labels**).

## Repository Layout

| Path | Contents |
|---|---|
| `results/FINAL_STORY_AND_VIVA_GUIDE.md` & `.pdf` | **Complete project story, verified 2025–2026 SOTA & SSL tables, all 7 figures, and 12 Viva Q&As** |
| `HANDOFF.md` | **Complete technical handoff, 3-seed paired bootstraps, 6-SNR tables, and reproduction guide** |
| `src/hf_ast.py`, `src/train_hf.py` | **Harmonic-Focus AST** (`HF-AST` / `HF-AST v2`: Lifter, `FDY-Stem`, Multi-Layer, `Patch-IRM`, `LAST-Head`, `SST 2025`, `Cond-Mixup+InfoNCE`, `bfloat16`, 0 NaNs) |
| `src/train_fdy_crnn.py` | **Scratch 1.5M-param Frequency-Dynamic CRNN** (3rd non-Transformer backbone, supervised & SSL) |
| `src/cdmsc_nuisance_eraser.py`, `src/cdmsc_ssdne_plus.py`, `src/cdmsc_ssdne_supcon.py` | **Same-Species Cross-Domain Nuisance Eraser (`SS-DNE`)** + 5-seed factorial ablations on BioDCASE 2026 CD-MSC |
| `src/viz_patch_focus.py`, `src/build_viva_figures.py`, `src/make_final_viva_pdf.py` | Real Patch-Focus spectrogram heatmaps, recording-level paired bootstraps, all 7 publication figures, and PDF builder |
| `src/train_final.py`, `src/train_ssl.py`, `src/train_lora.py`, `src/noise_vae.py` | Earlier baselines (21 Nov supervised grid, 27 Nov SSL benchmark, Noise-VAE track) |
| `figures/hf_*.png` | All 7 final publication figures (Detection SOTA, 5–100% SSL Curve, 2025–2026 Arch & Multi-SNR Sweep, Patch-Focus Heatmaps, Species SOTA, 5-Seed Factorial Synergy, Per-Species Recall) |
| `results/runs/` & `results/final_complete_metrics.json` | Full `final.json` & `preds_*.npz` for all runs including all 19 Dec 1–2 SSL/arch runs (enough to reproduce every bootstrap on CPU) |
| `hpc/ssl26_screen.tsv`, `hpc/ssl26_job.slurm`, `hpc/hf_job.slurm` | Preemption-safe Plaksha HPC SLURM scripts & experiment queues |
| `src/run_colab_ssl26.py`, `notebooks/colab_hf_standalone.ipynb` | Self-contained Google Colab GPU fallback runner |
| `results/VIVA_COMPLETE_FINDINGS.md`, `docs/reports/` | Complete historical trail (21 Nov pre-registered failure autopsy, 27 Nov SSL + VAE findings, TA response) |

## Data & Model
- **HumBugDB:** CC BY 4.0 · **BioDCASE 2026 CD-MSC:** CC BY 4.0 · **ESC-50:** CC BY-NC 4.0 (insects excluded) · fetched via `src/download_data.py` (supports `--humbug_only`).
- Backbone: [`MIT/ast-finetuned-audioset-10-10-0.4593`](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593).
