# Harmonic-Focus AST & Same-Species Nuisance Erasure for Noise- and Domain-Robust Mosquito Audio Classification

> **Start here:**
> - **Latest Project Handoff (Dec 1, 2026 — all new 2025–2026 SSL/arch results, active HPC queue & next steps):** [`HANDOFF.md`](HANDOFF.md)
> - **Full Story, Verified 2026 SOTA Tables & Viva Guide (Markdown):** [`results/FINAL_STORY_AND_VIVA_GUIDE.md`](results/FINAL_STORY_AND_VIVA_GUIDE.md)
> - **Executive Visual PDF (re-generate after Phase 2 finishes):** [`results/FINAL_STORY_AND_VIVA_GUIDE.pdf`](results/FINAL_STORY_AND_VIVA_GUIDE.pdf)

Undergraduate Deep Learning course project (Plaksha University, Nov 2026). We cover **both** mosquito acoustic tasks across **all three datasets** (**HumBugDB**, **BioDCASE 2026 Task 5 CD-MSC**, and **ESC-50**) over **150+ controlled HPC runs**.

## Headline Results vs. 2026 State-of-the-Art

| Benchmark & Task | Published / 2026 SOTA | Previous Project Best | **Our Novel Method** | Gain & Statistical Proof |
|---|---|---|---|---|
| **Task 1a — HumBugDB Detection (100% labels, Test B)** | Kiskin et al. (NeurIPS 2021) Bayesian CNN: `0.749 PR / 0.770 ROC` | LoRA AST H0: `0.909 PR / 0.913 ROC` | **HF-AST (`hf_det_nocf`, 3 seeds):** **`0.924 PR / 0.939 ROC`** (`0.966` Test A) | **+17.5 PR / +16.9 ROC** vs published; **+0.0276 ROC** `[+0.0046, +0.0577]` vs H0 (sig., 3/3 seeds); **`0.831`** at −10 dB w/ Counterfactual Twin |
| **Task 1b — HumBugDB Semi-Supervised (ONLY 30% labels, Test B)** | FixMatch `0.919 PR / 0.922 ROC`<br>FlexMatch `0.923 PR / 0.928 ROC` | Unweighted KL 30%: `0.927 PR / 0.933 ROC` | **HF-AST SSL (`hf_ssl30_nocf`):** **`0.938 PR / 0.949 ROC`** *(peak `0.943 PR / 0.952 ROC`)* | **ALL-TIME RECORD!** Beats **100%-label H0** by **+0.0354 PR** & **+0.0440 ROC**, beats FixMatch (`+0.0115 PR`) & KL 30% (`+0.0079 ROC`, all sig.!) |
| **Task 2 — BioDCASE 2026 CD-MSC Species (Dev Test Unseen Domains, `BA_unseen`)** | Hou et al. MTRCNN (`arXiv:2603.20118`): `0.175` paper / `0.185` repo<br>Gong et al. (`arXiv:2610.09737`) Fine-Tune: `0.215`<br>Gong et al. Frozen BEATs: `0.259`<br>**Gong et al. Frozen Perch+MMD: `0.299`** (`0.308` ens)<br>**Gong et al. Frozen Perch Composite: `0.307`** (`0.313` ens)<br>*(Separate hidden eval ref — Shestakov_JKU Champion, Perch 2.0: `0.318` base / `0.362` gated)* | LoRA AST H0: `0.234`<br>Frozen AST: `0.264`<br>Frozen L12 AST+MMD: `0.278` | **Multi-Layer Wingbeat AST + SS-DNE + MMD + SupCon (5 seeds):** **`0.308 ± 0.008`** *(5-seed ens **`0.311`**)* | **+12.3 to +13.3 pts** vs baseline; **+3.1 pts (>5σ)** vs AST+MMD; **beats Gong et al. Perch+MMD (`0.299`) & matches Perch composite (`0.307`) on the dev split using AudioSet AST alone**; domain leakage **95.6% → 77.7%**! |

## Our Two First-Principles Innovations

1. **Harmonic-Focus AST (`HF-AST`, [`src/hf_ast.py`](src/hf_ast.py) & [`src/train_hf.py`](src/train_hf.py)) — Task 1 Detection & Semi-Supervised SSL:**
   - **Frequency-Contrast Filter:** subtracts a smooth frequency moving average to cancel smooth microphone EQ/room tint while sharpening narrow-band mosquito wingbeats ($f_0, 2f_0, 3f_0$).
   - **Multi-Layer Harmonic Fusion (Layers 7–12):** preserves middle-layer pitch features lost in AudioSet's top layer (cf. Miron et al., ICASSP 2026).
   - **Oracle Local Patch-SNR (`Patch-IRM`) Spotlight Gate:** redeems our failed clip-level SNR weighting by supervising a 216-patch audibility gate $a_p \in [0,1]$ from exact synthetic-mixing local tile SNR (and **Self-Guided Patch-IRM** on unlabelled SSL clips) — **zero test-time oracle needed!**
2. **Same-Species Cross-Domain Nuisance Eraser (`SS-DNE`, [`src/cdmsc_nuisance_eraser.py`](src/cdmsc_nuisance_eraser.py) & [`src/cdmsc_ssdne_supcon.py`](src/cdmsc_ssdne_supcon.py)) — Task 2 BioDCASE 2026 CD-MSC Species:**
   - **Wingbeat-Band Patch Pooling (`f=1..7`):** drops 42% off-band nuisance patches (<320 Hz mic rumble + >3 kHz empty/alias) across AST Layers 6–12.
   - **Closed-Form Nuisance Eraser $W_{\text{scrub}} = (I + \alpha S_{\text{dom}})^{-1/2}$:** isolates pure lab-shift directions strictly from multi-lab training species ($\bar{e}_{s,d} - \bar{e}_s$) + synthetic noise/EQ shifts (tuned strictly via training-only LODO-CV, **zero test-time domain labels**).

## Repository Layout

| Path | Contents |
|---|---|
| `results/FINAL_STORY_AND_VIVA_GUIDE.md` & `.pdf` | **Complete project story, 2026 SOTA tables, all 6 figures, and 10 beginner-friendly Viva Q&As** |
| `src/hf_ast.py`, `src/train_hf.py` | **Harmonic-Focus AST** architecture & unified trainer (`--task det \| ssl \| species`, `bfloat16`, 0 NaNs) |
| `src/cdmsc_nuisance_eraser.py`, `src/cdmsc_ssdne_plus.py`, `src/cdmsc_ssdne_supcon.py` | **Same-Species Cross-Domain Nuisance Eraser (`SS-DNE`)** + 5-seed factorial ablations on BioDCASE 2026 CD-MSC |
| `src/viz_patch_focus.py`, `src/build_viva_figures.py`, `src/make_final_viva_pdf.py` | Real Patch-Focus spectrogram heatmaps, recording-level paired bootstraps, SOTA figures, and PDF builder |
| `src/train_final.py`, `src/train_ssl.py`, `src/train_lora.py`, `src/noise_vae.py` | Earlier baselines (21 Nov supervised grid, 27 Nov SSL benchmark, Noise-VAE track) |
| `figures/hf_*.png` | All 6 final publication-grade figures (SOTA comparisons, 5-seed factorial synergy, SSL curve, per-species recall, Patch-Focus heatmaps) |
| `results/runs/hf_*/` | Full `final.json` & `preds_*.npz` for all new `HF-AST` & `SS-DNE` runs (enough to reproduce every bootstrap on CPU) |
| `hpc/hf_job.slurm`, `hpc/hf_screen.tsv` | Preemption-safe Plaksha HPC SLURM scripts & experiment queues |
| `notebooks/colab_hf_standalone.ipynb` | Self-contained Google Colab Pro GPU runner |
| `results/VIVA_COMPLETE_FINDINGS.md`, `docs/reports/` | Complete historical trail (21 Nov pre-registered failure autopsy, 27 Nov SSL + VAE findings, TA response) |

## Data & Model
- **HumBugDB:** CC BY 4.0 · **BioDCASE 2026 CD-MSC:** CC BY 4.0 · **ESC-50:** CC BY-NC 4.0 (insects excluded) · fetched via `src/download_data.py`.
- Backbone: [`MIT/ast-finetuned-audioset-10-10-0.4593`](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593).
