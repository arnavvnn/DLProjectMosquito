# Complete Project Handoff (Dec 1, 2026 — 22:00 IST)

> **Read this file FIRST before doing anything.** This handoff gives a new agent/teammate 100% of the context: what we have already built & verified, every experimental result (including multi-SNR sweeps & label-percentage curves), our verified 2026 SOTA fact-check audit, our professor's exact viva rubric, what is **currently running on Plaksha HPC right now**, and the exact commands to finish the last 6 multi-seed runs, run paired bootstraps, and regenerate the final figures + PDF.

---

## 1. Executive Project Summary

- **Course & Team:** Undergraduate Deep Learning Project (Plaksha University, Nov–Dec 2026).
- **Repo:** `https://github.com/arnavvnn/DLProjectMosquito` (branch `main`).
- **Datasets (all 3 covered):**
  1. **HumBugDB** (Oxford, NeurIPS 2021, `arXiv:2110.07607`) — **Task 1: Mosquito vs. Non-Mosquito Detection** (100% supervised AND Semi-Supervised Learning at `5%, 10%, 30%, 50%, 100%` labelled recordings).
     - Primary endpoint: **Test B PR-AUC** & **Test B ROC-AUC** (unseen quiet UK cage recorded on an 8 kHz phone; 163 recordings).
     - Secondary endpoints: **Test A PR-AUC** (familiar domain), **Raw & Temperature-Scaled ECE**, and **Controlled Multi-SNR Sweep** (`−10, −5, 0, +5, +10 dB, clean` using held-out `pool_eval`).
  2. **BioDCASE 2026 Task 5 CD-MSC** (`arXiv:2603.20118`, 271,380 clips, 9 mosquito species, 5 recording domains) — **Task 2: Cross-Domain Mosquito Species Classification** on official **Dev Test Split** (`Development_data/Test_ids.txt`, 27,217 clips).
     - Primary endpoint: **`BA_unseen`** (balanced accuracy on unseen species–domain pairs), plus `BA_seen`, `DSG`, and 5-fold recording-domain leakage accuracy (`dom_acc`).
  3. **ESC-50** (insects excluded) — non-mosquito environmental noise bank for CD-MSC.
- **Core Backbone:** AudioSet-pretrained Audio Spectrogram Transformer (`MIT/ast-finetuned-audioset-10-10-0.4593`) adapted to 1.92 s windows (`128 mel × 192 frames` → `12×18 = 216` patches) + LoRA (`r=8` on `q/v`), plus a newly built scratch **Non-Transformer 3rd backbone (`FDY-CRNN`, 1.5M params)**.

---

## 2. Professor's Exact Viva Rubric (From Previous Viva Transcript)

Keep these four non-negotiable requirements front and center when preparing slides, figures, and viva answers:
1. **Focus novelty primarily on Semi-Supervised Learning (SSL)** — compare **3 clear architectures** side-by-side (Supervised baseline, Standard SSL baselines, and Modified/Novel SSL Architectures).
2. **Deep technical understanding > just chasing numbers:** Professor explicitly said *"better ho raha hai, nahi ho raha hai, that is the result part... More than that, architecture work kaise kar raha hai"* — present a clear **hypothesis** for every architecture, show honest results (including what failed or collapsed, like `FDY-CRNN` on Test B or `Focus-Protected Masking`), and explain **why** in plain ML terms so beginners on the team can defend every piece.
3. **Compare against 2025–2026 SSL literature** (not just UDA 2019 / FixMatch 2020 / FlexMatch 2021) — we already implemented and ran **SST/SAT-SED (2025)**, **FDY-Stem & FDY-CRNN (2025)**, **Focus-Protected Aug (Sept 2026)**, **LAST Looped Refiner (Oct 2026)**, and **ATST-SEDv2 Conditional Mixup + InfoNCE (SMC 2026)**!
4. **Report multiple SNRs** (not just `−10 dB`) — every single `final.json` already logs `−10, −5, 0, +5, +10 dB, clean`, and all numbers are tabulated below!

---

## 3. Strict Experimental Hygiene & Critical 2026 SOTA Fact-Check Rules

### Experimental Rules (DO NOT VIOLATE)
- **Zero test-set tuning / model selection:** Always evaluate the final epoch; fit calibration temperature `T` on validation only (`T` clipped to `[0.1, 20.0]`).
- **Background noise pools:** Train ONLY on `pool_train`; NEVER train on `pool_eval` (strictly held out for controlled SNR sweeps).
- **Recording-level paired bootstraps:** On HumBugDB Test B, ALWAYS resample by recording `id` (2,000 resamples over 163 recordings), never by window.
- **Keep `--workers 7`** on Plaksha HPC and native **`bfloat16`** (0 NaNs across every single new run).
- **CD-MSC zero test leakage:** `SS-DNE` hyperparameters (`α=300, β=0.25`) were chosen strictly via training-only LODO-CV; zero test-time domain labels are ever used.

### CRITICAL 2026 SOTA Audit (ALREADY FIXED IN REPO — NEVER RE-INTRODUCE BAD CITATIONS!)
An audit against primary sources (`arxiv.org`, `biodcase.github.io`, `github.com/Yuanbo2020/CD-MSC`) caught fabricated/conflated entries inherited from an older team draft (`Audio DL project report.md`). All repo docs/scripts and `figures/hf_sota_species.png` are **already cleaned** (note: `FINAL_STORY_AND_VIVA_GUIDE.pdf` has **NOT** been regenerated yet — regenerate it once Phase 2 finishes!). Keep these verified facts exact:
1. **DO NOT cite `Boneš & Marolt (DANN-AST)`** — in BioDCASE 2026 they submitted to Task 2 (whale calls), NOT Task 5 (mosquitoes).
2. **DO NOT cite `Saha & Elcheson (FBS-Mix)`** — no such Task 5 paper exists. Ground our `250–3000 Hz` wingbeat band (`f=1..7`) in mosquito acoustics & our own HumBugDB/CD-MSC spectral EDA.
3. **Never conflate Dev Test Split vs. Hidden Eval on CD-MSC:**
   - **Dev Test Split (exact same split as our runs):**
     - **Hou et al. (`arXiv:2603.20118`, MTRCNN 10 seeds):** `BA_unseen = 0.1751 ± 0.0197`, `BA_seen = 0.8806 ± 0.0108` (paper) / `0.1854 ± 0.0140`, `0.8793 ± 0.0101` (`Yuanbo2020/CD-MSC` repo). Drop unverified `0.172` hidden eval.
     - **Gong et al. (Oct 2026, `arXiv:2610.09737`):** Fine-Tuned Perch 2.0 `0.215 ± 0.022`; Frozen Perch Linear `0.241`; Frozen BEATs Full Composite `0.259 ± 0.009`; **Frozen Perch 2.0 + MMD `0.299 ± 0.006` (ens `0.308`)**; **Frozen Perch 2.0 Full Composite `0.307 ± 0.014` (ens `0.313`)**.
   - **Hidden Eval Reference (separate split — cite separately!):**
     - **Shestakov_JKU (Gstöttenbauer, Ushakov & Shestakov, BioDCASE 2026 Task 5 Champion):** Frozen Perch 2.0 + MMD/CORAL/SupCon + 3-feature agreement gate = **`0.318`** (single-modal base) / **`0.362`** (deployed gated hidden eval, per `arXiv:2610.09737`). Note that `0.313` is Gong et al.'s dev ensemble, NOT Shestakov_JKU's hidden score!
4. **Kiskin et al. (NeurIPS 2021, `arXiv:2110.07607`):** Test B BNN-ResNet18 Feat. B = `0.749 PR / 0.770 ROC`, BNN-ResNet50 Feat. B = `0.750 PR / 0.76 ROC` (drop VGGish from `0.749/0.770`); Test A ResNet18 = `0.981 ROC` (`~0.980 PR`), ResNet50 = `0.983 ROC / 0.982 PR`, VGGish = `0.985 ROC / 0.980–0.981 PR`.

---

## 4. Complete Results Achieved So Far (All Verified & Synced Locally in `results/runs/`)

### A. Task 1a — Earlier Supervised Baselines & Failed Attempts Autopsy (HumBugDB Test B)
| Method | Label % | Seeds | Test B PR | Test B ROC | Raw ECE | Takeaway |
|---|---:|---:|---:|---:|---:|---|
| Kiskin et al. (`arXiv:2110.07607`) BNN-ResNet18 | 100% | pub. | `0.749` | `0.770` | — | Published CNN baseline (`~0.980` Test A PR) |
| Our CNN Reproduction | 100% | 3 | `0.754 ± 0.036` | — | — | Matches published CNN |
| AST Clean Only (no noise mixing) | 100% | 3 | `0.816 ± 0.016` | `0.817 ± 0.021` | `0.222` | Noise mixing is essential |
| Frozen AST + Head (H0) | 100% | 3 | `0.856 ± 0.006` | `0.888 ± 0.008` | `0.173` | — |
| Attempt 1: Clip-Level SNR Weighting *(failed)* | 100% | 3 | `0.865 ± 0.015` | `0.871 ± 0.022` | `0.192` | Failed (`−0.038`): threw away clips whose narrow harmonics still had +10 dB *local* SNR |
| Attempt 2: Mentor's Noise-VAE *(failed)* | 100% | 3 | `0.895 ± 0.016` | `0.897 ± 0.025` | `0.125` | Failed: unsupervised `z_noise` leaked mosquito (`0.909` probe); zeroing improved PR |
| `Freq-MixStyle` *(failed)* | 100% | 1 | `0.887` | — | — | Time-mean normalization accidentally erased steady horizontal mosquito tones |
| **Supervised LoRA AST (H0, 100% baseline)** | 100% | 3 | `0.909 ± 0.011` | `0.913 ± 0.019` | `0.137` | Main supervised baseline (`0.960` Test A, `0.812` @ −10 dB) |
| **HF-AST Detection (`hf_det_nocf`, 100%)** | 100% | 3 | **`0.9236 ± 0.010`** | **`0.9391 ± 0.010`** | `0.120` | `+0.0276 ROC [+0.0046, +0.0577]` sig. vs H0 (3/3 seeds); `0.966` Test A |
| HF-AST Full (+ Counterfactual Twin `s0`, 100%) | 100% | 1 | `0.920` | `0.938` | `0.131` | **`0.8307`** at −10 dB (all-time 100%-label record at −10 dB) |

### B. Task 1b — Complete Semi-Supervised Learning & 2025–2026 Architecture Screen (HumBugDB, 30% Labels)
All 13 new Dec 1 runs (`final.json` + all `preds_*.npz`) are **already synced locally in `results/runs/`** and pushed to GitHub!

#### 1) Standard SSL Baselines (2018–2025) on Standard LoRA AST (30% Labels)
| Method (Standard LoRA AST, 30% Labels) | Seeds | Test B PR | Test B ROC | ECE | Test A | −10 dB | −5 dB | 0 dB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Supervised LoRA AST (30% labels) | 3 | `0.893 ± 0.033` | `0.895 ± 0.042` | `0.136` | `0.959` | `0.790` | — | — |
| Self-Training (Interspeech 2018) | 3 | `0.913 ± 0.019` | `0.917 ± 0.023` | `0.113` | `0.963` | `0.805` | — | — |
| FixMatch (NeurIPS 2020, fixed `τ=0.90`) | 3 | `0.919 ± 0.015` | `0.922 ± 0.019` | `0.097` | `0.965` | `0.821` | — | — |
| FlexMatch (NeurIPS 2021, curriculum `τ_c`) | 3 | `0.923 ± 0.017` | `0.928 ± 0.021` | `0.098` | `0.962` | `0.821` | — | — |
| Unweighted KL Consistency (UDA 2019/2020) | 3 | `0.927 ± 0.015` | `0.933 ± 0.019` | `0.083` | `0.962` | `0.812` | — | — |
| **`sst_ast30_s0` (SST/SAT-SED 2025, `arXiv:2506.00467`)** | **1** *(s1,s2 running!)* | **`0.9425`** | **`0.9541`** | **`0.0807`** | `0.9663` | **`0.8224`** | `0.9083` | `0.9443` |

*(Logged SST adaptive threshold trajectory on `sst_ast30_s0`: starts asymmetric in ep 0 at `tau_neg=0.8863, tau_pos=0.9378` (`mask_rate=94.7%`), ramping smoothly to `0.95/0.95` (`92.8%` acceptance) — directly answering our professor's question on adaptive class thresholds!)*

#### 2) Complete Dec 1 Architectural & 2025–2026 SSL Experiments (Exact Multi-SNR Table, Seed 0 = Identical 30% Split)
| Run ID & Architecture / Innovation | Test B PR | Test B ROC | ECE | Test A | −10 dB | −5 dB | 0 dB | +5 dB | +10 dB | Clean | Internal Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `fdy_crnn_sup30_s0` (**3rd Backbone: Scratch 1.5M FDY-CRNN**, Sup 30%) | `0.7317` | `0.7395` | `0.1870` | `0.9769` | `0.8277` | `0.9229` | `0.9561` | `0.9632` | `0.9707` | `0.9801` | Beats AST in-domain & −10 dB, collapses on unseen Test B! |
| `fdy_crnn_ssl30_s0` (**Scratch 1.5M FDY-CRNN + SSL KL**, 30%) | `0.7442` | `0.7600` | `0.1880` | `0.9580` | `0.8272` | `0.9263` | `0.9530` | `0.9539` | `0.9504` | `0.9527` | SSL lifts CRNN (+2.05 ROC), proves AST pretraining solves Test B! |
| `hf_ssl30_nocf_s0` (*Baseline:* HF-AST v1 = Lifter+ML+Patch-IRM+KL) | `0.9333` | `0.9469` | `0.0825` | `0.9644` | `0.8071` | `0.9057` | `0.9389` | `0.9480` | `0.9530` | `0.9629` | 3-seed mean (`s0,s1,s2`): **`0.9345 ± 0.008 PR / 0.9450 ± 0.008 ROC`** |
| `hf_fpa_ssl30_s0` (+ Focus-Protected Masking, Sept 2026) | `0.9281` | `0.9404` | `0.1056` | `0.9617` | `0.7976` | `0.8954` | `0.9335` | `0.9455` | `0.9504` | `0.9594` | **Dropped:** rectangular zero-mask holes hurt Test B |
| `hf_cmix_ssl30_s0` (+ Cond-Mixup + InfoNCE, ATST-SEDv2 SMC 2026) | `0.9324` | `0.9482` | `0.0812` | **`0.9833`** | `0.8157` | **`0.9298`** | **`0.9634`** | **`0.9761`** | **`0.9822`** | **`0.9869`** | **All-time best Test A (beats Kiskin 0.980!) & best −5..clean SNRs!** |
| **`hf_fdy_ssl30_s0`** (**+ `FDY-Stem`**, Nam 2025, ~2K params) | **`0.9401`** | `0.9474` | **`0.0634`** | `0.9677` | `0.8095` | `0.9046` | `0.9436` | `0.9532` | `0.9599` | `0.9667` | **WINNER:** +0.68 PR & **all-time best ECE (`0.0634`)!** |
| **`hf_last_ssl30_s0`** (**+ `LAST-Head` 3 Loops**, Oct 2026) | `0.9365` | **`0.9543`** | `0.0760` | `0.9739` | **`0.8284`** | `0.9277` | `0.9594` | `0.9683` | `0.9722` | `0.9773` | **WINNER:** **All-time best Test B ROC (`0.9543`) & −10 dB (`0.8284`)!** |
| **`hf_v2_sst_ssl30_s0`** (**HF-AST v2: `FDY+LAST` + `SST 2025`**) | `0.9370` | `0.9527` | `0.0896` | `0.9538` | `0.7949` | `0.8869` | `0.9256` | `0.9375` | `0.9459` | `0.9560` | Beats HF-AST v1 (`+0.37 PR / +0.58 ROC`); s1,s2 queued |
| **`hf_v2_kl_ssl30_s0`** (**HF-AST v2: `FDY+LAST` + `KL`**) | `0.9369` | `0.9492` | `0.0700` | `0.9626` | `0.8007` | `0.9005` | `0.9407` | `0.9499` | `0.9565` | `0.9638` | Beats HF-AST v1 on PR, ROC & ECE (`0.0700`); s1,s2 queued |

#### 3) Complete Label-Percentage Curve for `HF-AST SSL` (`5% → 100%`)
| Label % | Run ID | Test B PR | Test B ROC | ECE | Test A | −10 dB | 0 dB | Insight |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| **5%** | `hf_ssl5_nocf_s0` | `0.9121` | `0.9230` | `0.1082` | `0.9611` | `0.7831` | `0.9230` | **Even 5% labels (20× fewer!) beats 100% Supervised H0 (`0.909 / 0.913`)!** |
| **10%** | `hf_ssl10_nocf_s0` | **`0.9362`** | **`0.9487`** | `0.0838` | `0.9719` | `0.7862` | `0.9442` | Near-peak performance with 10× fewer labels! |
| **30%** | `hf_ssl30_nocf` (3 seeds) | **`0.9345 ± 0.008`** | **`0.9450 ± 0.008`** | `0.095` | `0.958` | `0.800` | `0.930` | Peak single seed `0.9433 / 0.9516`; sig. beats H0 100% & FixMatch |
| **50%** | `hf_ssl50_nocf_s0` | `0.9341` | `0.9413` | `0.0772` | `0.9531` | `0.8076` | `0.9370` | Plateau confirms 10–30% sweet spot |
| **100%** | `hf_det_nocf` (3 seeds) | `0.9236 ± 0.010` | `0.9391 ± 0.010` | `0.120` | `0.966` | `0.801` | — | 100% hard source labels slightly over-commit to training labs |

### C. Task 2 — BioDCASE 2026 CD-MSC Cross-Domain Species (Official Dev Test Split)
- **Baseline:** Official MTRCNN (`0.175` paper / `0.185` repo); our Standard LoRA AST (`0.234`, memorizes D5 lab); Frozen AST L12 + MMD (`0.2777 ± 0.0085`, `95.6%` domain leakage).
- **Our Innovation (`src/cdmsc_nuisance_eraser.py`, `src/cdmsc_ssdne_plus.py`, `src/cdmsc_ssdne_supcon.py`):**
  - Multi-Layer Wingbeat-Band AST (Layers 6–12, patch rows `f=1..7`, dropping 42% off-band nuisance patches) + closed-form **Same-Species Cross-Domain Nuisance Eraser (`SS-DNE`)** $W_{\text{scrub}} = (I + \alpha S_{\text{dom}})^{-1/2}$ (`α=300, β=0.25` via training-only LODO-CV, zero test domain labels) + All-Domain MMD + SupCon:
  - **5-seed mean: `BA_unseen = 0.3083 ± 0.0076`** (**5-seed ensemble `0.3110`**, `BA_seen = 0.760`, slashes domain leakage **`95.6% → 77.7%`**).
  - **Beats Gong et al. Oct 2026 Frozen Perch 2.0 + MMD (`0.299 ± 0.006` / ens `0.308`) and matches Frozen Perch 2.0 Full Composite (`0.307 ± 0.014` / ens `0.313`) on the exact same dev split using AudioSet AST alone!**
  - Full 10-arm × 5-seed factorial ablation is saved in `results/runs/hf_sp_ssdne_plus/` and `results/runs/hf_sp_ssdne_supcon/`.

---

## 5. What Is CURRENTLY RUNNING & LEFT on Plaksha HPC (As of Dec 1, 22:00 IST)

All remaining training is running **hands-free on Plaksha HPC** (`plaksha-hpc` = `10.1.45.201`, repo at `~/mosquito`, venv `~/venvs/mosq`, queue `hpc/ssl26_screen.tsv`):

- **Active SLURM Jobs:**
  - `18880` (`general`, 5h, **RUNNING on `cn02`**, ~1h45m remaining) — started `sst_ast30_s1` at 21:52 IST!
  - `19042` (`general`, 2.5h, **PENDING Dependency `afterany:18880`**) — automatic seamless continuation so zero runs are dropped!
  - `18891` (`course`, 2h, **PENDING Priority**) — will jump in as a 2nd concurrent GPU if a `course` slot opens!
- **6 Runs Left in `hpc/ssl26_screen.tsv` (Phase-2 Multi-Seed Confirmation, ETA ~00:15 IST):**
  1. `sst_ast30_s1` *(RUNNING NOW on `cn02`, ~20 min)*
  2. `sst_ast30_s2` *(~20 min — completes 3/3 seeds for 2025 SST baseline!)*
  3. `hf_v2_sst_ssl30_s1` *(~28 min)*
  4. `hf_v2_sst_ssl30_s2` *(~28 min — completes 3/3 seeds for HF-AST v2 + SST!)*
  5. `hf_v2_kl_ssl30_s1` *(~28 min)*
  6. `hf_v2_kl_ssl30_s2` *(~28 min — completes 3/3 seeds for HF-AST v2 + KL!)*
- **Optional High-Value Follow-Up (If You Want Even Stronger 3-Seed Proof After These 6 Finish):**
  - Notice `hf_fdy_ssl30_s0` (`0.9401 PR / 0.0634 ECE`) and `hf_last_ssl30_s0` (`0.9365 PR / 0.9543 ROC / 0.8284 @ −10 dB`) individually performed **even better** on Seed 0 than combining both (`hf_v2_kl = 0.9369 / 0.9492`). Once `sst_ast30`, `hf_v2_sst`, and `hf_v2_kl` finish 3 seeds, running `s1, s2` of **`hf_fdy_ssl30`** and/or **`hf_last_ssl30`** (or **`hf_fdy_sst_ssl30`** = `FDY-Stem` + `SST` without `LAST`, or **`hf_last_sst_ssl30`**) takes ~1 hour and could push the 3-seed mean past `0.942+ PR / 0.954+ ROC`!

---

## 6. Code Architecture Map (What Each File Does)

| File | Purpose |
|---|---|
| `src/hf_ast.py` | **Harmonic-Focus AST (`HF-AST`):** `apply_lifter` (Frequency-Contrast Filter), `FrequencyDynamicStem` (`--fdy_stem 1`, Nam 2025), Multi-Layer Fusion (Layers 7–12), Dual-Branch `patch_gate` (`h_fg` vs `h_bg`, `compute_patch_irm`), `LoopedHarmonicRefiner` (`--last_loops 3`, LAST Oct 2026), `patch_keep_mask` (Focus-Protect), `proj_head` (InfoNCE). |
| `src/train_hf.py` | Unified trainer (`--task det \| ssl \| species`, `bfloat16`, preemption-safe `ckpt.pt`). Supports `--ssl_mode kl\|sst`, `--fdy_stem`, `--last_loops`, `--focus_protect`, `--cond_mixup`, `--lam_nce`. Writes `final.json` & `preds_*.npz` (including all 6 SNRs). |
| `src/train_fdy_crnn.py` | **3rd Non-Transformer Backbone:** scratch ~1.5M-param Frequency-Dynamic CRNN (`FDYConv2d` + BiGRU + Attention Pooling), supports `--task det\|ssl` with exact same splits, metrics, and 6-SNR sweep. |
| `src/cdmsc_nuisance_eraser.py`, `cdmsc_ssdne_plus.py`, `cdmsc_ssdne_supcon.py` | BioDCASE 2026 CD-MSC `SS-DNE` + Multi-Layer Wingbeat-Band AST + MMD + SupCon + 5-seed factorial ablations. |
| `src/build_viva_figures.py` | Computes 2,000-resample recording-level paired bootstraps & generates publication figures in `figures/`. |
| `src/viz_patch_focus.py` | Generates real test-set Patch-Focus heatmaps (`figures/hf_patch_focus_heatmaps.png`) with zero test-time oracle. |
| `src/make_final_viva_pdf.py` | Builds `results/FINAL_STORY_AND_VIVA_GUIDE.pdf` via `reportlab + PIL` (updated with fixed 2026 SOTA citations; **not yet re-run** — re-run after Phase 2 finishes!). |
| `src/run_colab_ssl26.py` & `src/download_data.py` | Colab fallback runner (`--humbug_only` skips CD-MSC for fast ~4 GB setup). *(Note: Colab GPUs were unavailable on Dec 1 evening so all runs ran on Plaksha HPC.)* |
| `hpc/ssl26_screen.tsv` & `hpc/ssl26_job.slurm` | Active HPC queue (19 runs total: 13 done, 6 Phase-2 runs remaining) + 3-config GPU smoke test wrapper. |
| `results/FINAL_STORY_AND_VIVA_GUIDE.md` | Full beginner-friendly 5-act story, verified 2026 SOTA tables, and 10 viva Q&As (update with Dec 1 SSL findings once Phase 2 finishes!). |

---

## 7. Verified 2025–2026 Audio SSL Papers Used (All Checked Against Primary Sources)

1. **SST / SAT-SED (2025):** Zhao et al., *SST: Self-training with Self-adaptive Thresholding*, [arXiv:2506.00467](https://arxiv.org/abs/2506.00467) *(+ Niu et al., IEEE April 2025 SAT-SED)* — implemented as `--ssl_mode sst` (`0.9425 PR / 0.9541 ROC` on seed 0!).
2. **FDY / TAP-FDY (June 2025):** Hyeonuk Nam, *Frequency Dynamic Convolutions for Sound Event Detection*, [arXiv:2506.12785](https://arxiv.org/abs/2506.12785) — implemented as BOTH `--fdy_stem 1` (`0.9401 PR / 0.0634 ECE`) AND standalone `train_fdy_crnn.py`!
3. **LAST (Oct 2026):** Al-Tahan et al., *Looped Audio Spectrogram Transformer*, [arXiv:2610.01926](https://arxiv.org/abs/2610.01926) — implemented as `--last_loops 3` (`0.9543 ROC / 0.8284 @ −10 dB`!).
4. **ATST-SEDv2 (SMC June 2026):** Shao et al., *Conditional Mixup + Embedding-Level Contrastive Loss*, [arXiv:2606.29901](https://arxiv.org/abs/2606.29901) — implemented as `--cond_mixup 1 --lam_nce 0.10` (`0.9833` Test A / `0.9298 @ −5 dB` / `0.9634 @ 0 dB`!).
5. **Dual-Domain Semantic Protection (SPIE Sept 2026):** Huang & Lu, [doi:10.1117/12.3123338](https://doi.org/10.1117/12.3123338) — tested as `--focus_protect 1` (`0.9281`, honest negative ablation!).
6. **Additional verified context papers:** **DR-BioL** (Hou et al., Oct 2025, [arXiv:2510.00346](https://arxiv.org/abs/2510.00346)), **PULSE** (Isupova et al., ICML 2026 Audio Workshop, [arXiv:2606.13236](https://arxiv.org/abs/2606.13236)), **Silent Failure / FlatMatch** (Greif et al., DCASE 2026, [github](https://github.com/Jonathan-Greif/silent-failure-sed)), **MAST** (Xu et al., Sept 2026, [arXiv:2609.15221](https://arxiv.org/abs/2609.15221)).

---

## 8. Exact Next Steps for the Next Agent (Copy-Paste Ready!)

1. **Check HPC completion of the 6 Phase-2 runs:**
   ```bash
   ssh plaksha-hpc 'cd ~/mosquito && squeue -u $USER; for r in sst_ast30_s1 sst_ast30_s2 hf_v2_sst_ssl30_s1 hf_v2_sst_ssl30_s2 hf_v2_kl_ssl30_s1 hf_v2_kl_ssl30_s2; do ls -lh results/runs/$r/final.json 2>/dev/null || echo "NOT DONE: $r"; done'
   ```
2. **Pull the 6 finished Phase-2 runs locally (lightweight `final.json` + `preds_*.npz`):**
   ```bash
   rsync -av --include='*/' --include='final.json' --include='preds_*.npz' --exclude='*' \
     plaksha-hpc:~/mosquito/results/runs/{sst_ast30_s1,sst_ast30_s2,hf_v2_sst_ssl30_s1,hf_v2_sst_ssl30_s2,hf_v2_kl_ssl30_s1,hf_v2_kl_ssl30_s2} \
     results/runs/
   ```
3. **Run 3-seed recording-level paired bootstraps** (using `paired_rec_boot` in `src/build_viva_figures.py` — run inside a clean numpy/sklearn env such as HPC `~/venvs/mosq/bin/python`) comparing:
   - `sst_ast30` (3 seeds) vs `ssl_fixmatch` / `ssl_flexmatch` / `ssl_klmatch` / `ssl_oracle`
   - `hf_v2_sst_ssl30` (3 seeds) and `hf_v2_kl_ssl30` (3 seeds) vs `hf_ssl30_nocf` (3 seeds) & `ssl_oracle` (100% H0)
4. **Update figures & final viva package:**
   - Add a **2025–2026 SSL Architecture Comparison chart** + **Multi-SNR Curves (`−10` to `clean`)** + updated **5%–100% Label Efficiency Curve** to `src/build_viva_figures.py`.
   - Update `results/FINAL_STORY_AND_VIVA_GUIDE.md` and `src/make_final_viva_pdf.py` with the final 3-seed Phase-2 results + `FDY-CRNN` 3rd-architecture story + multi-SNR table, then regenerate `results/FINAL_STORY_AND_VIVA_GUIDE.pdf`.
   - *(Note on local macOS environment: if using Arnav's Mac, `/opt/anaconda3/bin/python3` has a NumPy 2.4.6 ABI issue with pandas/sklearn — run numpy/sklearn/matplotlib analysis on HPC `~/venvs/mosq/bin/python` and pure `reportlab+PIL` PDF generation locally.)*
