# Handoff: read this first

Written 26 Nov 2026, 23:15 IST, when the project changed hands. Last experiments ran on 21 Nov.

## 1. Where the project stands, in five lines
1. **Task:** mosquito detection on HumBugDB (primary metric: **Test B PR-AUC**, an unseen quiet UK lab domain) and species classification on BioDCASE 2026 CD-MSC (primary: **BA_unseen**).
2. **Model:** AudioSet AST adapted to 1.92 s windows, LoRA r 8 on q/v (527k trainable). Trained with calibrated in-band SNR noise mixing ("H0"): Test B PR-AUC **0.911 ± 0.010**, against the published CNN's 0.749 and our own reproduction of it, 0.754.
3. **The pre-registered method failed.** SNR reliability weighting gave 0.865 (−0.038 vs H0, CI excludes zero). Reason, now well understood: with LoRA the encoder *can* learn from buried, low-SNR mixtures, so down-weighting them throws away signal.
4. **What works:** H0 plus *unweighted* clean-vs-noisy KL consistency gives +0.012 over H0 (5 of 5 seeds, p = 0.009) and better raw calibration. The counterfactual noise twin is promising (2 seeds, +0.016) but unconfirmed.
5. **Open:** the mentor's two suggestions, a 30%-label SSL benchmark and a noise VAE. Both are specified in `docs/NEXT_STEPS.md`, and **neither is implemented or run.**

## 2. What to read, in order
| File | Why |
|---|---|
| `README.md` | Results table, repo layout, how to reproduce |
| `docs/reports/final_results.md` | The 61-run results, the pre-registered test, problems found and fixed |
| `docs/reports/afternoon_addendum_21nov.md` | Why the weighting fails, 14 follow-up ideas, the Test B error ceiling |
| `docs/NEXT_STEPS.md` | **Spec for the open work**, with design decisions already made against this code |
| `docs/FINAL_PLAN.md` | Pre-registration: endpoints, decision rule, no test-set model selection |
| `docs/reports/ta_response.md`, `docs/reports/progress_report.md` | Earlier history and the TA's questions |

## 3. Code map, in brief
- `src/train_final.py` is **the** training script; every arm is a flag combination. Look up the flags of any finished run in `hpc/runs.tsv` (main grid) or `hpc/idea_runs.tsv` (afternoon ideas).
- Equivalents for the names used in the reports:
  - H0: `--weight none`.
  - Proposed: `--weight snr`.
  - KL consistency: `--weight none --lam_kl 1.0 --kl_weight none`.
  - Counterfactual twin: add `--cf 1.0`.
- `src/train_lora.py` holds the model (`ASTClassifier`) and data tables. `train_final.py` imports from it, so edit with care.
- Each run writes `results/runs/<id>/final.json` (metrics, temperature, SNR sweep) and `preds_*.npz` (logits plus labels). `src/analyze_final.py` turns these into tables, bootstrap tests and figures, on CPU, with no GPU needed.
- `src/audio_utils.py` holds all the noise physics: band-limiting to 8 kHz, in-band SNR mixing over 250 to 3000 Hz, out-of-band replacement, channel colouring.

## 4. Rules the results depend on (keep them)
- **No model selection on test data.** Evaluate the final epoch; fit temperature on validation (Thailand cup) only.
- **Background noise pools:**
  - `pool_train` is mixed into training.
  - `pool_eval` is held out and used only for the controlled SNR sweep. Never train on it, and that includes the planned VAE.
- **Bootstrap Test B at recording level** (resample `id`s), not window level; there are only 80 + 83 recordings.
- **Run-to-run noise is about 0.02 for a single seed** (an identical KL rerun moved 0.920 to 0.902). Don't read single-seed differences below that, and keep `--workers` fixed (7 on the HPC).
- **The validation set is saturated** (about 0.99 for every arm) and cannot rank methods.

## 5. Running on the Plaksha HPC
- Clone to `~/mosquito`; the scripts assume that path. Set `ACCOUNT`/`QOS` in `hpc/common.sh`.
- Then: `sbatch hpc/setup.slurm`, `sbatch hpc/smoke.slurm`, then `EST_MIN=<n> bash hpc/run_all.sh`.
- Track progress with `bash hpc/status.sh`; collect results with `bash hpc/pack_results.sh`.
- **Student limits:** 2 GPUs running, 10 jobs submitted, 12 h per job. The worker queue (`hpc/worker.slurm`) handles this: each worker claims the next unfinished run, resumes after preemption, and gives up on a run after 2 failures.
- Known pitfalls, all already fixed in code (details in `final_results.md` §6):
  - The 10 GB home quota: keep data and results on `/scratch` if home fills up.
  - fp16 overflow in the contrastive loss and in KL under autocast: both now run in fp32.
  - NaN losses in full fine-tuning: it now uses bf16, with checkpointing off.
  - The RNG state on resume: now loaded on CPU.
- An H0 run takes about 12 min on the RTX PRO 6000.

## 6. What's in and out of this repo
- **In:**
  - all code;
  - SLURM scripts;
  - metrics and logits for the 61 runs of 21 Nov morning;
  - EDA, pilot and baseline outputs;
  - reports and figures.
- **Out:**
  - **Datasets:** `src/download_data.py` fetches them.
  - **Model weights:** gitignored.
  - **Per-run outputs of the 21 Nov afternoon idea runs:** their numbers are in the addendum and their flags in `hpc/idea_runs.tsv`. The raw outputs are on the HPC under `results/runs/idea_*` if they are still there.
- **Edits made while packaging this repo** (no behaviour change):
  - Default `--root` and `ROOT` paths in `src/` changed from a sandbox path to `.` (`MOSQ_ROOT` still overrides).
  - HPC home paths in logs and `final.json` replaced with `~`.

## 7. Suggested next actions
1. Decide what the viva needs. The finished results already support a clear story: "we pre-registered a fix, tested it at scale with controls, it failed for an identifiable reason, and the experiments pointed to a simpler regulariser (KL consistency) that works."
2. If the mentor's tracks are needed, implement them from `docs/NEXT_STEPS.md`. Smoke-test first (`--limit`, 1 epoch × 50 steps), then run seed 0 of every arm before seeds 1 and 2.
3. Frame Track 1 as a test, not a proof. Our own data predicts that unweighted consistency (`ssl_klmatch`) beats the SNR-weighted variant.
