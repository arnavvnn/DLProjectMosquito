# Final-stage experiment plan (HPC, 21 Nov 2026)

## What we are testing
- **Method:** LoRA-adapted AudioSet AST trained with **SNR-aware reliability weighting**. Every training clip contributes a clean view (weight 1) and a noise-mixed view weighted by w(s) = sigmoid(0.4 (s − s0)), where s is the known SNR of the mixture and s0 is annealed from 10 dB to 0 dB. Optional SNR-aware soft targets t = y (1 − α + α w(s)) target calibration.
- **Claim to confirm at full scale:** the frozen-head pilot gain (+0.016 Test B PR-AUC over noise mixing, 95% CI [+0.010, +0.022], half of it SNR-specific) holds once the encoder itself adapts.

## Endpoints (fixed before running)
- **Primary:** Test B PR-AUC, proposed (`det_snr`) vs noise mixing (`det_h0`).
- **Decision rule:** proposed wins if its seed mean beats H0 by more than 2 × H0's seed sd **and** the paired bootstrap 95% CI (2,000 resamples of Test B windows, seed-averaged predictions) excludes zero.
- **Secondary:**
  - Test A ROC/PR-AUC (must not collapse);
  - calibration (ECE and Brier, raw and after temperature scaling fitted on validation only);
  - PR-AUC and ECE against controlled SNR (Test A windows re-mixed with held-out background at −10 to +10 dB);
  - species BA_unseen against the official baseline (0.185).
- **Model selection:** none. The final epoch is evaluated; temperature is fitted on the validation experiment (Thailand cup) only. The test sets are never used for tuning.

## Runs (49 in total, `hpc/runs.tsv`, in priority order)

| Block | Arms | Seeds | Runs | Question it answers |
|---|---|---|---|---|
| Detection, main | H0, proposed, uniform down-weight (control), shuffled w(s) (control), proposed + soft targets, clean only, frozen AST | 3 | 21 | Does the weighting win at full scale, and is the gain SNR-specific? |
| Species | H0, proposed, proposed + MMD, frozen | 3 | 12 | Does it transfer to the cross-domain species task? |
| Ablations | soft targets only; proposed + SNR-weighted SupCon; H0 + unweighted SupCon; old KL proposal; pooled noisy-only views; no curriculum; full fine-tuning (proposed and H0) | 2 | 16 | Professor's suggestions (contrastive, calibration, single pooled loss) and capacity/curriculum controls |

## Compute
- 1 × 24 GB RTX slice per run, about 1.2 to 2 h each, roughly 60 to 90 GPU-hours in total.
- Student limits: 2 GPUs at once, 12 h per job. 8 worker jobs, 2 at a time, pulling runs from the queue. Expect about 1.5 to 2 days of wall time.
- Preemption-safe: checkpoints every epoch, automatic requeue and resume.

## Order of operations
1. `sbatch hpc/setup.slurm`: environment, AST weights, datasets (CPU job).
2. `sbatch hpc/smoke.slurm`: GPU check and timing. This sets `EST_MIN` (minutes per run).
3. `EST_MIN=<from smoke> bash hpc/run_all.sh`: whole grid.
4. `bash hpc/status.sh`: progress at any time.
5. `bash hpc/pack_results.sh`, then copy back and run `python src/analyze_final.py`, which produces the tables, bootstrap tests and figures.

## Interpretation guide
- **Proposed beats H0 and both controls:** main result. The weighting is what helps, and it is specific to SNR.
- **Proposed ≈ uniform down-weight:** the gain comes from weighting the noisy views less overall, not from knowing the SNR. Report that honestly; the weighting is still a cheap fix, but the novelty claim narrows.
- **Soft targets lower ECE without hurting PR-AUC:** the calibration story (professor's point 3) becomes a second contribution.
- **SupCon helps only when SNR-weighted:** the reliability principle extends to representation learning.
