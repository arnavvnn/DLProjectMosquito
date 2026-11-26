# Noise-robust mosquito sound detection with a LoRA-adapted Audio Spectrogram Transformer

> **Picking this up? Start with [`HANDOFF.md`](HANDOFF.md).**

Undergraduate Deep Learning course project (Plaksha University, 2026). We fine-tune the AudioSet AST with LoRA (rank 8, 527k trainable parameters) to detect mosquitoes on HumBugDB and classify species on the BioDCASE 2026 cross-domain benchmark (CD-MSC). Robustness comes from calibrated in-band SNR noise mixing.

## Results so far (61 HPC runs, 21 Nov 2026)

| Detection, HumBugDB official split | Test B PR-AUC (primary) | Test A PR-AUC |
|---|---|---|
| Published Bayesian CNN (Kiskin et al. 2021) | 0.749 | 0.981 |
| Our reproduction of that CNN | 0.754 ± 0.036 | |
| LoRA AST + noise mixing (H0) | 0.911 ± 0.010 | 0.960 ± 0.007 |
| H0 + unweighted clean-vs-noisy KL consistency (5 seeds) | **0.912 ± 0.021** (+0.012 vs H0 on the same seeds, 5/5) | |
| Pre-registered proposal: SNR reliability weighting | 0.865 ± 0.015 (fails, −0.038, CI excludes 0) | 0.972 ± 0.003 |

- **Species (CD-MSC):** the frozen AST reaches BA_unseen 0.264, against 0.185 for the official baseline. Fine-tuning raises seen-domain accuracy but lowers unseen-domain accuracy.
- **Full write-up:**
  - [`docs/reports/final_results.md`](docs/reports/final_results.md): main tables and the pre-registered test;
  - [`docs/reports/afternoon_addendum_21nov.md`](docs/reports/afternoon_addendum_21nov.md): autopsy of why the weighting fails, 14 follow-up ideas, the error ceiling on Test B.

## Repository layout

| Path | Contents |
|---|---|
| `src/train_final.py` | **Main training script** (final HPC version): LoRA AST, every detection/species arm, ablation and follow-up flag; writes `final.json` + `preds_*.npz` |
| `src/train_lora.py` | Model (`ASTClassifier`), data tables, earlier training loop; imported by `train_final.py` |
| `src/analyze_final.py` | Builds the tables, paired bootstrap tests and figures from `results/runs/` |
| `src/audio_utils.py` | Band-limiting, in-band SNR mixing, out-of-band replacement, channel colouring |
| `src/ast_short.py` | Loads the AudioSet AST for 1.92 s inputs by slicing its positional embeddings |
| `src/download_data.py`, `src/humbug_index.py`, `src/extract_humbug.py` | Data download, md5 checks, the window index and official splits |
| `src/cnn_baseline.py` | Reproduction of the HumBugDB CNN baseline |
| `src/tta_tent.py` | Tent test-time adaptation experiment |
| `src/eda_*.py`, `src/probe_experiments.py`, `src/extract_embeddings.py`, `src/cdmsc_experiment.py`, `src/ta_response_experiments.py` | EDA, frozen-embedding pilot, TA-response experiments |
| `hpc/` | SLURM scripts for the Plaksha HPC: setup, smoke test, queue workers, autopilot, status, packing. `runs.tsv` = the 61-run grid; `idea_runs.tsv` = 21 Nov afternoon ideas |
| `notebooks/colab_training.ipynb` | Colab / Kaggle version of the GPU stages |
| `results/runs/<run_id>/` | Per-run metrics (`final.json`) and test-set logits (`preds_*.npz`) for all 61 runs; enough to rerun the analysis without a GPU |
| `results/final/` | Aggregated tables and figures produced by `analyze_final.py` |
| `results/` (other files) | EDA, pilot and baseline outputs |
| `figures/` | EDA and pilot figures |
| `docs/` | Plans (`PLAN.md`, `FINAL_PLAN.md`), reports, and **[`NEXT_STEPS.md`](docs/NEXT_STEPS.md)**, the spec for the open work |

## Reproduce

**Analysis only (CPU, uses the committed predictions):**
```bash
pip install -r requirements.txt
python src/analyze_final.py --runs results/runs --out results/final
```

**Full pipeline on the Plaksha HPC** (scripts assume the repo is cloned to `~/mosquito`):
```bash
git clone <this repo> ~/mosquito && cd ~/mosquito && mkdir -p logs
sbatch hpc/setup.slurm                   # Python 3.11 venv, AST weights, datasets (CPU job)
sbatch hpc/smoke.slurm                   # GPU check and timing
EST_MIN=<from smoke> bash hpc/run_all.sh # whole grid from hpc/runs.tsv, 2 workers at a time
bash hpc/status.sh                       # progress
bash hpc/pack_results.sh                 # metrics + predictions tarball
```
- Before submitting, set `ACCOUNT` and `QOS` in `hpc/common.sh`.
- **Single run, anywhere with a GPU:**
  ```bash
  export MOSQ_ROOT=$PWD
  python src/train_final.py --task det --weight none --lam_kl 1.0 --kl_weight none --seed 0 --out results/runs/my_run
  ```

## Open work

See [`docs/NEXT_STEPS.md`](docs/NEXT_STEPS.md). It specifies two mentor-suggested tracks, designed against this code but **not yet implemented**:
1. a 30%-label semi-supervised benchmark (self-training, FixMatch, FlexMatch, SNR-weighted and unweighted consistency);
2. a noise-only VAE whose latent conditions the classifier.

## Data

Datasets are not in the repo. `src/download_data.py` fetches them into `data/`.
- **HumBugDB:** CC BY 4.0.
- **BioDCASE 2026 CD-MSC:** CC BY 4.0.
- **ESC-50:** CC BY-NC 4.0; the insects class is excluded from the noise bank.

Model: [`MIT/ast-finetuned-audioset-10-10-0.4593`](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593).
