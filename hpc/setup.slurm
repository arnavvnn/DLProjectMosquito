#!/bin/bash
# One-time setup (CPU only): Python environment, pretrained AST weights, all datasets.
# Run from ~/mosquito:   sbatch hpc/setup.slurm      then watch:  tail -f logs/setup-*.out
#SBATCH --job-name=mosq_setup
#SBATCH --partition=rtx
#SBATCH --account=courses
#SBATCH --qos=course
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/setup-%j.out
set -euo pipefail
source hpc/common.sh
echo "== node $(hostname)  $(date)"; python3 --version; nvidia-smi -L 2>/dev/null || true
echo "== internet check"; curl -sS -o /dev/null -w "zenodo %{http_code}\n" https://zenodo.org || echo "NO INTERNET ON COMPUTE NODE"
# system Python is 3.9 without pip: build Python 3.11 from the cluster's conda module, then a normal venv on top
set +u; source /etc/profile >/dev/null 2>&1 || true
module load conda/miniforge3; set -u
if [ ! -x "$HOME/py311/bin/python" ]; then conda create -y -q -p "$HOME/py311" python=3.11 >/dev/null; fi
if [ ! -x "$VENV/bin/python" ]; then "$HOME/py311/bin/python" -m venv "$VENV"; fi
source "$VENV/bin/activate"
# CUDA 12.8 wheels: support every current NVIDIA GPU including Blackwell (RTX PRO 6000) and H200
pip install -q --upgrade pip
pip install -q torch torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install -q "transformers>=4.40" peft pandas pyarrow numpy scipy scikit-learn soundfile librosa soxr matplotlib
python - <<'PY'
import torch, torchaudio, transformers, peft
print("torch", torch.__version__, "cuda build", torch.version.cuda, "| torchaudio", torchaudio.__version__, "| transformers", transformers.__version__, "| peft", peft.__version__)
import sys; sys.path.insert(0, "src")
from ast_short import load_ast_short
fe, m = load_ast_short(192); print("AST weights cached OK")
PY
echo "== datasets"; srun python src/download_data.py --root "$MOSQ_ROOT"
python - <<'PY'
import pandas as pd; w = pd.read_parquet("data/humbug_windows.parquet")
print("HumBugDB windows:", len(w), "missing files:", int((~w.exists).sum())); print(w.groupby(["split","label"]).size())
PY
echo "SETUP_DONE $(date)"
