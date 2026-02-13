#!/bin/bash
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH -t 00:20:00
#SBATCH --job-name=sd-install
#SBATCH -o /lustre/home/inia/crueda/hpc/runs/logs/%x-%j.out
#SBATCH -e /lustre/home/inia/crueda/hpc/runs/logs/%x-%j.err

set -euo pipefail
module load rama0.3
module load apptainer/1.3.2

ROOT="/lustre/home/inia/crueda/hpc"
IMG="$ROOT/containers/pytorch_2.2.2_cuda12.1_runtime.sif"
VENV="$ROOT/env/venvs/sd"
REQ="$ROOT/env/sd_requirements.txt"

mkdir -p "$ROOT/runs/logs"

export PYTHONNOUSERSITE=1
export PIP_DISABLE_PIP_VERSION_CHECK=1

apptainer exec --bind "$ROOT":"$ROOT" --bind "$HOME":"$HOME" "$IMG" bash -lc "
set -euo pipefail

source '$VENV/bin/activate'

echo 'Using python:' \$(which python)
python -c 'import sys; print(\"sys.prefix=\", sys.prefix); print(\"exe=\", sys.executable)'
python -m pip -V

python -m pip install -r '$REQ'

# Checks clave
python -c 'import torch; print(\"torch\", torch.__version__, \"cuda\", torch.version.cuda, \"avail\", torch.cuda.is_available())'
python -c 'import diffusers; print(\"diffusers\", diffusers.__version__)'
python -c 'import accelerate; print(\"accelerate\", accelerate.__version__)'
python -c 'import transformers; print(\"transformers\", transformers.__version__)'
python -c 'import safetensors; print(\"safetensors\", safetensors.__version__)'
"