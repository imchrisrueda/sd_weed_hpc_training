#!/bin/bash
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH -t 00:10:00
#SBATCH --job-name=install-accel
#SBATCH -o /lustre/home/inia/crueda/hpc/runs/logs/%x-%j.out
#SBATCH -e /lustre/home/inia/crueda/hpc/runs/logs/%x-%j.err

set -euo pipefail
module load rama0.3
module load apptainer/1.3.2

ROOT="/lustre/home/inia/crueda/hpc"
IMG="$ROOT/containers/pytorch_2.2.2_cuda12.1_runtime.sif"
VENV="$ROOT/env/venvs/sd"

export PYTHONNOUSERSITE=1
export PIP_DISABLE_PIP_VERSION_CHECK=1

apptainer exec --bind "$ROOT":"$ROOT" --bind "$HOME":"$HOME" "$IMG" bash -lc "
set -e
source '$VENV/bin/activate'

echo 'PY=' \$(which python)
python -m pip -V

python -m pip install --upgrade pip setuptools wheel
python -m pip install 'accelerate>=0.26.0'

python -c 'import accelerate; print(\"accelerate\", accelerate.__version__)'
"